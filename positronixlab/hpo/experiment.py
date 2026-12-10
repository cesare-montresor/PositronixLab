from __future__ import annotations

import csv
import gc
import inspect
import logging
import os
import threading
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import (
    Any,
    Generic,
    TypeVar,
)

import yaml

try:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*deprecated.*", category=FutureWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"^ax(\.|$)")
        from ax.api.client import Client
        from ax.api.configs import StorageConfig
        from ax.core.trial_status import TrialStatus
except ImportError as exc:
    raise ImportError(
        "positronixlab.hpo.Experiment requires `ax-platform>=1.3`. "
        "Install with: pip install 'positronixlab[hpo]'"
    ) from exc

from positronixlab.hpo.trial_config import TrialConfig
from positronixlab.hpo.trial_pipeline import (
    MetricValue,
    TrialPipeline,
    TrialResult,
    is_oom_error,
)
from positronixlab.pipeline.pipeline_options import PipelineOptions
from positronixlab.template.template_base import TemplateBase
from positronixlab.utils.utils import atomic_write_json

logger = logging.getLogger(__name__)

TConfig = TypeVar("TConfig", bound=TrialConfig)

FAILURE_FIELDS: list[str] = ["trial_index", "status", "run", "reason", "duration_sec"]


class ProgressReporter:
    """Partial results of one trial, for Ax early stopping.

    Handed to an ``eval_fn`` that takes a ``reporter`` keyword. ``report(metrics, progression)``
    attaches the running metrics at ``progression`` (an increasing int, e.g. models completed)
    and returns True when the experiment's early-stopping strategy says to stop the trial; the
    ``eval_fn`` then returns ``TrialResult(status="early_stopped", metrics=<last values>)``.
    A completed result is attached at ``metadata["progression"]`` when set (report up to the
    step before the last and give the last one there), else at the last reported progression.
    Thread-safe (calls go through the experiment's client lock).
    """

    def __init__(self, experiment: Experiment[Any], trial_index: int):
        self._experiment = experiment
        self.trial_index = int(trial_index)
        self.should_stop = False

    def report(self, metrics: Mapping[str, MetricValue], progression: int) -> bool:
        self.should_stop = self._experiment._report_progress(self.trial_index, metrics, int(progression))
        return self.should_stop


def _accepts_reporter(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "reporter" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _release_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        logger.debug("Failed to release CUDA cache", exc_info=True)


def _ax_experiment(client: Client) -> Any:
    """Return the core Ax ``Experiment`` behind ``client``.

    The Ax 1.x ``Client`` API exposes no public accessor for trial statuses, arm
    parameters or raw data, so this reads the private ``client._experiment``. Keep
    every such access here so an Ax upgrade only needs one fix.
    """
    return client._experiment


def _params_key(params: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """Hashable, order-independent signature of an arm parameterization."""
    return tuple(sorted((str(k), repr(v)) for k, v in params.items()))


def _missing_setup(client: Client) -> str:
    """Name the part of the Ax setup a loaded client lacks ('' when complete).

    A crash between ``configure_experiment`` and ``configure_generation_strategy`` leaves an
    experiment that loads but cannot generate trials.
    """
    if _ax_experiment(client).optimization_config is None:
        return "optimization config"
    if getattr(client, "_maybe_generation_strategy", None) is None:
        return "generation strategy"
    return ""


def _apply_bo_settings(
    client: Client,
    *,
    device: str | None,
    optimizer_kwargs: Mapping[str, Any] | None,
    fit_tracking_metrics: bool,
) -> None:
    """Set how the client's BO (model-based) nodes fit and pick candidates, in place.

    Applied to the live generation strategy on every start, a resumed one included: Ax builds
    a fresh model from these settings at each BO step, and the strategy (its current node and
    history) is kept. ``device``/``optimizer_kwargs`` ``None`` keep the stored values.
    ``fit_tracking_metrics=False`` skips the surrogate models of tracking metrics, which Ax
    fits by default but never uses to pick a candidate.
    """
    import torch

    gs = client._generation_strategy_or_choose()
    bo_specs = [s for n in gs._nodes for s in n.generator_specs if "surrogate_spec" in s.generator_kwargs]
    if not bo_specs:
        if optimizer_kwargs or device is not None:
            raise ValueError("BO settings given, but the generation strategy has no BO node")
        return
    for spec in bo_specs:
        spec.generator_kwargs["fit_tracking_metrics"] = bool(fit_tracking_metrics)
        if device is not None:
            spec.generator_kwargs["torch_device"] = torch.device(device)
        if optimizer_kwargs:
            gen_options = dict(spec.generator_gen_kwargs.get("model_gen_options") or {})
            gen_options["optimizer_kwargs"] = {
                **dict(gen_options.get("optimizer_kwargs") or {}),
                **dict(optimizer_kwargs),
            }
            spec.generator_gen_kwargs["model_gen_options"] = gen_options


_AX_DEPENDENTS_DECODING_FIXED = False


def _fix_ax_dependents_decoding() -> None:
    """Make Ax load hierarchical parameters whose values are not strings.

    Ax stores a parameter's ``dependents`` mapping as JSON, whose object keys are always
    strings: ``{True: [...]}`` comes back as ``{"true": [...]}``, which Ax 1.3 then rejects
    ("Value true in `dependents` argument is not among the parameter values"), so an
    experiment with a bool/int/float choice that has dependents cannot be resumed. This maps
    each key back to the parameter value it was written from. Idempotent.
    """
    global _AX_DEPENDENTS_DECODING_FIXED
    if _AX_DEPENDENTS_DECODING_FIXED:
        return
    import json

    from ax.storage.sqa_store.decoder import Decoder

    original = Decoder.parameter_from_sqa

    def parameter_from_sqa(self: Any, parameter_sqa: Any) -> Any:
        dependents = parameter_sqa.dependents
        values = list(parameter_sqa.choice_values or ())
        if parameter_sqa.fixed_value is not None:
            values.append(parameter_sqa.fixed_value)
        stale = [k for k in dependents or () if isinstance(k, str) and k not in values]
        if not stale:
            return original(self, parameter_sqa)
        by_text: dict[str, Any] = {}
        for v in values:
            by_text.setdefault(json.dumps(v), v)
            by_text.setdefault(str(v), v)
        parameter_sqa.dependents = {
            (by_text.get(k, k) if k in stale else k): deps for k, deps in dependents.items()
        }
        try:
            return original(self, parameter_sqa)
        finally:
            parameter_sqa.dependents = dependents

    Decoder.parameter_from_sqa = parameter_from_sqa  # type: ignore[method-assign]
    _AX_DEPENDENTS_DECODING_FIXED = True


def _ensure_sqlite_db(url: str) -> None:
    """Bind Ax's SQLAlchemy engine/session factory to `url` and ensure schema tables exist."""
    from ax.storage.sqa_store.db import (
        create_all_tables,
        get_engine,
        init_engine_and_session_factory,
    )

    _fix_ax_dependents_decoding()
    init_engine_and_session_factory(url=url, force_init=True)
    create_all_tables(get_engine())


class Experiment(Generic[TConfig]):
    """
    Lightweight, SQLite-backed Ax 1.3 experiment runner for hyperparameter optimization (incl. architecture search).

    Folder layout (`<output_dir>/<name>/`):
    ```
    <output_dir>/<name>/
    ├── ax.db                 # SQLite source of truth (Ax Client auto-persists)
    ├── template.yaml         # Search space + fixed params + constraints snapshot
    ├── experiment.yaml       # Experiment configuration metadata
    ├── summary.csv           # Human-readable trial table (client.summarize())
    ├── failures.csv          # One row per failed trial (status, run, reason, duration)
    ├── best/                 # Best / Pareto-optimal trial configs + best_summary.json
    └── trials/
        └── trial_000/        # Also parallelazy PluginManager work_dir
            ├── config.yaml   # Immutable Ax input TrialConfig
            ├── effective_config.yaml  # Optional post-trial overrides (e.g. best_epoch)
            ├── result.json   # Metrics, status, duration, metadata, errors
            └── logs/         # parallelazy log_dir (<run_id>/manager.log, ...)
    ```
    """

    def __init__(
        self,
        name: str,
        template: TemplateBase,
        objective: str,
        *,
        trial_pipeline_cls: type[TrialPipeline] | None = None,
        eval_fn: Callable[[TConfig], TrialResult | dict[str, MetricValue]] | None = None,
        config_cls: type[TConfig] = TrialConfig,  # type: ignore[assignment]
        pipeline_options: PipelineOptions | None = None,
        outcome_constraints: Sequence[str] | None = None,
        tracking_metrics: Sequence[str] | None = None,
        output_dir: str = "output",
        generation_method: str = "fast",
        initialization_budget: int | None = None,
        initialize_with_center: bool = True,
        parallel_init: int = 1,
        parallel_bo: int = 1,
        gpu_ids: Sequence[int] | None = None,
        trial_timeout_sec: float | None = None,
        poll_interval: float = 0.25,
        oom_retries: int = 2,
        oom_backoff_sec: float = 15.0,
        oom_final_status: str = "abandoned",
        reconcile_running: str = "fail",
        random_seed: int | None = None,
        max_consecutive_failures: int | None = 10,
        bo_device: str | None = None,
        bo_optimizer_kwargs: Mapping[str, Any] | None = None,
        bo_fit_tracking_metrics: bool = False,
        early_stopping_strategy: Any | None = None,
    ):
        if trial_pipeline_cls is None and eval_fn is None:
            raise ValueError("Provide either `trial_pipeline_cls` or `eval_fn`.")
        if oom_final_status not in ("abandoned", "failed"):
            raise ValueError("`oom_final_status` must be 'abandoned' or 'failed'.")
        if reconcile_running not in ("fail", "abandon"):
            raise ValueError("`reconcile_running` must be 'fail' or 'abandon'.")

        self.name = name
        self.template = template
        self.objective = objective
        self.trial_pipeline_cls = trial_pipeline_cls
        self.eval_fn = eval_fn
        self.config_cls = config_cls
        self.pipeline_options = pipeline_options or PipelineOptions()
        self.outcome_constraints = list(outcome_constraints) if outcome_constraints else None
        self.tracking_metrics = list(tracking_metrics) if tracking_metrics else None

        self.generation_method = generation_method
        self.initialization_budget = initialization_budget
        self.initialize_with_center = initialize_with_center
        # BO candidate generation (main process): torch device for the surrogate fit and the
        # acquisition optimisation, BoTorch optimizer options (e.g. num_restarts, raw_samples;
        # Ax defaults 20 / 1024), and whether tracking metrics get a surrogate (Ax default
        # True; they never steer the search, and their fits dominated the BO step). Applied
        # on every start, a resumed experiment included (``_apply_bo_settings``).
        self.bo_device = bo_device
        self.bo_optimizer_kwargs = dict(bo_optimizer_kwargs) if bo_optimizer_kwargs else None
        self.bo_fit_tracking_metrics = bool(bo_fit_tracking_metrics)
        # Ax early stopping (e.g. ax.early_stopping.strategies.PercentileEarlyStoppingStrategy)
        # on the partial results an eval_fn reports through ProgressReporter; set on every
        # start, like the BO settings.
        self.early_stopping_strategy = early_stopping_strategy
        self._client_lock = threading.RLock()
        self._last_progression: dict[int, int] = {}

        self.parallel_init = max(1, int(parallel_init))
        self.parallel_bo = max(1, int(parallel_bo))
        self.gpu_ids = list(gpu_ids) if gpu_ids is not None else None
        self.trial_timeout_sec = trial_timeout_sec
        self.poll_interval = poll_interval

        self.oom_retries = max(0, int(oom_retries))
        self.oom_backoff_sec = float(oom_backoff_sec)
        self.oom_final_status = oom_final_status
        self.reconcile_running = reconcile_running
        self.random_seed = random_seed
        self.max_consecutive_failures = max_consecutive_failures

        # Directory layout
        self.exp_dir = os.path.abspath(os.path.join(output_dir, self.name))
        self.trials_dir = os.path.join(self.exp_dir, "trials")
        self.best_dir = os.path.join(self.exp_dir, "best")
        self.db_path = os.path.join(self.exp_dir, "ax.db")
        os.makedirs(self.trials_dir, exist_ok=True)
        os.makedirs(self.best_dir, exist_ok=True)

        self._db_url = f"sqlite:///{self.db_path}"
        self.storage_config = StorageConfig(url=self._db_url)
        self.failures_path = os.path.join(self.exp_dir, "failures.csv")
        self.client: Client = self._init_or_resume_client()
        if self.early_stopping_strategy is not None:
            self.client.set_early_stopping_strategy(self.early_stopping_strategy)
        self._save_experiment_metadata()

    @property
    def is_multi_objective(self) -> bool:
        return "," in self.objective

    # -------------------------------------------------------------------------
    # SQLite Lifecycle & Resumption
    # -------------------------------------------------------------------------
    def _init_or_resume_client(self) -> Client:
        existed = os.path.exists(self.db_path) and os.path.getsize(self.db_path) > 0
        _ensure_sqlite_db(self._db_url)

        if existed:
            loaded_client = None
            try:
                loaded_client = Client.load_from_database(
                    experiment_name=self.name,
                    storage_config=self.storage_config,
                )
                missing = _missing_setup(loaded_client)
                if missing:
                    raise ValueError(f"saved experiment is incomplete (no {missing})")
                logger.info("Resumed Ax experiment '%s' from %s", self.name, self.db_path)
            except Exception as exc:
                loaded_client = None
                self._set_aside_unloadable_db(exc)
            if loaded_client is not None:
                self._reconcile_interrupted_trials(loaded_client)
                self._apply_bo_settings(loaded_client)
                return loaded_client

        client = Client(storage_config=self.storage_config, random_seed=self.random_seed)
        client.configure_experiment(
            name=self.name,
            parameters=self.template.to_parameter_configs(),
            parameter_constraints=self.template.get_constraints() or None,
        )
        client.configure_optimization(
            objective=self.objective,
            outcome_constraints=self.outcome_constraints,
        )
        if self.tracking_metrics:
            client.configure_tracking_metrics(metric_names=self.tracking_metrics)

        init_budget = self.initialization_budget
        if init_budget is None and self.parallel_init > 1:
            init_budget = max(5, self.parallel_init)
            self.initialization_budget = init_budget

        client.configure_generation_strategy(
            method=self.generation_method,  # type: ignore[arg-type]
            initialization_budget=init_budget,
            initialize_with_center=self.initialize_with_center,
            allow_exceeding_initialization_budget=(self.parallel_init > 1),
            torch_device=self.bo_device,
        )
        self._apply_bo_settings(client)
        return client

    def _apply_bo_settings(self, client: Client) -> None:
        _apply_bo_settings(
            client,
            device=self.bo_device,
            optimizer_kwargs=self.bo_optimizer_kwargs,
            fit_tracking_metrics=self.bo_fit_tracking_metrics,
        )

    def _set_aside_unloadable_db(self, exc: Exception) -> None:
        """Handle an ``ax.db`` that exists but cannot be resumed.

        Typically a run that crashed while configuring the experiment: the experiment row is
        saved, the rest (optimization config, generation strategy) is not. Ax refuses to create
        a second experiment with the same name in that file, so the file is renamed to
        ``ax.db.unloadable-<UTC>`` (kept, not deleted) and a new one is started. When trials
        already finished (a ``result.json`` on disk) nothing is moved: silently starting over
        would throw them away, so this raises instead.
        """
        finished = 0
        if os.path.isdir(self.trials_dir):
            finished = sum(
                os.path.exists(os.path.join(self.trials_dir, d, "result.json")) for d in os.listdir(self.trials_dir)
            )
        if finished:
            raise RuntimeError(
                f"Cannot resume Ax experiment '{self.name}' from {self.db_path} ({exc}), and {finished} "
                f"trial(s) already finished in {self.trials_dir}. Not starting over automatically: move "
                "the experiment directory aside to restart, or repair the database."
            ) from exc
        from ax.storage.sqa_store.db import get_engine

        get_engine().dispose()  # drop pooled connections to the old file before renaming it
        aside = f"{self.db_path}.unloadable-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        os.replace(self.db_path, aside)
        logger.warning(
            "Could not resume Ax experiment '%s' (%s) and no trial had finished: moved the database "
            "to %s and starting a new experiment.",
            self.name,
            exc,
            aside,
        )
        _ensure_sqlite_db(self._db_url)

    def _reconcile_interrupted_trials(self, client: Client) -> None:
        """Handle trials left in RUNNING state if a previous process crashed."""
        running_indices = [
            idx
            for idx, trial in _ax_experiment(client).trials.items()
            if trial.status == TrialStatus.RUNNING
        ]
        if not running_indices:
            return
        for idx in running_indices:
            if self.reconcile_running == "abandon":
                client.mark_trial_abandoned(trial_index=idx)
            else:
                client.mark_trial_failed(trial_index=idx, failed_reason="Interrupted prior to completion")
        logger.warning(
            "Reconciled %d leftover RUNNING trials (%s): %s",
            len(running_indices),
            self.reconcile_running,
            running_indices,
        )

    def _save_experiment_metadata(self) -> None:
        self.template.save(os.path.join(self.exp_dir, "template.yaml"))
        meta = {
            "name": self.name,
            "objective": self.objective,
            "is_multi_objective": self.is_multi_objective,
            "outcome_constraints": self.outcome_constraints or [],
            "tracking_metrics": self.tracking_metrics or [],
            "generation_method": self.generation_method,
            "initialization_budget": self.initialization_budget,
            "parallel_init": self.parallel_init,
            "parallel_bo": self.parallel_bo,
            "bo_device": self.bo_device,
            "bo_optimizer_kwargs": self.bo_optimizer_kwargs,
            "bo_fit_tracking_metrics": self.bo_fit_tracking_metrics,
            "config_cls": f"{self.config_cls.__module__}.{self.config_cls.__qualname__}",
            "db_path": self.db_path,
        }
        with open(os.path.join(self.exp_dir, "experiment.yaml"), "w", encoding="utf-8") as f:
            yaml.dump(meta, f, sort_keys=False)

    # -------------------------------------------------------------------------
    # Warm-Start from Prior SQLite Experiment (Foundation for Future Variants)
    # -------------------------------------------------------------------------
    def warm_start_from(
        self,
        prior_db_path: str,
        prior_experiment_name: str,
        filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> int:
        """
        Attach completed trials from a prior SQLite Ax experiment as warm-start
        observations. Returns the number of trials attached.

        Idempotent: a prior trial whose parameters already belong to a COMPLETED
        trial of this experiment (e.g. from an earlier warm start) is skipped.
        """
        prior_url = f"sqlite:///{os.path.abspath(prior_db_path)}"
        _ensure_sqlite_db(prior_url)
        try:
            prior_storage = StorageConfig(url=prior_url)
            prior_client = Client.load_from_database(
                experiment_name=prior_experiment_name,
                storage_config=prior_storage,
            )
            prior_exp = _ax_experiment(prior_client)
            data_df = prior_exp.lookup_data().df

            extracted: list[tuple[dict[str, Any], dict[str, MetricValue]]] = []
            for idx, trial in prior_exp.trials.items():
                arm = getattr(trial, "arm", None)
                if trial.status != TrialStatus.COMPLETED or arm is None:
                    continue
                params = dict(arm.parameters)
                if filter_fn is not None and not filter_fn(params):
                    continue

                trial_rows = data_df[data_df["trial_index"] == idx]
                if trial_rows.empty:
                    continue
                raw_data: dict[str, MetricValue] = {}
                for _, row in trial_rows.iterrows():
                    row_any: Any = row
                    mean = float(row_any["mean"])
                    sem = row_any.get("sem")
                    if sem is not None and sem == sem:  # not NaN
                        raw_data[str(row_any["metric_name"])] = (mean, float(sem))
                    else:
                        raw_data[str(row_any["metric_name"])] = mean
                extracted.append((params, raw_data))
        finally:
            # Re-bind Ax SQLAlchemy session factory back to this experiment's DB
            _ensure_sqlite_db(self._db_url)

        seen = {
            _params_key(trial.arm.parameters)
            for trial in _ax_experiment(self.client).trials.values()
            if trial.status == TrialStatus.COMPLETED and getattr(trial, "arm", None) is not None
        }
        attached = 0
        for params, raw_data in extracted:
            if _params_key(params) in seen:
                continue
            new_idx = self.client.attach_trial(parameters=params)
            self.client.complete_trial(trial_index=new_idx, raw_data=raw_data)
            attached += 1

        logger.info(
            "Warm-started '%s' with %d completed trials from '%s'",
            self.name,
            attached,
            prior_experiment_name,
        )
        return attached

    # -------------------------------------------------------------------------
    # Trial Execution Helpers
    # -------------------------------------------------------------------------
    def _trial_dir(self, trial_index: int, *, create: bool = True) -> str:
        tdir = os.path.join(self.trials_dir, f"trial_{trial_index:03d}")
        if create:
            os.makedirs(tdir, exist_ok=True)
        return tdir

    def _build_trial_config(
        self,
        trial_index: int,
        params: Mapping[str, Any],
        gpu_id: int | None = None,
    ) -> TConfig:
        tdir = self._trial_dir(trial_index)
        config = self.config_cls.from_trial(
            params=params,
            fixed=self.template.get_fixed(),
            experiment_name=self.name,
            trial_index=trial_index,
            trial_dir=tdir,
            gpu_id=gpu_id,
        )
        config.save(os.path.join(tdir, "config.yaml"))
        return config

    def _run_single_trial(self, config: TConfig) -> TrialResult:
        if self.trial_pipeline_cls is not None:
            pipeline = self.trial_pipeline_cls(config=config, options=self.pipeline_options)
            return pipeline.execute(
                timeout_sec=self.trial_timeout_sec,
                poll_interval=self.poll_interval,
            )

        if self.eval_fn is None:
            raise RuntimeError("Experiment requires either trial_pipeline_cls or eval_fn.")
        t0 = time.monotonic()
        try:
            if _accepts_reporter(self.eval_fn):
                reporter = ProgressReporter(self, int(getattr(config, "trial_index", -1)))
                out = self.eval_fn(config, reporter=reporter)  # type: ignore[call-arg]
            else:
                out = self.eval_fn(config)
            if isinstance(out, TrialResult):
                return out
            return TrialResult(
                status="completed",
                metrics=dict(out),
                duration_sec=time.monotonic() - t0,
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            return TrialResult(
                status="oom" if is_oom_error(msg) else "error",
                duration_sec=time.monotonic() - t0,
                errors={"eval_fn": [msg]},
                reason=msg,
            )

    def _report_progress(self, trial_index: int, metrics: Mapping[str, MetricValue], progression: int) -> bool:
        """Attach partial ``metrics`` at ``progression``; True if the trial should stop early."""
        with self._client_lock:
            try:
                self.client.attach_data(trial_index=trial_index, raw_data=dict(metrics), progression=progression)
                self._last_progression[trial_index] = progression
            except Exception as exc:
                logger.warning("Trial #%d: could not attach progress %d: %s", trial_index, progression, exc)
                return False
            if self.early_stopping_strategy is None:
                return False
            try:
                stop = bool(self.client.should_stop_trial_early(trial_index=trial_index))
            except Exception as exc:
                logger.warning("Trial #%d: early-stopping check failed: %s", trial_index, exc)
                return False
        if stop:
            logger.info("Trial #%d: early stop at progression %d.", trial_index, progression)
        return stop

    def _log_failure(self, trial_index: int, result: TrialResult) -> None:
        """Append one row to ``failures.csv``."""
        reason = (result.reason or "").strip().splitlines()
        row = {
            "trial_index": trial_index,
            "status": result.status,
            "run": str(result.metadata.get("failed_run", "")),
            "reason": (reason[0] if reason else "")[:500],
            "duration_sec": f"{result.duration_sec:.1f}",
        }
        new = not os.path.exists(self.failures_path)
        with open(self.failures_path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FAILURE_FIELDS)
            if new:
                writer.writeheader()
            writer.writerow(row)

    def failure_counts(self) -> dict[str, int]:
        """Failed trials per status (``failures.csv``)."""
        if not os.path.exists(self.failures_path):
            return {}
        counts: dict[str, int] = {}
        with open(self.failures_path, newline="") as fh:
            for row in csv.DictReader(fh):
                counts[row["status"]] = counts.get(row["status"], 0) + 1
        return counts

    def _record_trial_result(self, trial_index: int, config: TConfig, result: TrialResult) -> None:
        with self._client_lock:
            self._record_trial_result_locked(trial_index, config, result)

    def _record_trial_result_locked(self, trial_index: int, config: TConfig, result: TrialResult) -> None:
        tdir = self._trial_dir(trial_index)
        result.save(os.path.join(tdir, "result.json"))

        if result.effective_overrides:
            eff_cfg = config.with_updates(**result.effective_overrides)
            eff_cfg.save(os.path.join(tdir, "effective_config.yaml"))

        if result.is_completed:
            # final data at its own progression (``metadata["progression"]``, e.g. all models
            # done) or else the last reported one, so early-stopping curves have no row
            # without a progression
            last = self._last_progression.pop(trial_index, None)
            final = result.metadata.get("progression", last)
            self.client.complete_trial(
                trial_index=trial_index,
                raw_data=result.metrics,
                progression=None if final is None else int(final),
            )
            logger.info("Trial #%d completed (%.1fs): %s", trial_index, result.duration_sec, result.metrics)
            return
        if result.status == "early_stopped":
            self.client.mark_trial_early_stopped(trial_index=trial_index)
            logger.info("Trial #%d early-stopped (%.1fs): %s", trial_index, result.duration_sec, result.metrics)
            return
        self._log_failure(trial_index, result)
        if result.is_oom:
            if self.oom_final_status == "failed":
                self.client.mark_trial_failed(trial_index=trial_index, failed_reason=result.reason or "CUDA OOM")
            else:
                self.client.mark_trial_abandoned(trial_index=trial_index)
            logger.warning("Trial #%d marked %s after OOM: %s", trial_index, self.oom_final_status, result.reason)
        elif result.status in ("timeout", "stalled"):
            self.client.mark_trial_failed(trial_index=trial_index, failed_reason=result.reason or f"Trial {result.status}")
            logger.warning("Trial #%d %s: %s", trial_index, "stalled" if result.status == "stalled" else "timed out", result.reason)
        else:
            self.client.mark_trial_failed(trial_index=trial_index, failed_reason=result.reason or "Trial error")
            logger.warning("Trial #%d failed: %s", trial_index, result.reason)

    def _current_concurrency(self, remaining: int) -> int:
        completed = sum(
            1 for t in _ax_experiment(self.client).trials.values() if t.status == TrialStatus.COMPLETED
        )
        init_budget = self.initialization_budget if self.initialization_budget is not None else 5
        in_init = completed < init_budget
        workers = self.parallel_init if in_init else self.parallel_bo
        if self.gpu_ids is not None and len(self.gpu_ids) > 0:
            workers = min(workers, len(self.gpu_ids)) if workers > 1 else workers
        return max(1, min(workers, remaining))

    def _retry_oom_solo(
        self,
        trial_index: int,
        params: Mapping[str, Any],
        *,
        already_solo: bool = False,
    ) -> None:
        """
        Re-run a trial that hit OOM solo (concurrency=1) with backoff retries
        to handle both parallel-batch contention and transient shared-GPU load.
        """
        gpu_id = self.gpu_ids[0] if self.gpu_ids else None
        config = self._build_trial_config(trial_index, params, gpu_id=gpu_id)

        last_result: TrialResult | None = None
        total_attempts = self.oom_retries if already_solo else 1 + self.oom_retries
        if already_solo and self.oom_backoff_sec > 0:
            time.sleep(self.oom_backoff_sec)
        for attempt in range(1, total_attempts + 1):
            _release_cuda_cache()
            logger.info(
                "Trial #%d solo OOM retry %d/%d...",
                trial_index,
                attempt,
                total_attempts,
            )
            result = self._run_single_trial(config)
            last_result = result
            if not result.is_oom:
                self._record_trial_result(trial_index, config, result)
                return
            if attempt < total_attempts and self.oom_backoff_sec > 0:
                time.sleep(self.oom_backoff_sec)

        if last_result is None:
            raise RuntimeError("Solo OOM retry completed with no trial result.")
        self._record_trial_result(trial_index, config, last_result)

    # -------------------------------------------------------------------------
    # Main Optimization Loop
    # -------------------------------------------------------------------------
    def run(
        self,
        n_trials: int,
        fixed_parameters: dict[str, Any] | None = None,
    ) -> list[tuple[TConfig, dict[str, tuple[float, float | None]], int]]:
        """
        Run (or resume) until `n_trials` trials have reached a terminal state
        (`COMPLETED` / `ABANDONED` / `EARLY_STOPPED`), then export summary and
        best/Pareto configs.
        """
        consecutive_failures = 0
        while True:
            terminal_count = sum(
                1
                for t in _ax_experiment(self.client).trials.values()
                if t.status in (TrialStatus.COMPLETED, TrialStatus.ABANDONED, TrialStatus.EARLY_STOPPED)
            )
            remaining = n_trials - terminal_count
            if remaining <= 0:
                break

            batch_size = self._current_concurrency(remaining)
            trials_batch = self.client.get_next_trials(
                max_trials=batch_size,
                fixed_parameters=fixed_parameters,
            )
            if not trials_batch:
                break

            oom_deferred: list[tuple[int, Mapping[str, Any], bool]] = []

            if len(trials_batch) == 1:
                t_idx, params = next(iter(trials_batch.items()))
                gpu_id = self.gpu_ids[0] if self.gpu_ids else None
                config = self._build_trial_config(t_idx, params, gpu_id=gpu_id)
                result = self._run_single_trial(config)
                if result.is_oom and self.oom_retries > 0:
                    oom_deferred.append((t_idx, params, True))
                else:
                    self._record_trial_result(t_idx, config, result)
            else:
                configs: dict[int, TConfig] = {}
                with ThreadPoolExecutor(max_workers=len(trials_batch)) as executor:
                    futures = {}
                    for slot, (t_idx, params) in enumerate(trials_batch.items()):
                        gpu_id = self.gpu_ids[slot % len(self.gpu_ids)] if self.gpu_ids else None
                        cfg = self._build_trial_config(t_idx, params, gpu_id=gpu_id)
                        configs[t_idx] = cfg
                        futures[executor.submit(self._run_single_trial, cfg)] = (t_idx, params)

                    for future in as_completed(futures):
                        t_idx, params = futures[future]
                        result = future.result()
                        if result.is_oom:
                            logger.warning(
                                "Trial #%d hit OOM during parallel batch (%d workers); deferring to solo retry.",
                                t_idx,
                                len(trials_batch),
                            )
                            oom_deferred.append((t_idx, params, False))
                        else:
                            self._record_trial_result(t_idx, configs[t_idx], result)

            for t_idx, params, already_solo in oom_deferred:
                self._retry_oom_solo(t_idx, params, already_solo=already_solo)

            self.export_summary()

            ax_trials = _ax_experiment(self.client).trials
            batch_completed = any(
                ax_trials[idx].status in (TrialStatus.COMPLETED, TrialStatus.EARLY_STOPPED)
                for idx in trials_batch
                if idx in ax_trials
            )
            if batch_completed:
                consecutive_failures = 0
            else:
                consecutive_failures += len(trials_batch)
                if (
                    self.max_consecutive_failures is not None
                    and consecutive_failures >= self.max_consecutive_failures
                ):
                    logger.error(
                        "Experiment %r aborting after %d consecutive trial failures.",
                        self.name,
                        consecutive_failures,
                    )
                    raise RuntimeError(
                        f"Experiment {self.name!r} aborted after {consecutive_failures} consecutive trial failures."
                    )

        return self.export_best()

    # -------------------------------------------------------------------------
    # Reporting & Best Extraction
    # -------------------------------------------------------------------------
    def get_best(
        self,
        use_model_predictions: bool = False,
    ) -> list[tuple[TConfig, dict[str, tuple[float, float | None]], int]]:
        """
        Return best trial(s) as `[(TrialConfig, prediction_dict, trial_index), ...]`.
        Dispatches to `get_pareto_frontier()` for MOO and `get_best_parameterization()`
        for single-objective experiments.
        """
        fixed = self.template.get_fixed()
        items: list[tuple[Mapping[str, Any], Mapping[str, Any], int]] = []

        if self.is_multi_objective:
            frontier = self.client.get_pareto_frontier(use_model_predictions=use_model_predictions)
            for params, pred, t_idx, _arm_name in frontier:
                items.append((params, pred, int(t_idx)))
        else:
            params, pred, t_idx, _arm_name = self.client.get_best_parameterization(
                use_model_predictions=use_model_predictions
            )
            items.append((params, pred, int(t_idx)))

        results: list[tuple[TConfig, dict[str, tuple[float, float | None]], int]] = []
        for item_params, item_pred, t_idx in items:
            cfg = self.config_cls.from_trial(
                params=item_params,
                fixed=fixed,
                experiment_name=self.name,
                trial_index=t_idx,
                trial_dir=self._trial_dir(t_idx, create=False),
            )
            results.append((cfg, dict(item_pred), t_idx))
        return results

    def export_summary(self) -> str:
        """Write human-readable `summary.csv` from `client.summarize()`."""
        csv_path = os.path.join(self.exp_dir, "summary.csv")
        try:
            df = self.client.summarize()
            df.to_csv(csv_path, index=False)
        except Exception as exc:
            logger.debug("Skipping summary.csv export: %s", exc)
        return csv_path

    def export_best(
        self,
        use_model_predictions: bool = False,
    ) -> list[tuple[TConfig, dict[str, tuple[float, float | None]], int]]:
        """Export best / Pareto frontier configs to `best/` and write `best_summary.json`."""
        self.export_summary()
        try:
            best_items = self.get_best(use_model_predictions=use_model_predictions)
        except Exception as exc:
            logger.warning("Could not extract best parameterization: %s", exc)
            return []

        for fname in os.listdir(self.best_dir):
            if fname.startswith("trial_") and fname.endswith(".yaml"):
                os.remove(os.path.join(self.best_dir, fname))

        summary_entries = []
        for cfg, pred, t_idx in best_items:
            cfg.save(os.path.join(self.best_dir, f"trial_{t_idx:03d}.yaml"))
            summary_entries.append(
                {
                    "trial_index": t_idx,
                    "config_file": f"trial_{t_idx:03d}.yaml",
                    "predictions": {
                        k: [float(v[0]), None if v[1] is None else float(v[1])]
                        if isinstance(v, tuple)
                        else float(v)
                        for k, v in pred.items()
                    },
                }
            )

        atomic_write_json(
            os.path.join(self.best_dir, "best_summary.json"),
            {
                "experiment_name": self.name,
                "objective": self.objective,
                "best_trials": summary_entries,
            },
            sort_keys=False,
        )
        return best_items
