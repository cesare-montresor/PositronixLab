"""Lightweight CLI runner for head-to-head Atlas vs. SOTA modularity benchmarks.

Protocol: masks are discovered on each subtask's **train** split and evaluated on its
**test** split (``val`` if the provider has no test split). Discovery budgets default to the
papers' values (Csordás: 20k mask steps; Lepori/NeuroSurgeon continuous sparsification:
90 epochs, ``l0_lambda=1e-8``, ``lr=1e-2``); ``--epochs N`` overrides every method's budget
(for quick smoke runs).

Usage:
    python -m positronixlab.tasks.benchmark_cli \\
        --dataset csordas:add_mul \\
        --model csordas:mlp \\
        --methods atlas,csordas,random \\
        --modes retain,zero_ablate,complement_sampled \\
        --output-dir /tmp/bench_out
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from positronixlab.baselines.csordas.discoverer import CsordasGumbelDiscoverer
from positronixlab.baselines.loader import DataProviderLoader, ModelLoader
from positronixlab.baselines.neurosurgeon.discoverer import NeuroSurgeonDiscoverer
from positronixlab.tasks.atlas_discoverer import AtlasDiscoverer
from positronixlab.tasks.benchmarks import (
    BenchmarkReport,
    ModularityBenchmark,
    make_accuracy_fn,
    resolve_split_loader,
    resolve_subtask_criterion,
)
from positronixlab.tasks.discoverer import RandomMaskDiscoverer
from positronixlab.tasks.masks import AblationMode, BiasMode, SubnetworkMask


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m positronixlab.tasks.benchmark_cli",
        description="Run head-to-head Atlas vs. SOTA modularity benchmarks.",
    )
    parser.add_argument("--dataset", required=True, help="Registered DataProviderLoader name (e.g. csordas:add_mul)")
    parser.add_argument("--model", required=True, help="Registered ModelLoader name (e.g. csordas:mlp)")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint bundle path to load")
    parser.add_argument(
        "--methods",
        default="atlas,csordas,random",
        help="Comma-separated discovery methods: atlas,csordas,neurosurgeon,random",
    )
    parser.add_argument("--bias-mode", default="keep", choices=["keep", "mask"])
    parser.add_argument(
        "--modes",
        default="retain,zero_ablate,complement_sampled",
        help="Comma-separated ablation modes",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override every method's discovery budget with N epochs (default: per-method paper budgets)",
    )
    parser.add_argument("--atlas-epochs", type=int, default=3, help="Atlas fitting epochs")
    parser.add_argument("--csordas-steps", type=int, default=20000, help="Csordás mask steps (paper: 20k)")
    parser.add_argument("--ns-epochs", type=int, default=90, help="NeuroSurgeon epochs (Lepori: 90)")
    parser.add_argument("--ns-l0-lambda", type=float, default=1e-8, help="NeuroSurgeon L0 weight (Lepori: 1e-8)")
    parser.add_argument("--ns-lr", type=float, default=1e-2, help="NeuroSurgeon mask lr (Lepori: 1e-2 or 1e-4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="cpu", help="Torch device (cpu or cuda)")
    parser.add_argument("--output-dir", required=True, help="Directory for report.json and report.csv")
    return parser


def run_benchmark_cli(argv: Sequence[str] | None = None) -> BenchmarkReport:
    args = build_arg_parser().parse_args(argv)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    dp: Any = DataProviderLoader.create(args.dataset)
    if args.checkpoint:
        model = ModelLoader.load(args.model, checkpoint=args.checkpoint).to(device)
    else:
        kwargs = ModelLoader.infer_kwargs(args.model, dp)
        model = ModelLoader.create(args.model, **kwargs).to(device)

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    modes: tuple[AblationMode, ...] = tuple(
        m.strip() for m in args.modes.split(",") if m.strip()  # type: ignore[misc]
    )
    bias_mode: BiasMode = args.bias_mode

    def _split_loaders(split: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if hasattr(dp, "list_subtasks"):
            for s_name in dp.list_subtasks():
                ldr = resolve_split_loader(dp.get_subtask(s_name), split)
                if ldr is not None:
                    out[s_name] = ldr
        if not out:
            ldr = resolve_split_loader(dp, split)
            if ldr is not None:
                out["full"] = ldr
        return out

    discover_loaders = _split_loaders("train")
    eval_split = "test"
    eval_loaders = _split_loaders(eval_split)
    if not eval_loaders:
        eval_split = "val"
        eval_loaders = _split_loaders(eval_split)
    if not discover_loaders or not eval_loaders:
        raise ValueError(f"{args.dataset!r} must provide train and test (or val) loaders")
    eval_loaders = {k: v for k, v in eval_loaders.items() if k in discover_loaders}
    ref_loader = resolve_split_loader(dp, "train") or next(iter(discover_loaders.values()))

    override = args.epochs
    masks_by_method: dict[str, dict[str, SubnetworkMask | Sequence[SubnetworkMask]]] = {}

    for method in methods:
        if method == "atlas":
            atlas = AtlasDiscoverer(atlas_epochs=override or args.atlas_epochs, top_cluster_fraction=0.5)
            masks_by_method["atlas"] = dict(atlas.discover_subtasks(model, ref_loader, discover_loaders))
        elif method == "csordas":
            per_sub: dict[str, SubnetworkMask | Sequence[SubnetworkMask]] = {}
            for s_name, ldr in discover_loaders.items():
                crit = resolve_subtask_criterion(dp, subtask=s_name)
                disc = CsordasGumbelDiscoverer(
                    epochs=override or 1,
                    max_steps=None if override else args.csordas_steps,
                    loss_fn=crit,
                    seed=args.seed,
                )
                per_sub[s_name] = disc.discover(model, ldr, mask_name=f"csordas_{s_name}")
            masks_by_method["csordas"] = per_sub
        elif method == "neurosurgeon":
            per_sub_ns: dict[str, SubnetworkMask | Sequence[SubnetworkMask]] = {}
            for s_name, ldr in discover_loaders.items():
                crit = resolve_subtask_criterion(dp, subtask=s_name)
                disc_ns = NeuroSurgeonDiscoverer(
                    epochs=override or args.ns_epochs,
                    l0_lambda=args.ns_l0_lambda,
                    lr=args.ns_lr,
                    loss_fn=crit,
                )
                per_sub_ns[s_name] = disc_ns.discover(model, ldr, mask_name=f"neurosurgeon_{s_name}")
            masks_by_method["neurosurgeon"] = per_sub_ns
        elif method == "random":
            per_sub_r: dict[str, SubnetworkMask | Sequence[SubnetworkMask]] = {}
            for s_name, ldr in discover_loaders.items():
                disc_r = RandomMaskDiscoverer(density=0.5, granularity="unit", seed=args.seed)
                per_sub_r[s_name] = disc_r.discover(model, ldr, mask_name=f"random_{s_name}")
            masks_by_method["random"] = per_sub_r
        else:
            raise ValueError(f"Unknown method: {method!r}")

    eval_fn = make_accuracy_fn(dp)
    benchmark = ModularityBenchmark(
        eval_fn=eval_fn,
        modes=modes,
        bias_mode=bias_mode,
        seed=args.seed,
    )
    report = benchmark.compare_methods(
        model,
        masks_by_method,
        eval_loaders,
        dataset_name=args.dataset,
        model_arch=args.model,
        metadata={"discover_split": "train", "eval_split": eval_split, "epochs_override": override},
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report.save_json(out_dir / "report.json")
    report.save_csv(out_dir / "report.csv")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    run_benchmark_cli(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
