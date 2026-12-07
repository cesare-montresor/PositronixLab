"""Golden test: FC capture + scoring must stay bit-identical while CNN readouts are added.

The fixture was produced by this file on the code before the per-layer readout refactor.
Regenerate only on purpose: ``POSITRONIXLAB_REGEN_GOLDEN=1 pytest <this file>``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from positronixlab.modularobserver import ActivationCache
from positronixlab.modularobserver.activation_cache import infer_activation_types
from positronixlab.spacemath import activations_to_scores
from positronixlab.spacemath.spacemath import ActivationType

FIXTURE = Path(__file__).parent / "fixtures" / "fc_readout_golden.pt"
SCORERS = ("top_k", "batch_top_k", "unit_top_k", "participation_k", "sign_preserving_row", "sign_preserving_unit")


def _model() -> nn.Module:
    torch.manual_seed(1234)
    return nn.Sequential(
        nn.Linear(12, 32),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(32, 16),
        nn.LeakyReLU(0.1),
        nn.Linear(16, 4),
    ).eval()


def _loader() -> DataLoader:
    g = torch.Generator().manual_seed(99)
    x = torch.randn(96, 12, generator=g)
    y = torch.zeros(96, dtype=torch.long)
    return DataLoader(TensorDataset(x, y), batch_size=32, shuffle=False)


def _compute(tmp_path: Path) -> dict[str, object]:
    model = _model()
    layers = ["0", "3", "5"]
    out: dict[str, object] = {"activation_types": infer_activation_types(model, layers)}

    cache = ActivationCache(tmp_path / "acts", cache_mode="activations", cache_dtype="float32")
    meta, acts = cache.build(model, _loader(), device="cpu", target_layers=layers)
    out["observed_layers"] = {k: dict(v) for k, v in meta["observed_layers"].items()}
    out["activations"] = acts

    scores: dict[str, torch.Tensor] = {}
    for name, info in meta["observed_layers"].items():
        act_fn = ActivationType.get_function(info["activation_type"]) if info.get("activation_type") else None
        for scorer in SCORERS:
            for apply in (False, True):
                scores[f"{name}|{scorer}|{apply}"] = activations_to_scores(
                    acts[name],
                    layer_type=info["layer_type"],
                    score_method=scorer,
                    activation_fn=act_fn,
                    apply_activation=apply,
                    active_q=0.8,
                    top_k_factor=0.5,
                )
    out["scores"] = scores

    for scorer in ("top_k", "sign_preserving_row"):
        cache_s = ActivationCache(
            tmp_path / f"scores_{scorer}",
            cache_mode="scores",
            scoring=scorer,
            apply_activation=True,
            score_kwargs={"top_k_factor": 0.5},
        )
        _, s = cache_s.build(model, _loader(), device="cpu", target_layers=layers)
        out[f"scores_cache_{scorer}"] = s
    return out


def _assert_same(a: object, b: object, path: str = "") -> None:
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), path
        assert a.shape == b.shape and a.dtype == b.dtype, path
        assert torch.equal(a, b), f"{path}: max |diff| = {(a.float() - b.float()).abs().max().item()}"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), f"{path}: keys {set(a) ^ set(b)}"
        for k in a:
            _assert_same(a[k], b[k], f"{path}/{k}")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def test_fc_readout_matches_golden(tmp_path: Path) -> None:
    current = _compute(tmp_path)
    if os.environ.get("POSITRONIXLAB_REGEN_GOLDEN") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(current, FIXTURE)
        pytest.skip(f"golden fixture regenerated at {FIXTURE}")
    golden = torch.load(FIXTURE, weights_only=False)
    _assert_same(golden, current)
