"""Lightweight CLI runner for head-to-head Atlas vs. SOTA modularity benchmarks.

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
    parser.add_argument("--epochs", type=int, default=2, help="Discovery epochs per method")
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

    subtask_loaders: dict[str, Any] = {}
    if hasattr(dp, "list_subtasks"):
        for s_name in dp.list_subtasks():
            sub = dp.get_subtask(s_name)
            ldr = getattr(sub, "val", None) or getattr(sub, "test", None) or getattr(sub, "train", None)
            if ldr is not None:
                subtask_loaders[s_name] = ldr
    if not subtask_loaders:
        ldr = getattr(dp, "val", None) or getattr(dp, "test", None) or getattr(dp, "train", None)
        subtask_loaders["full"] = ldr

    ref_loader = getattr(dp, "val", None) or getattr(dp, "train", None) or next(iter(subtask_loaders.values()))
    masks_by_method: dict[str, dict[str, SubnetworkMask | Sequence[SubnetworkMask]]] = {}

    for method in methods:
        if method == "atlas":
            atlas = AtlasDiscoverer(atlas_epochs=args.epochs, top_cluster_fraction=0.5)
            masks_by_method["atlas"] = dict(
                atlas.discover_subtasks(model, ref_loader, subtask_loaders)
            )
        elif method == "csordas":
            per_sub: dict[str, SubnetworkMask | Sequence[SubnetworkMask]] = {}
            for s_name, ldr in subtask_loaders.items():
                crit = resolve_subtask_criterion(dp, subtask=s_name)
                disc = CsordasGumbelDiscoverer(
                    epochs=args.epochs, loss_fn=crit, seed=args.seed
                )
                per_sub[s_name] = disc.discover(model, ldr, mask_name=f"csordas_{s_name}")
            masks_by_method["csordas"] = per_sub
        elif method == "neurosurgeon":
            per_sub_ns: dict[str, SubnetworkMask | Sequence[SubnetworkMask]] = {}
            for s_name, ldr in subtask_loaders.items():
                crit = resolve_subtask_criterion(dp, subtask=s_name)
                disc_ns = NeuroSurgeonDiscoverer(epochs=args.epochs, loss_fn=crit)
                per_sub_ns[s_name] = disc_ns.discover(model, ldr, mask_name=f"neurosurgeon_{s_name}")
            masks_by_method["neurosurgeon"] = per_sub_ns
        elif method == "random":
            per_sub_r: dict[str, SubnetworkMask | Sequence[SubnetworkMask]] = {}
            for s_name, ldr in subtask_loaders.items():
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
        subtask_loaders,
        dataset_name=args.dataset,
        model_arch=args.model,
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
