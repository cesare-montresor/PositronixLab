from pathlib import Path

import torch

from positronixlab.modularspace import AtlasMap, LayerMap


def test_atlas_map_roundtrip(tmp_path: Path):
    lm = LayerMap(
        positions=torch.randn(6, 3),
        labels=torch.tensor([0, 0, 1, 1, -1, -1]),
        metric="cosine",
        centroids=torch.randn(2, 3),
        best_k=2,
        best_score=0.4,
        unit_rate=torch.rand(6, 2),
    )
    amap = AtlasMap(
        layers={"1": lm},
        label_names=["add", "mul"],
        config={"modular_space_distance": "cosine", "ablation_modes": ("retain", "zero_ablate")},
        metadata={"seed": 0, "baseline_dir": tmp_path},
    )
    path = amap.save(tmp_path / "atlas_map.pt")
    back = AtlasMap.load(path)
    assert back.label_names == ["add", "mul"]
    assert back.config["ablation_modes"] == ["retain", "zero_ablate"]
    assert back.metadata["baseline_dir"] == str(tmp_path)
    got = back.layers["1"]
    assert torch.equal(got.labels, lm.labels) and torch.allclose(got.positions, lm.positions)
    assert got.metric == "cosine" and got.best_k == 2
    assert back.unit_activity("1").shape == (6,)


def test_atlas_map_keeps_per_label_distributions(tmp_path: Path):
    lm = LayerMap(
        positions=torch.randn(6, 3),
        labels=torch.tensor([0, 0, 1, 1, -1, -1]),
        metric="cosine",
        unit_mean=torch.randn(6, 2),
        unit_std=torch.rand(6, 2),
        unit_rank_dist=torch.rand(6, 2, 20),
        cluster_ids=torch.tensor([0, 1]),
        cluster_rate=torch.rand(2, 2),
        cluster_unit_rate=torch.rand(2, 2),
        cluster_mean=torch.randn(2, 2),
        cluster_rank_dist=torch.rand(2, 2, 20),
    )
    back = AtlasMap.load(AtlasMap(layers={"1": lm}, label_names=["a", "b"]).save(tmp_path / "m.pt"))
    got = back.layers["1"]
    for name in ("unit_mean", "unit_std", "unit_rank_dist", "cluster_rate", "cluster_unit_rate",
                 "cluster_mean", "cluster_rank_dist"):
        assert torch.allclose(getattr(got, name), getattr(lm, name)), name
    assert got.cluster_ids is not None and got.cluster_ids.tolist() == [0, 1]
    assert got.unit_rate is None
