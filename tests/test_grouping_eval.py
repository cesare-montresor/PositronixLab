"""Grouping test battery (positronixlab.tasks.grouping_eval) on a planted two-module MLP."""

from __future__ import annotations

import json
from functools import lru_cache

import pytest
import torch
import torch.nn as nn

from positronixlab.tasks import (
    BatteryConfig,
    EvalContext,
    Grouping,
    eval_agreement,
    eval_lesions,
    eval_masks,
    eval_redundancy,
    eval_stability,
    eval_structure,
    null_stat,
    random_like,
    run_battery,
    shuffle_grouping,
)

H = 12  # hidden units per module


def _data(n: int, seed: int) -> dict[str, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Label ``a``: inputs 0-3 carry the class (0/1); ``b``: inputs 4-7 (classes 2/3)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for t, (lo, c0) in {"a": (0, 0), "b": (4, 2)}.items():
        x = torch.zeros(n, 8)
        x[:, lo:lo + 4] = torch.randn(n, 4, generator=g)
        y = c0 + (x[:, lo:lo + 4].sum(1) > 0).long()
        out[t] = [(x[i:i + 128], y[i:i + 128]) for i in range(0, n, 128)]
    return out


@lru_cache(maxsize=1)
def _planted() -> tuple[nn.Module, dict, dict]:
    """8 -> 2H -> 2H -> 4 MLP, block diagonal: module 0 reads inputs 0-3 and writes outputs
    0-1, module 1 reads inputs 4-7 and writes outputs 2-3."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 2 * H, bias=False), nn.ReLU(), nn.Linear(2 * H, 2 * H, bias=False), nn.ReLU(),
                          nn.Linear(2 * H, 4, bias=False))
    blocks = []
    for lin in (model[0], model[2], model[4]):
        out_f, in_f = lin.weight.shape
        m = torch.zeros(out_f, in_f)
        m[: out_f // 2, : in_f // 2] = 1
        m[out_f // 2:, in_f // 2:] = 1
        blocks.append(m)
    train = _data(1024, 1)
    xs = torch.cat([x for t in train for x, _ in train[t]])
    ys = torch.cat([y for t in train for _, y in train[t]])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(300):
        with torch.no_grad():
            for lin, m in zip((model[0], model[2], model[4]), blocks, strict=True):
                lin.weight.mul_(m)
        opt.zero_grad()
        nn.functional.cross_entropy(model(xs), ys).backward()
        opt.step()
    with torch.no_grad():
        for lin, m in zip((model[0], model[2], model[4]), blocks, strict=True):
            lin.weight.mul_(m)
    return model.eval(), _data(512, 2), _data(512, 3)


def _ctx(**kw) -> EvalContext:
    model, fit, test = _planted()
    return EvalContext(model=model, fit_loaders=fit, test_loaders=test, layers=["0", "2", "4"], **kw)


def _planted_units() -> Grouping:
    lab = torch.cat([torch.zeros(H), torch.ones(H)]).long()
    return Grouping("planted", unit_labels={"0": lab, "2": lab.clone()})


def _planted_weights() -> Grouping:
    model, _, _ = _planted()
    labels = {}
    for name in ("0", "2", "4"):
        w = dict(model.named_modules())[name].weight
        lab = torch.full(w.shape, -1, dtype=torch.long)
        o, i = w.shape
        lab[: o // 2, : i // 2] = 0
        lab[o // 2:, i // 2:] = 1
        labels[name] = lab
    return Grouping("planted_w", scope="model", weight_labels=labels)


def _random_units(seed: int) -> Grouping:
    g = torch.Generator().manual_seed(seed)
    return Grouping(f"random{seed}", unit_labels={k: torch.randperm(2 * H, generator=g) % 2 for k in ("0", "2")})


FAST = BatteryConfig(n_null_masks=3, n_null_lesion=5, n_shuffle=20, n_shuffle_costly=0, n_perm=50,
                     benchmark_modes=("retain", "zero_ablate"))


def test_planted_model_solves_both_labels():
    ctx = _ctx()
    st = ctx.stats()
    assert min(st.base_test.values()) > 0.9


def test_planted_units_beat_random_masks():
    res = eval_masks(_planted_units(), _ctx(), FAST)
    fine = res["fine"]
    assert fine["summary"]["lepori_single"] > 0.3
    ns = fine["null"]["lepori_single"]
    assert ns["value"] > ns["null_mean"]
    assert ns["p"] == pytest.approx(1 / (FAST.n_null_masks + 1))
    for t in ("a", "b"):
        assert res["block"]["labels"][t]["reached"]
        assert set(fine["labels"][t]) >= {"lepori_single", "lepori_split", "weights_removed", "units_removed_per_layer"}


def test_planted_lesions_are_selective():
    les = eval_lesions(_planted_units(), _ctx(), FAST)
    g0 = les["groups"]["0:0"]
    assert g0["own"] == ["a"]
    assert g0["sel"] > 0.3
    assert g0["null"]["p"] == pytest.approx(1 / (FAST.n_null_lesion + 1))
    assert les["summary"]["sel_gain"] > 0.3


def test_planted_structure_beats_shuffles_random_does_not():
    ctx = _ctx()
    st = eval_structure(_planted_units(), ctx, FAST)
    for k in ("coact_contrast", "flow_conc", "usage_ami"):
        assert st[k]["p"] == pytest.approx(1 / (FAST.n_shuffle + 1)), k
    small = 0
    for s in range(10):
        small += eval_structure(_random_units(s), ctx, FAST)["coact_contrast"]["p"] < 0.05
    assert small <= 2


def test_shuffle_null_separates_planted_from_random():
    """Costly tier: the planted grouping beats every shuffle on the mask and lesion headlines; a
    random grouping does not. (Against the random-set lesion null a random grouping still gains a
    little: its own label is chosen by lift, so its own units lean to that label by chance.)"""
    ctx = _ctx()
    cfg = BatteryConfig(n_shuffle=5, n_shuffle_costly=5, benchmark_modes=("retain", "zero_ablate"))
    planted = eval_structure(_planted_units(), ctx, cfg)["costly"]
    for k in ("lepori_single_fine", "lepori_single_block", "sel_mean"):
        assert planted[k]["p"] == pytest.approx(1 / 6), k
    minimal = 0
    for s in range(4):
        costly = eval_structure(_random_units(s), ctx, cfg)["costly"]
        minimal += sum(costly[k]["p"] <= 1 / 6 for k in ("lepori_single_fine", "lepori_single_block", "sel_mean"))
    assert minimal <= 2
    gain = eval_lesions(_random_units(0), ctx, FAST)["summary"]["sel_gain"]
    assert gain < 0.1 < eval_lesions(_planted_units(), ctx, FAST)["summary"]["sel_gain"]


def test_weight_grouping_model_scope():
    ctx = _ctx()
    gw = _planted_weights()
    assert [g for g in gw.groups()] == [(None, 0), (None, 1)]
    les = eval_lesions(gw, ctx, FAST)
    assert les["groups"]["g0"]["own"] == ["a"] and les["groups"]["g0"]["sel"] > 0.3
    agr = eval_agreement(gw, _planted_units(), n_perm=50)
    assert agr["layers"]["0"]["ami"] == pytest.approx(1.0)
    assert agr["layers"]["0"]["null"]["p"] == pytest.approx(1 / 51)


def test_noise_excluded_and_reported():
    lab = torch.cat([torch.zeros(H), torch.ones(H)]).long()
    lab[:3] = -1
    g = Grouping("noisy", unit_labels={"0": lab, "2": lab.clone()})
    assert g.groups() == [("0", 0), ("0", 1), ("2", 0), ("2", 1)]
    assert g.noise()["0"] == {"count": 3, "share": pytest.approx(3 / (2 * H))}
    sh = shuffle_grouping(g, torch.Generator().manual_seed(0))
    assert torch.equal(sh.labels["0"] < 0, lab < 0)
    agr = eval_agreement(g, _planted_units(), n_perm=10)
    assert agr["layers"]["0"]["coverage"] == pytest.approx(1 - 3 / (2 * H))
    from positronixlab.tasks.grouping_eval import _unit_pool

    pool = _unit_pool(g, _ctx().stats())
    assert not bool(pool["0"][:3].any())


def test_shuffle_keeps_sizes_and_output_layer():
    g = _planted_weights()
    sh = shuffle_grouping(g, torch.Generator().manual_seed(1), fixed_layers=("4",))
    assert torch.equal(sh.labels["4"], g.labels["4"])
    assert not torch.equal(sh.labels["0"], g.labels["0"])
    for k in ("0", "2"):
        assert torch.equal(torch.bincount(sh.labels[k].reshape(-1) + 1), torch.bincount(g.labels[k].reshape(-1) + 1))
    a = shuffle_grouping(g, torch.Generator().manual_seed(5), fixed_layers=("4",))
    b = shuffle_grouping(g, torch.Generator().manual_seed(5), fixed_layers=("4",))
    assert all(torch.equal(a.labels[k], b.labels[k]) for k in a.labels)


def test_random_controls_exclude_own_and_dead():
    own = {"l": torch.tensor([1, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool)}
    alive = {"l": torch.tensor([1, 1, 1, 1, 1, 0, 0, 1], dtype=torch.bool)}
    for s in range(20):
        r, short = random_like(own, alive, torch.Generator().manual_seed(s))
        assert int(r["l"].sum()) == 2 and short == 0
        assert not bool((r["l"] & own["l"]).any()) and not bool((r["l"] & ~alive["l"]).any())
    r, short = random_like({"l": torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool)}, alive, torch.Generator())
    assert int(r["l"].sum()) == 2 and short == 2  # only units 4 and 7 are eligible


def test_dead_units_never_drawn():
    model, _, _ = _planted()
    assert bool(_ctx().stats().alive_units["0"].all())
    with torch.no_grad():
        w = model[0].weight.clone()
        model[0].weight[0].zero_()
    try:
        from positronixlab.tasks.grouping_eval import _unit_pool

        st = _ctx().stats()
        assert not bool(st.alive_units["0"][0])
        assert not bool(_unit_pool(_planted_units(), st)["0"][0])
    finally:
        with torch.no_grad():
            model[0].weight.copy_(w)


def test_null_stat_formula():
    ns = null_stat(5.0, [1.0, 2.0, 6.0, 7.0])
    assert ns.p == pytest.approx(3 / 5) and ns.n_null == 4 and ns.null_mean == pytest.approx(4.0)
    assert null_stat(5.0, [1.0, 2.0, 6.0, 7.0], higher_is_better=False).p == pytest.approx(3 / 5)
    assert null_stat(9.0, [1.0, 2.0]).p == pytest.approx(1 / 3)
    assert null_stat(1.0, [1.0, 1.0]).z is None
    assert null_stat(None, [1.0]).p is None


def test_redundancy_merges_transitively():
    groups = {"0": torch.arange(4)}
    use = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]] * 25, dtype=torch.float)
    g = Grouping("r", unit_labels=groups, sample_usage=use, sample_labels=["a", "b"] * 50)
    ctx = EvalContext(model=nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 2)),
                      fit_loaders={"a": [(torch.randn(8, 2), torch.zeros(8).long())],
                                   "b": [(torch.randn(8, 2), torch.ones(8).long())]},
                      test_loaders={"a": [(torch.randn(8, 2), torch.zeros(8).long())],
                                    "b": [(torch.randn(8, 2), torch.ones(8).long())]})
    red = eval_redundancy(g, ctx)
    assert red["unused"] == ["0:3"]
    assert red["merged"] == [["0:0", "0:1", "0:2"]]
    assert red["pairs"]["0:0|0:1"]["jaccard"] == pytest.approx(1.0)


def test_stability_identical_seeds():
    g = _planted_units()
    st = eval_stability([g, g, g])
    assert st["ami_mean"] == pytest.approx(1.0)
    assert abs(st["layers"]["0"]["ami_shuffled_mean"]) < 0.5


def test_run_battery_json_schema():
    cfg = BatteryConfig(n_null_masks=1, n_null_lesion=2, n_shuffle=3, n_shuffle_costly=1, n_perm=5,
                        benchmark_modes=("retain", "zero_ablate"))
    g = _planted_units()
    res = run_battery(g, _ctx(), cfg, references={"self": g}, seeds=[_random_units(0)])
    json.dumps(res)
    assert set(res) == {"grouping", "config", "noise", "masks", "lesions", "structure", "agreement", "stability",
                        "location", "redundancy"}
    assert set(res["masks"]["fine"]["null"]) == {"lepori_single", "lepori_split"}
    assert set(res["masks"]["fine"]["null"]["lepori_single"]) == {"value", "null_mean", "null_sd", "z", "p", "n_null", "null"}
    assert "lepori_single_fine" in res["structure"]["costly"]
    assert res["config"]["output_layer"] == "4"
    sub = run_battery(g, _ctx(), cfg, tests=("location",))
    assert set(sub) == {"grouping", "config", "noise", "location"}


def test_from_atlas_map_keeps_noise_and_layers(tmp_path):
    from positronixlab.modularspace.atlas_map import AtlasMap, LayerMap
    from positronixlab.tasks import Grouping as G

    lab0 = torch.tensor([0, 0, 1, -1, 1])
    lab1 = torch.tensor([2, -1, 2, 0])
    amap = AtlasMap(layers={"0": LayerMap(positions=torch.zeros(5, 2), labels=lab0, metric="cosine"),
                            "2": LayerMap(positions=torch.zeros(4, 2), labels=lab1, metric="cosine")})
    path = amap.save(tmp_path / "atlas_map.pt")
    for src in (path, str(path), amap, torch.load(path, weights_only=True), {"0": {"labels": lab0}, "2": {"labels": lab1}}):
        g = G.from_atlas_map(src)
        assert list(g.labels) == ["0", "2"]
        assert torch.equal(g.labels["0"], lab0) and torch.equal(g.labels["2"], lab1)
        assert g.groups() == [("0", 0), ("0", 1), ("2", 0), ("2", 2)]
    only = G.from_atlas_map(path, layers=["2"], name="hidden")
    assert list(only.labels) == ["2"] and only.name == "hidden" and only.noise()["2"]["count"] == 1
    with pytest.raises(KeyError):
        G.from_atlas_map(path, layers=["4"])


def test_from_partition():
    from positronixlab.tasks import Grouping as G

    g = G.from_partition([torch.tensor([0, 1, 1]), torch.tensor([1, 0])], ["a", "b"], name="p", scope="model")
    assert g.scope == "model" and g.granularity == "unit" and g.groups() == [(None, 0), (None, 1)]
    w = G.from_partition([torch.zeros(2, 3, dtype=torch.long)], ["a"], name="w", weights=True)
    assert w.granularity == "weight"
    with pytest.raises(ValueError):
        G.from_partition([torch.zeros(2)], ["a", "b"], name="bad")


def test_shuffle_null_on_a_study_metric():
    from positronixlab.tasks import shuffle_null
    from positronixlab.tasks.grouping_eval import structure_metrics

    ctx = _ctx()

    def metric(g: Grouping) -> dict[str, float | None]:
        s = structure_metrics(g, ctx)
        return {"coact": s["coact_contrast"], "const": 1.0, "neg": None if s["coact_contrast"] is None else -s["coact_contrast"]}

    res = shuffle_null(_planted_units(), metric, n=10, seed=3, higher_is_better={"neg": False})
    assert res["coact"]["p"] == pytest.approx(1 / 11) and res["coact"]["n_null"] == 10
    assert res["neg"]["p"] == pytest.approx(1 / 11)  # lower is better: planted is the most negative
    assert res["const"]["p"] == pytest.approx(1.0) and res["const"]["z"] is None
    again = shuffle_null(_planted_units(), metric, n=10, seed=3, higher_is_better={"neg": False})
    assert again["coact"]["null_mean"] == pytest.approx(res["coact"]["null_mean"])
    obs = shuffle_null(_planted_units(), metric, n=2, observed={"coact": 0.0})
    assert set(obs) == {"coact"} and obs["coact"]["value"] == 0.0


def test_cached_loaders_keep_subtask():
    """``make_accuracy_fn`` reads ``loader.subtask`` (tuple tasks): the cached batches keep it."""
    model, fit, test = _planted()

    class Loader(list):
        subtask: str | None = None

    def wrap(d: dict, tag: str) -> dict:
        out = {}
        for t, batches in d.items():
            ld = Loader(batches)
            ld.subtask = f"{tag}_{t}"
            out[t] = ld
        return out

    seen: list[str | None] = []

    def eval_fn(m: nn.Module, loader) -> float:
        seen.append(getattr(loader, "subtask", None))
        return 1.0

    ctx = EvalContext(model=model, fit_loaders=wrap(fit, "fit"), test_loaders=wrap(test, "test"),
                      layers=["0", "2", "4"], eval_fn=eval_fn)
    st = ctx.stats()
    assert st.fit["a"].subtask == "fit_a" and st.test["b"].subtask == "test_b"
    assert set(seen) == {"fit_a", "fit_b", "test_a", "test_b"}
    plain = _ctx().stats()
    assert getattr(plain.fit["a"], "subtask", "missing") is None


def test_whole_grouping():
    from positronixlab.tasks import Grouping as G

    model, _, _ = _planted()
    g = G.whole(model, ["0", "2"])
    assert g.groups() == [("0", 0), ("2", 0)] and g.labels["0"].numel() == 2 * H and g.name == "whole"


def test_noise_keep_mask_variant():
    """Noise dropped stays the headline; ``noise_keep`` keeps every noise unit in the block masks."""
    from positronixlab.tasks import label_masks

    lab = torch.cat([torch.zeros(H), torch.ones(H)]).long()
    lab[: H // 2] = -1
    lab[H: H + H // 2] = -1
    g = Grouping("half_noise", unit_labels={"0": lab, "2": lab.clone()})
    ctx = _ctx()
    keep = label_masks(g, ctx, FAST, noise="keep")
    drop = label_masks(g, ctx, FAST)
    for t in ("a", "b"):
        assert bool(keep["block"][t].masks["0"][lab < 0].all())
        assert not bool(drop["block"][t].masks["0"][lab < 0].any()) or not drop["block"][t].metadata["reached"]
    res = eval_masks(g, ctx, FAST)
    assert set(res["block"]["noise_keep"]) == {"labels", "summary"}
    assert "null" in res["fine"] and "null" not in res["fine"]["noise_keep"]
    assert res["block"]["noise_keep"]["summary"]["reached_frac"] == pytest.approx(1.0)
    assert "noise_keep" not in eval_masks(_planted_units(), ctx, FAST)["block"]  # no noise: no variant
    with pytest.raises(ValueError):
        label_masks(g, ctx, FAST, noise="singleton")  # type: ignore[arg-type]


def test_output_layer_own_labels_from_task():
    """A group of output units serves the labels its units belong to (task mapping), not the
    labels its activity lift points to."""
    from positronixlab.tasks import task_output_units, usage_lift

    g = Grouping("out", unit_labels={"4": torch.tensor([1, 1, 0, 0])})  # group 0 = b's logits, 1 = a's
    ctx = _ctx(output_units={"a": [0, 1], "b": [2, 3]})
    lift = usage_lift(g, ctx)
    assert lift[:, 0].tolist() == [0.0, 2.0] and lift[:, 1].tolist() == [2.0, 0.0]
    les = eval_lesions(g, ctx, FAST)
    assert les["groups"]["4:0"]["own"] == ["b"] and les["groups"]["4:1"]["own"] == ["a"]
    assert les["groups"]["4:0"]["sel"] > 0.3 and les["groups"]["4:1"]["sel"] > 0.3
    mixed = Grouping("mixed", unit_labels={"4": torch.tensor([0, 1, 1, 0])})  # each group touches both labels
    assert eval_lesions(mixed, ctx, FAST)["groups"]["4:0"]["sel"] is None
    hidden = usage_lift(_planted_units(), ctx)  # hidden groups keep their activity lift
    assert torch.allclose(hidden, usage_lift(_planted_units(), _ctx()))

    Tuple = type("TupleArithmeticDataProvider", (), {"n_digits": 2, "n_tuples": 2, "target_mode": "digits"})
    assert task_output_units(Tuple()) == {"tuple_0": list(range(20)), "tuple_1": list(range(20, 40))}
    Cls = type("ClassRemovalDataProvider", (), {"num_classes": 3})
    assert task_output_units(Cls(), labels=["class_0", "class_2"]) == {"class_0": [0], "class_2": [2]}
    assert task_output_units(type("AddMulDataProvider", (), {})()) is None
