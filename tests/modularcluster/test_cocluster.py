import torch

from positronixlab.modularcluster import CoClusterer


def _planted(n_per=200, units=12, groups=3, layers=2, seed=0):
    """Samples of group g drive units [g*units/groups, (g+1)*units/groups) in every layer."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(groups).repeat_interleave(n_per)
    out = {}
    for li in range(layers):
        A = 0.1 * torch.rand(len(y), units, generator=g)
        size = units // groups
        perm = torch.randperm(units, generator=g)  # each layer's units in another order
        for gr in range(groups):
            cols = perm[gr * size:(gr + 1) * size]
            A[(y == gr).nonzero().flatten()[:, None], cols[None, :]] += 1.0 + 0.2 * torch.rand(n_per, size, generator=g)
        out[f"l{li}"] = (A, perm)
    return y, out


def test_recovers_planted_sample_and_unit_groups():
    y, layers = _planted()
    res = CoClusterer(k=3, seed=0).fit({n: a for n, (a, _p) in layers.items()})
    s = res.sample_groups
    # sample groups match the planted ones up to a relabelling
    for gr in range(3):
        assert len(set(s[y == gr].tolist())) == 1
    assert len(set(s.tolist())) == 3
    for name, (_a, perm) in layers.items():
        lab = res.labels[name]
        for gr in range(3):
            cols = perm[gr * 4:(gr + 1) * 4]
            # a group's units in this layer follow its samples
            assert set(lab[cols].tolist()) == {int(s[y == gr][0])}
        assert res.positions[name].shape == (12, 3)
    assert bool((res.group_lift > 3).all())


def test_flat_units_are_noise():
    y, layers = _planted()
    A = layers["l0"][0].clone()
    A[:, 0] = 0.5  # never varies
    res = CoClusterer(k=3, seed=0).fit({"l0": A, "l1": layers["l1"][0]})
    assert int(res.labels["l0"][0]) == -1


def test_no_floor_layer_keeps_every_live_unit():
    y, layers = _planted()
    A = {n: a for n, (a, _p) in layers.items()}
    res = CoClusterer(k=3, min_lift=50.0, seed=0).fit(A, no_floor=("l1",))
    assert bool((res.labels["l0"] == -1).all())   # floor far above any lift
    assert bool((res.labels["l1"] >= 0).all())
