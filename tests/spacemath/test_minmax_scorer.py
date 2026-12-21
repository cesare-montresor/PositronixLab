"""minmax_top_k: units rescaled to their own range, then the per-sample top-k."""

import torch

from positronixlab.spacemath.scoring import get_scorer, score_minmax_top_k


def test_rare_strong_unit_wins_at_its_own_peak() -> None:
    # unit 0: large scale, unit 1: small scale; on sample 0 both sit at their own peaks
    x = torch.tensor([[10.0, 1.0, 0.2], [0.0, 0.0, 0.5], [5.0, 0.5, 0.4]])
    s = score_minmax_top_k(x, top_k_factor=0.0, top_k_min="one")  # k = 1
    assert s.shape == x.shape
    assert s.min() >= -1.0 and s.max() <= 1.0
    # sample 1: unit 2 is at its peak (0.5), the others at their minimum
    assert int(s[1].argmax()) == 2
    # without rescaling, unit 0 would always win where it fires
    assert int(get_scorer("top_k")(x, top_k_factor=0.0, top_k_min="one")[2].argmax()) == 0


def test_running_range_seeds_from_first_batch_and_is_registered() -> None:
    state: dict[str, torch.Tensor] = {}
    x = torch.rand(64, 8)
    score_minmax_top_k(x, state=state)
    assert torch.equal(state["lo"], x.amin(0)) and torch.equal(state["hi"], x.amax(0))
    score_minmax_top_k(x * 2, state=state)
    assert bool((state["hi"] > x.amax(0)).all())
    assert get_scorer("minmax_top_k") is score_minmax_top_k
