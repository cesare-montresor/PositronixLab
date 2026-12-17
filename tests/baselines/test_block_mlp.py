import copy

import torch

from positronixlab.baselines import ModelLoader
from positronixlab.baselines.csordas.models import (
    CsordasBlockFeedforwardModel,
    block_diagonal_mask,
)


def test_block_diagonal_mask_chunks():
    m = block_diagonal_mask(4, 6, 2)
    assert m.tolist() == [[1, 1, 1, 0, 0, 0]] * 2 + [[0, 0, 0, 1, 1, 1]] * 2


def test_blocks_stay_independent_through_training():
    torch.manual_seed(0)
    m = CsordasBlockFeedforwardModel(8, 4, [6, 6], n_blocks=2)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1)
    for _ in range(5):
        loss = m(torch.randn(16, 8)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    x = torch.randn(3, 8)
    y = x.clone()
    y[:, 4:] = torch.randn(3, 4)  # block 1's inputs only
    assert torch.equal(m(x)[:, :2], m(y)[:, :2])  # block 0's outputs do not move
    c = copy.deepcopy(m)
    assert torch.equal(c(x), m(x))
    assert m.block_of_units("layers.1").tolist() == [0, 0, 0, 1, 1, 1]
    assert set(m.state_dict()) == {f"layers.{i}.{p}" for i in range(3) for p in ("weight", "bias")}


def test_block_mlp_registered():
    assert "csordas:block_mlp" in ModelLoader.list_models()
    m = ModelLoader.create("csordas:block_mlp", n_inputs=8, n_outputs=4, layer_sizes=[6])
    assert isinstance(m, CsordasBlockFeedforwardModel)
