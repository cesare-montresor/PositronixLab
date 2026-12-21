"""Unit tests for FastTensorLoader and vectorized dataset materialization."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from positronixlab.dataprovider import (
    AddMulDataProvider,
    FastTensorLoader,
    TupleArithmeticDataProvider,
    make_fast_loader,
    materialize_dataset_tensors,
)


class _ScalarLabelDataset(Dataset):
    """Mimics standard torchvision datasets returning (Tensor, int)."""

    def __init__(self, n: int = 16) -> None:
        self._x = torch.randn(n, 4)
        self._y = [i % 3 for i in range(n)]

    def __len__(self) -> int:
        return len(self._y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self._x[idx], self._y[idx]


def test_fast_tensor_loader_and_vectorized_materialization() -> None:
    dp_addmul = AddMulDataProvider(
        n_digits=1, target_mode="digits", n_train=64, n_val=16, n_test=16, batch_size=16, seed=0
    )
    xy = materialize_dataset_tensors(dp_addmul.train_loader().dataset)
    assert xy is not None
    x, y = xy
    assert x.shape == (64, dp_addmul.num_features)
    assert y.shape == (64, 1)

    loader = make_fast_loader(
        dp_addmul.train_loader(),
        device="cpu",
        batch_size=16,
        shuffle=True,
        max_steps=2,
        subtask="add",
    )
    assert isinstance(loader, FastTensorLoader)
    assert len(loader) == 2
    assert loader.subtask == "add"
    batches = list(loader)
    assert len(batches) == 2
    assert batches[0][0].shape == (16, dp_addmul.num_features)


def test_materialize_respects_transforms_on_arithmetic_datasets() -> None:
    dp_addmul = AddMulDataProvider(
        n_digits=1,
        target_mode="digits",
        n_train=16,
        n_val=8,
        n_test=8,
        batch_size=8,
        seed=0,
        transforms=lambda t: t * 2.0,
    )
    assert materialize_dataset_tensors(dp_addmul.train_loader().dataset) is None

    dp_tuple = TupleArithmeticDataProvider(
        n_digits=1,
        n_tuples=2,
        target_mode="digits",
        n_train=16,
        n_val=8,
        n_test=8,
        batch_size=8,
        seed=0,
        transforms=lambda t: t * 2.0,
    )
    assert materialize_dataset_tensors(dp_tuple.train_loader().dataset) is None


def test_make_fast_loader_handles_scalar_int_labels() -> None:
    ds = _ScalarLabelDataset(n=20)
    dl = DataLoader(ds, batch_size=8, shuffle=False)
    fast = make_fast_loader(dl, device="cpu", batch_size=8, shuffle=False)
    assert isinstance(fast, FastTensorLoader)
    assert len(fast) == 3
    bx, by = next(iter(fast))
    assert bx.shape == (8, 4)
    assert by.shape == (8,)


def test_materialize_applies_lazy_normalization() -> None:
    from torch.utils.data import Subset

    from positronixlab.dataprovider.dataprovider import BaseTensorDataset

    x = torch.arange(24, dtype=torch.float32).reshape(8, 3) * 3.0 + 5.0
    y = torch.arange(8)
    ds = BaseTensorDataset(x, y, normalize=True)
    mean, std = ds.compute_normalization()
    expected = torch.stack([ds[i][0] for i in range(len(ds))])

    xy = materialize_dataset_tensors(ds)
    assert xy is not None
    assert torch.allclose(xy[0], expected)
    assert torch.equal(xy[1], y)

    sub = Subset(ds, [1, 4, 6])
    xy_sub = materialize_dataset_tensors(sub)
    assert xy_sub is not None
    assert torch.allclose(xy_sub[0], expected[[1, 4, 6]])

    cols_ds = BaseTensorDataset(x, y, normalize=True, norm_cols=slice(0, 2))
    cols_ds.compute_normalization()
    xy_cols = materialize_dataset_tensors(cols_ds)
    assert xy_cols is not None
    assert torch.allclose(xy_cols[0], torch.stack([cols_ds[i][0] for i in range(8)]))
    assert torch.equal(xy_cols[0][:, 2], x[:, 2])


def test_make_fast_loader_keeps_every_sample_of_a_drop_last_reader() -> None:
    """Evaluation must see the final partial batch, preloaded or not (generic datasets)."""
    reader = DataLoader(_ScalarLabelDataset(n=21), batch_size=8, shuffle=False, drop_last=True)
    assert sum(int(x.shape[0]) for x, _ in reader) == 16  # the trap: 5 samples dropped

    def n_seen(**kwargs) -> int:
        loader = make_fast_loader(reader, device="cpu", batch_size=8, **kwargs)
        return sum(int(x.shape[0]) for x, _ in loader)

    assert n_seen(shuffle=False, preload_to_device=True) == 21
    assert n_seen(shuffle=False, preload_to_device=False) == 21
    assert n_seen(shuffle=False, preload_to_device=True, max_preload_mb=0.0) == 21
    # Training readers that are not preloaded keep their own drop_last.
    assert make_fast_loader(reader, device="cpu", batch_size=8, shuffle=True, preload_to_device=False) is reader


def test_subtask_tag_kept_when_not_preloaded() -> None:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from positronixlab.dataprovider.fast_loader import make_fast_loader

    ds = TensorDataset(torch.arange(10.0).unsqueeze(1), torch.arange(10))
    for preload in (True, False):
        ld = make_fast_loader(DataLoader(ds, batch_size=4), device="cpu", batch_size=4, shuffle=False,
                              preload_to_device=preload, subtask="tuple_0")
        assert ld.subtask == "tuple_0"
        assert sum(int(b[0].shape[0]) for b in ld) == 10
