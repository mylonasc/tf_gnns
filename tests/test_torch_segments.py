"""Edge cases for concrete Torch graph operations."""

import keras
import pytest

from tf_gnns import backend_ops as ops

pytestmark = pytest.mark.skipif(keras.backend.backend() != "torch", reason="Torch only")


@pytest.mark.parametrize("parts", [2, 3, 4])
def test_composite_empty_segments_ties_and_gradients(parts):
    import torch

    from tf_gnns.graphnet_utils import _aggregation_function_factory

    ids = torch.tensor([1, 1, 2, -1, 4], dtype=torch.int32)
    x = torch.tensor(
        [[0.0, 2.0], [0.0, -2.0], [-4.0, 0.0], [7.0, 7.0], [9.0, 9.0]],
        requires_grad=True,
    )
    mode = "_".join(["mean", "max", "min", "sum"][:parts])
    reduce = _aggregation_function_factory((None, 2), mode)[1]
    actual = reduce(x, ids, 4)
    rows = []
    for group in range(4):
        v = x[ids == group]
        if len(v):
            rows.append(torch.cat([v.mean(0), v.amax(0), v.amin(0), v.sum(0)][:parts]))
        else:
            rows.append(x.new_zeros(2 * parts))
    expected = torch.stack(rows)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, grad), torch.autograd.grad(expected, x, grad)
    )
    torch.testing.assert_close(reduce(x[:0], ids[:0], 4), torch.zeros_like(expected))


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("name", ["sum", "mean", "max_or_zero", "min_or_zero"])
def test_segments_ignore_invalid_ids_and_preserve_gradients(dtype, name):
    import torch

    ids = torch.tensor([2, -1, 0, 2, 4, 7], dtype=getattr(torch, dtype))
    x = torch.tensor(
        [[0.0, -5.0], [1.0, 1.0], [0.0, 0.0], [0.0, -4.0], [8.0, 8.0], [9.0, 9.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    reduce = getattr(ops, "segment_" + name)
    actual = reduce(x, ids, 4)
    expected = torch.stack(
        [
            x[2],
            x.new_zeros(2),
            getattr(
                x[[0, 3]],
                {"max_or_zero": "amax", "min_or_zero": "amin"}.get(name, name),
            )(0),
            x.new_zeros(2),
        ]
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0],
        torch.autograd.grad(expected.sum(), x)[0],
    )
    torch.testing.assert_close(reduce(x[:0], ids[:0], 4), x.new_zeros((4, 2)))


def test_gather_negative_repeated_indices_and_noncontiguous_features():
    import torch

    x = torch.randn(4, 8, requires_grad=True).T
    actual = ops.gather(x, torch.tensor([-1, 0, -1]))
    torch.testing.assert_close(actual, x.index_select(0, torch.tensor([7, 0, 7])))
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0].sum(1),
        x.new_tensor([4, 0, 0, 0, 0, 0, 0, 8]),
    )


@pytest.mark.parametrize("parts", [2, 3, 4])
def test_segment_composite_1d_values(parts):
    import torch

    ids = torch.tensor([0, 0, 2, 2, -1, 5], dtype=torch.int32)
    x = torch.tensor([1.0, 3.0, -2.0, 4.0, 9.0, 10.0], requires_grad=True)
    actual = ops.segment_composite(x, ids, 4, parts)
    reducers = (
        ops.segment_mean,
        ops.segment_max_or_zero,
        ops.segment_min_or_zero,
        ops.segment_sum,
    )
    expected = torch.cat([fn(x, ids, 4) for fn in reducers[:parts]], dim=-1)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, grad)[0],
        torch.autograd.grad(expected, x, grad)[0],
    )
