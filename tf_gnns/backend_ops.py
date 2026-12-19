"""Thin backend-ops facade over Keras 3 ops.

Most functions are direct wrappers around ``keras.ops`` so core library code can
avoid binding directly to TensorFlow symbols.

Concrete Torch tensors can use native indexed operations without materializing
an index per feature. Symbolic inputs and other backends use Keras operations.
"""

import keras
import warnings

if keras.backend.backend() == "torch":
    import torch
else:
    torch = None


def model_device(weights):
    return weights[0].value.device if torch is not None and weights else None


def on_model_device(value, device):
    """Whether a graph field already resides on the model's Torch device."""
    return (
        device is not None
        and isinstance(value, torch.Tensor)
        and value.device == device
    )


def to_model_device(value, device):
    """Convert a graph field to a backend tensor on the model's Torch device."""
    if value is None or on_model_device(value, device):
        return value
    if device is not None and isinstance(value, torch.Tensor):
        return value if value.is_meta else value.to(device)
    tensor = convert_to_tensor(value)
    if (
        device is not None
        and isinstance(tensor, torch.Tensor)
        and not tensor.is_meta
        and tensor.device != device
    ):
        return tensor.to(device)
    return tensor


def _torch_rows(values, indices):
    return (
        torch is not None
        and isinstance(values, torch.Tensor)
        and isinstance(indices, torch.Tensor)
        and indices.ndim == 1
        and indices.dtype in (torch.int32, torch.int64)
        and values.device == indices.device
    )


def _torch_segment(values, indices, num_groups, reduction, zero_empty=False, parts=1):
    if not (
        _torch_rows(values, indices)
        and isinstance(num_groups, int)
        and num_groups >= 0
        and values.ndim >= 1
        and values.shape[0] == indices.shape[0]
        and values.is_floating_point()
    ):
        return None

    # Keras drops out-of-range IDs. Use a padding row on either side, avoiding
    # both data-dependent shapes and a host synchronization to check bounds.
    ids = indices.long().clamp(-1, num_groups).add_(1)
    size = num_groups + 2
    shape = (size, *values.shape[1:])
    broadcast = (size,) + (1,) * (values.ndim - 1)
    if reduction in ("sum", "mean"):
        source = (
            values.float()
            if values.dtype in (torch.float16, torch.bfloat16)
            else values
        )
        result = source.new_zeros(shape)
        if source.is_cuda:
            rows = ids.view((-1,) + (1,) * (source.ndim - 1))
            result.scatter_add_(0, rows.expand_as(source), source)
        else:
            result.index_add_(0, ids, source)
        if reduction == "mean":
            counts = source.new_zeros(size).index_add_(
                0, ids, source.new_ones(ids.shape)
            )
            counts = counts.view(broadcast)
            if parts > 1:
                # Composite reducers share the index, the sum used for mean,
                # and the empty-group mask. Preserve zero-extremum gradients.
                missing = counts == 0
                mean = result / counts.clamp_min_(1)
                columns = [mean.to(values.dtype)]
                rows = ids.view((-1,) + (1,) * (values.ndim - 1)).expand_as(values)
                for op, fill in (("amax", -float("inf")), ("amin", float("inf")))[
                    : parts - 1
                ]:
                    extreme = values.new_full(shape, fill)
                    extreme.scatter_reduce_(0, rows, values, op, include_self=False)
                    columns.append(extreme.masked_fill(missing, 0))
                if parts == 4:
                    columns.append(result.to(values.dtype))
                if values.ndim == 1:
                    return torch.cat([c[1:-1] for c in columns], dim=-1)
                return torch.cat(columns, dim=-1)[1:-1]
            result = result / counts.clamp_min_(1)
        result = result.to(values.dtype)
    else:
        fill = -float("inf") if reduction == "amax" else float("inf")
        result = values.new_full(shape, fill)
        expanded = ids.view((-1,) + (1,) * (values.ndim - 1)).expand_as(values)
        result.scatter_reduce_(0, expanded, values, reduction, include_self=False)
        if zero_empty:
            # Initializing with zero instead would split gradients with the
            # accumulator for real zero extrema in scatter_reduce backward.
            missing = values.new_ones(size, dtype=torch.bool).index_fill_(0, ids, False)
            result = result.masked_fill(missing.view(broadcast), 0)
    return result[1:-1]


def segment_composite(values, indices, num_groups, parts):
    """Concatenate mean, max, optionally min and sum; empty groups are zero."""
    result = _torch_segment(values, indices, num_groups, "mean", parts=parts)
    if result is not None:
        return result
    reducers = (segment_mean, segment_max_or_zero, segment_min_or_zero, segment_sum)
    return concat([fn(values, indices, num_groups) for fn in reducers[:parts]])


def active_backend():
    """Return the active Keras backend name."""
    return keras.backend.backend()


def has_native_segment_min():
    """Return whether the current Keras backend exposes ``segment_min``."""
    return hasattr(keras.ops, "segment_min")


_SEGMENT_MIN_EMULATION_WARNED = False


def _warn_segment_min_emulation():
    global _SEGMENT_MIN_EMULATION_WARNED
    if not _SEGMENT_MIN_EMULATION_WARNED:
        warnings.warn(
            "Using emulated segment_min via -segment_max(-x). "
            "This may be slower or numerically different than a native backend op.",
            RuntimeWarning,
            stacklevel=2,
        )
        _SEGMENT_MIN_EMULATION_WARNED = True


def _as_int_tensor(x):
    return keras.ops.cast(keras.ops.convert_to_tensor(x), "int32")


def gather(params, indices, axis=0):
    if axis == 0 and _torch_rows(params, indices):
        # Keep take's negative-index behavior; index_select avoids the much
        # slower advanced-indexing kernel for wide CPU feature rows.
        if params.is_cuda:
            return params[indices]
        rows = torch.where(indices < 0, indices + params.shape[0], indices)
        return params.index_select(0, rows)
    return keras.ops.take(params, _as_int_tensor(indices), axis=axis)


def concat(xs, axis=-1):
    if (
        torch is not None
        and isinstance(xs, (list, tuple))
        and xs
        and all(isinstance(x, torch.Tensor) and x.dtype == xs[0].dtype for x in xs)
    ):
        return torch.cat(xs, dim=axis)
    return keras.ops.concatenate(xs, axis=axis)


def first_dim(x):
    if torch is not None and isinstance(x, torch.Tensor):
        return x.shape[0]
    return keras.ops.shape(x)[0]


def zeros_like(x):
    return keras.ops.zeros_like(x)


def zeros(shape, dtype="float32"):
    return keras.ops.zeros(shape, dtype=dtype)


def stack(xs, axis=0):
    return keras.ops.stack(xs, axis=axis)


def squeeze(x, axis=None):
    return keras.ops.squeeze(x, axis=axis)


def expand_dims(x, axis=0):
    return keras.ops.expand_dims(x, axis=axis)


def convert_to_tensor(x, dtype=None):
    return keras.ops.convert_to_tensor(x, dtype=dtype)


def identity(x):
    return x + 0


def shape(x):
    return keras.ops.shape(x)


def is_tensor(x):
    return keras.ops.is_tensor(x)


def reduce_all(x, axis=None):
    return keras.ops.all(x, axis=axis)


def reduce_mean(x, axis=0):
    return keras.ops.mean(x, axis=axis)


def reduce_sum(x, axis=0):
    return keras.ops.sum(x, axis=axis)


def reduce_max(x, axis=0):
    return keras.ops.max(x, axis=axis)


def reduce_min(x, axis=0):
    return keras.ops.min(x, axis=axis)


def segment_sum(values, indices, num_groups):
    result = _torch_segment(values, indices, num_groups, "sum")
    if result is not None:
        return result
    return keras.ops.segment_sum(convert_to_tensor(values), _as_int_tensor(indices), num_groups)


def segment_max(values, indices, num_groups):
    result = _torch_segment(values, indices, num_groups, "amax")
    if result is not None:
        return result
    return keras.ops.segment_max(convert_to_tensor(values), _as_int_tensor(indices), num_groups)


def _present_segment_mask(indices, num_groups, dtype):
    indices = _as_int_tensor(indices)
    present = keras.ops.segment_max(keras.ops.ones_like(indices), indices, num_groups)
    present = keras.ops.clip(present, 0, 1)
    present = keras.ops.cast(present, dtype)
    return keras.ops.expand_dims(present, axis=-1)


def _zero_absent_segments(reduced, indices, num_groups):
    present = _present_segment_mask(indices, num_groups, reduced.dtype)
    zeros = keras.ops.zeros_like(reduced)
    return keras.ops.where(present > 0, reduced, zeros)


def segment_max_or_zero(values, indices, num_groups):
    result = _torch_segment(values, indices, num_groups, "amax", zero_empty=True)
    if result is not None:
        return result
    reduced = segment_max(values, indices, num_groups)
    return _zero_absent_segments(reduced, indices, num_groups)


def segment_mean(values, indices, num_groups):
    result = _torch_segment(values, indices, num_groups, "mean")
    if result is not None:
        return result
    indices = _as_int_tensor(indices)
    sums = segment_sum(values, indices, num_groups)
    one_col = keras.ops.ones((keras.ops.shape(indices)[0], 1), dtype=sums.dtype)
    counts = segment_sum(one_col, indices, num_groups)
    counts = keras.ops.maximum(counts, keras.ops.ones_like(counts))
    return sums / counts


def segment_min(values, indices, num_groups):
    result = _torch_segment(values, indices, num_groups, "amin")
    if result is not None:
        return result
    indices = _as_int_tensor(indices)
    if has_native_segment_min():
        return keras.ops.segment_min(values, indices, num_groups)
    if active_backend() == "tensorflow":
        import tensorflow as tf

        return tf.math.unsorted_segment_min(values, indices, num_groups)
    _warn_segment_min_emulation()
    return -segment_max(-values, indices, num_groups)


def segment_min_or_zero(values, indices, num_groups):
    result = _torch_segment(values, indices, num_groups, "amin", zero_empty=True)
    if result is not None:
        return result
    reduced = segment_min(values, indices, num_groups)
    return _zero_absent_segments(reduced, indices, num_groups)
