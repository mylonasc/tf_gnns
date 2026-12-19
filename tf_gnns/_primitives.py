"""Internal Keras primitives with stock Torch overrides for concrete tensors.

Index primitives here assume valid graph endpoints. General segment operations
in backend_ops retain their separate dropped/out-of-range ID semantics.
"""

import keras
from keras import ops

if keras.backend.backend() == "torch":
    import torch
else:
    torch = None


def native(x):
    return torch is not None and isinstance(x, torch.Tensor)


def index_dtype():
    return "int64" if torch is not None else "int32"


def can_inline(x, dtype):
    return (
        native(x)
        and dtype in ("float32", "float64", "float16", "bfloat16")
        and x.dtype == getattr(torch, dtype)
    )


def variable_device(var):
    if torch is None or var is None:
        return None
    value = var.value
    return value.device if isinstance(value, torch.Tensor) and not value.is_meta else None


def match_device(x, ref):
    if native(x) and native(ref) and not x.is_meta and not ref.is_meta and x.device != ref.device:
        return x.to(ref.device)
    return x


def vector(x, dtype, device=None):
    x = tensor(x, dtype, device=device)
    return x.reshape(-1) if native(x) else ops.reshape(x, (-1,))


def dense(layer, x):
    if (
        layer.built
        and not has_hooks(layer)
        and can_inline(x, layer.compute_dtype)
        and x.ndim == 2
        and getattr(x, "_keras_mask", None) is None
        and getattr(layer, "activity_regularizer", None) is None
        and not getattr(layer, "lora_enabled", False)
        and getattr(layer, "quantization_mode", None) is None
    ):
        weight = kernel_variable(layer).value
        bias = layer.bias
        if compatible(x, weight) and (bias is None or compatible(x, bias.value)):
            return activation(layer.activation, linear_values(x, weight, bias))
    return layer(x)


def tensor(x, dtype, device=None):
    if (
        native(x)
        and isinstance(dtype, str)
        and dtype in ("float32", "float64", "float16", "bfloat16", "int32", "int64")
    ):
        target = getattr(torch, dtype)
        if device is None or x.is_meta:
            return x if x.dtype == target else x.to(target)
        if x.dtype == target and x.device == device:
            return x
        return x.to(device=device, dtype=target)
    out = ops.convert_to_tensor(x, dtype=dtype)
    if device is not None and native(out) and not out.is_meta and out.device != device:
        return out.to(device=device)
    return out


def rows(x, ids):
    if native(x):
        return x.index_select(0, ids)
    return ops.take(x, ids, axis=0)


def sum_rows(values, ids, n):
    if native(values):
        out = values.new_zeros((n, *values.shape[1:]))
        if values.is_cuda:
            index = ids.long().view((-1,) + (1,) * (values.ndim - 1))
            return out.scatter_add_(0, index.expand_as(values), values)
        return out.index_add_(0, ids.long(), values)
    return ops.segment_sum(values, ids, n)


def accumulator_dtype(dtype):
    return "float32" if dtype in ("float16", "bfloat16") else dtype


def counts(ids, n, like, dtype):
    if native(like):
        dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        return like.new_zeros(n, dtype=dtype).scatter_add_(
            0, ids.long(), like.new_ones(ids.shape, dtype=dtype)
        )
    return ops.segment_sum(ops.ones_like(ids, dtype=dtype), ids, n)


def inverse_sqrt(x, minimum):
    if native(x):
        return x.clamp_min(minimum).rsqrt()
    return ops.rsqrt(ops.maximum(x, ops.cast(minimum, x.dtype)))


def kernel_variable(layer):
    """Return a Dense kernel variable without repeated quantization checks."""
    kernel = getattr(layer, "_kernel", None)
    return kernel if kernel is not None else layer.kernel


def linear(x, kernel, bias=None):
    if native(x):
        return linear_values(x, kernel.value, bias)
    y = ops.matmul(x, kernel)
    return y if bias is None else y + bias


def linear_values(x, weight, bias):
    """Apply an already resolved kernel without a second Keras autocast."""
    if bias is None:
        return x @ weight
    return torch.addmm(bias.value, x, weight)


def has_hooks(layer):
    if torch is None:
        return False
    # nn.Module stores hook registries in the instance dict; avoid __getattr__.
    hooks = getattr(layer, "__dict__", {})
    return bool(
        hooks.get("_forward_hooks")
        or hooks.get("_forward_pre_hooks")
        or hooks.get("_backward_hooks")
        or hooks.get("_backward_pre_hooks")
    )


def activation(fn, x):
    if fn is None or fn is keras.activations.linear:
        return x
    if native(x) and fn is keras.activations.relu:
        return torch.relu(x)
    if native(x) and fn is keras.activations.tanh:
        return torch.tanh(x)
    return fn(x)


def compatible(x, weight):
    return native(x) and x.dtype == weight.dtype and x.device == weight.device


def dropout(layer, x, training):
    if (
        native(x)
        and layer.seed is None
        and layer.noise_shape is None
        and not has_hooks(layer)
    ):
        if training and layer.rate:
            return torch.nn.functional.dropout(x, p=layer.rate, training=True)
        return x
    return layer(x, training=training)


def normalize(layer, x, training):
    if (
        not native(x)
        or not layer.built
        or has_hooks(layer)
        or x.dtype not in (torch.float32, torch.float64)
        or getattr(layer, "activity_regularizer", None) is not None
    ):
        return layer(x, training=training)
    if type(layer) is keras.layers.LayerNormalization:
        axis = tuple(layer.axis) if isinstance(layer.axis, (list, tuple)) else (layer.axis,)
        if getattr(layer, "rms_scaling", False) or axis not in ((-1,), (x.ndim - 1,)):
            return layer(x, training=training)
        gamma = layer.gamma.value if layer.gamma is not None else None
        beta = layer.beta.value if layer.beta is not None else None
        if (gamma is not None and not compatible(x, gamma)) or (
            beta is not None and not compatible(x, beta)
        ):
            return layer(x, training=training)
        return torch.nn.functional.layer_norm(
            x, (x.shape[-1],), gamma, beta, layer.epsilon
        )
    if (
        type(layer) is not keras.layers.BatchNormalization
        or x.ndim != 2
        or layer.axis not in (-1, 1)
        or getattr(layer, "synchronized", False)
    ):
        return layer(x, training=training)
    mean, variance = layer.moving_mean.value, layer.moving_variance.value
    gamma = layer.gamma.value if layer.gamma is not None else None
    beta = layer.beta.value if layer.beta is not None else None
    if (
        not compatible(x, mean)
        or not compatible(x, variance)
        or (gamma is not None and not compatible(x, gamma))
        or (beta is not None and not compatible(x, beta))
    ):
        return layer(x, training=training)
    if training and layer.trainable:
        # Keras uses population variance for moving statistics; Torch's
        # training batch_norm instead writes an unbiased estimate.
        batch_mean = x.mean(dim=0)
        centered = x - batch_mean
        batch_var = centered.square().mean(dim=0)
        with torch.no_grad():
            layer.moving_mean.assign(
                mean * layer.momentum + batch_mean * (1 - layer.momentum)
            )
            layer.moving_variance.assign(
                variance * layer.momentum + batch_var * (1 - layer.momentum)
            )
        inv_std = torch.rsqrt(batch_var + layer.epsilon)
        out = centered * (inv_std * gamma if gamma is not None else inv_std)
        return out + beta if beta is not None else out
    return torch.nn.functional.batch_norm(
        x,
        mean,
        variance,
        gamma,
        beta,
        training=False,
        eps=layer.epsilon,
    )
