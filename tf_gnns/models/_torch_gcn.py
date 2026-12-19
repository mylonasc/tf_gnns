"""Stock Torch implementation of SparseGCNConv's linear graph operation."""

import keras
import torch


def _prepare(layer, graph):
    """Return None for symbolic inputs or policies needing Keras conversion."""
    x, src, dst = graph["nodes"], graph["senders"], graph["receivers"]
    weights = graph.get("edge_weights")
    if not (
        isinstance(x, torch.Tensor)
        and isinstance(src, torch.Tensor)
        and isinstance(dst, torch.Tensor)
        and x.ndim == 2
        and src.ndim == dst.ndim == 1
        and src.dtype in (torch.int32, torch.int64)
        and dst.dtype in (torch.int32, torch.int64)
        and x.dtype in (torch.float32, torch.float64)
        and layer._feature_dtype
        == ("float32" if x.dtype == torch.float32 else "float64")
        and layer._index_dtype in ("int32", "int64")
        and (weights is None or isinstance(weights, torch.Tensor))
    ):
        return None

    src, dst = src.long(), dst.long()
    if weights is not None:
        weights = weights.reshape(-1).to(x.dtype)

    # Treat the added diagonal separately: no arange, no concatenated edge
    # tensors, and no repeated gather of every node. Existing loops still count.
    diagonal = None
    if layer.normalize:
        degree = x.new_zeros(x.size(0))
        degree.scatter_add_(
            0, dst, x.new_ones(dst.shape) if weights is None else weights
        )
        if layer.add_self_loops:
            degree = degree + 1
        inv = degree.clamp_min(1e-12).rsqrt()
        scale = inv.index_select(0, dst) * inv.index_select(0, src)
        weights = scale if weights is None else weights * scale
        if layer.add_self_loops:
            diagonal = inv.square().unsqueeze(1)
    return src, dst, weights, diagonal


def _project(layer, x, topology):
    src, dst, weights, diagonal = topology

    messages = x.index_select(0, src)
    if weights is not None:
        messages = messages * weights.unsqueeze(1)
    agg = torch.zeros_like(x, memory_format=torch.contiguous_format)
    if x.is_cuda:
        agg.scatter_add_(0, dst[:, None].expand_as(messages), messages)
    else:
        agg.index_add_(0, dst, messages)
    if layer.add_self_loops:
        agg = agg + (x * diagonal if diagonal is not None else x)

    out = agg @ layer.kernel.value
    if layer.root_kernel is not None:
        out = out + x @ layer.root_kernel.value
    if layer.bias is not None:
        out = out + layer.bias.value
    return out


def project_graph(layer, graph):
    topology = _prepare(layer, graph)
    return None if topology is None else _project(layer, graph["nodes"], topology)


def _has_hooks(layer):
    return bool(
        layer._forward_hooks
        or layer._forward_pre_hooks
        or layer._backward_hooks
        or layer._backward_pre_hooks
    )


def _batch_norm(bn, x, training):
    mean, variance = bn.moving_mean.value, bn.moving_variance.value
    if training and bn.trainable:
        # Keras updates both moving statistics with population moments. Native
        # training batch_norm uses an unbiased variance for the running buffer.
        batch_mean = x.mean(dim=0)
        batch_var = x.square().mean(dim=0) - batch_mean.square()
        with torch.no_grad():
            bn.moving_mean.assign(mean * bn.momentum + batch_mean * (1 - bn.momentum))
            bn.moving_variance.assign(
                variance * bn.momentum + batch_var * (1 - bn.momentum)
            )
        scale = torch.rsqrt(batch_var + bn.epsilon) * bn.gamma.value
        return (x - batch_mean) * scale + bn.beta.value
    return torch.nn.functional.batch_norm(
        x, mean, variance, bn.gamma.value, bn.beta.value, training=False, eps=bn.epsilon
    )


def project_stack(stack, graph, training=False):
    """Reuse topology within one plain stack call, never across input graphs."""
    if stack.residual or _has_hooks(stack.dropout):
        return None
    # Keras uses native Torch dropout for its unseeded, unstructured masks.
    if (
        training
        and stack.dropout.rate
        and (stack.dropout.seed is not None or stack.dropout.noise_shape is not None)
    ):
        return None
    first = stack.convs[0]
    for layer in stack.convs:
        if (
            not layer.built
            or layer.activation
            not in (keras.activations.linear, keras.activations.relu)
            or layer.normalize != first.normalize
            or layer.add_self_loops != first.add_self_loops
            or _has_hooks(layer)
            or any(
                norm is not None and (not norm.built or _has_hooks(norm))
                for norm in (layer.bn, layer.ln)
            )
        ):
            return None
    topology = _prepare(first, graph)
    if topology is None:
        return None
    x = graph["nodes"]
    for i, layer in enumerate(stack.convs):
        x = _project(layer, x, topology)
        if layer.bn is not None:
            x = _batch_norm(layer.bn, x, training)
        if layer.ln is not None:
            ln = layer.ln
            x = torch.nn.functional.layer_norm(
                x, (layer.units,), ln.gamma.value, ln.beta.value, ln.epsilon
            )
        if layer.activation is keras.activations.relu:
            x = torch.relu(x)
        if training and stack.dropout.rate and i < len(stack.convs) - 1:
            x = torch.nn.functional.dropout(x, p=stack.dropout.rate, training=True)
    return {**graph, "nodes": x}
