"""Stock Torch implementation of SparseGCNConv's linear graph operation."""

import torch


def project_graph(layer, graph):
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
        and layer._feature_dtype == str(x.dtype).split(".")[-1]
        and layer._index_dtype in ("int32", "int64")
        and (weights is None or isinstance(weights, torch.Tensor))
    ):
        return None

    src, dst = src.long(), dst.long()
    if weights is not None:
        weights = weights.reshape(-1).to(x.dtype)

    # Treat the added diagonal separately: no arange, no concatenated edge
    # tensors, and no repeated gather of every node. Existing loops still count.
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

    messages = x.index_select(0, src)
    if weights is not None:
        messages = messages * weights.unsqueeze(1)
    agg = torch.zeros_like(x, memory_format=torch.contiguous_format)
    if x.is_cuda:
        agg.scatter_add_(0, dst[:, None].expand_as(messages), messages)
    else:
        agg.index_add_(0, dst, messages)
    if layer.add_self_loops:
        agg = agg + (x * inv.square().unsqueeze(1) if layer.normalize else x)

    out = agg @ layer.kernel.value
    if layer.root_kernel is not None:
        out = out + x @ layer.root_kernel.value
    if layer.bias is not None:
        out = out + layer.bias.value
    return out
