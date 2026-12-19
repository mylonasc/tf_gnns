"""Compare full GraphNet updates and composite aggregation against PyG scatter."""

import argparse

import keras
import torch
from torch_geometric.utils import scatter

from benchmarks.torch_components import compare
from tf_gnns.graphnet_utils import GraphNet, make_full_graphnet_functions


def linear_chain(model):
    # Read once outside timing; the reference uses the same weight tensors.
    layers = [layer for layer in model.layers if isinstance(layer, keras.layers.Dense)]
    weights = [
        (layer.kernel.value, layer.bias.value if layer.bias is not None else None)
        for layer in layers
    ]

    def apply(*args):
        x = torch.cat(args, -1)
        for i, (kernel, bias) in enumerate(weights):
            x = torch.nn.functional.linear(x, kernel.T, bias)
            if i in (1, 2):
                x = x.relu()
        return x

    return apply


def benchmark(n, width, mode, device, steps, compiled):
    groups, e = n // 32, 4 * n
    batch = torch.arange(n, device=device) // 32
    edge_batch = torch.arange(e, device=device) // 128
    src = edge_batch * 32 + torch.randint(32, (e,), device=device)
    # Cover all groups for baseline runs; isolated receivers are tested separately.
    dst = torch.arange(e, device=device) % 32 + edge_batch * 32
    x, m, g = [
        torch.randn(k, width, device=device, requires_grad=True) for k in (n, e, groups)
    ]
    td = dict(
        nodes=x,
        edges=m,
        global_attr=g,
        senders=src,
        receivers=dst,
        global_reps_for_nodes=batch,
        global_reps_for_edges=edge_batch,
        n_graphs=torch.tensor(groups, device=device),
    )
    net = GraphNet(
        **make_full_graphnet_functions(width, width, aggregation_function=mode)
    )
    edge, node, glob = map(
        linear_chain, (net.edge_function, net.node_function, net.global_function)
    )

    def pool(data, index, size):
        cols = [
            scatter(data, index, dim=0, dim_size=size, reduce=name)
            for name in mode.split("_")
        ]
        return cols[0] if len(cols) == 1 else torch.cat(cols, -1)

    def reference():
        edges = edge(
            m,
            x.index_select(0, src),
            x.index_select(0, dst),
            g.index_select(0, edge_batch),
        )
        nodes = node(x, pool(edges, dst, n), g.index_select(0, batch))
        return glob(g, pool(nodes, batch, groups), pool(edges, edge_batch, groups))

    inputs = (x, m, g, *(v.value for v in net.weights))
    compare(
        mode,
        [
            (lambda: pool(m, dst, n), (m,)),
            (lambda: net.edge_aggregation_function_seg(m, dst, n), (m,)),
        ],
        steps,
        compiled,
    )
    compare(
        "global-" + mode,
        [
            (reference, inputs),
            (lambda: net.eval_tensor_dict(td)["global_attr"], inputs),
        ],
        steps,
        compiled,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--mode", choices=("mean", "mean_max", "mean_max_min", "mean_max_min_sum")
    )
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    keras.utils.set_random_seed(42)
    print(
        device,
        "median(IQR) us: reference inference / forward+grad, tf_gnns inference / forward+grad",
    )
    for n, width in [(64, 32), (2048, 64)]:
        print(n, width)
        modes = (
            [args.mode]
            if args.mode
            else ("mean", "mean_max", "mean_max_min", "mean_max_min_sum")
        )
        for mode in modes:
            benchmark(n, width, mode, device, args.steps, args.compile)
