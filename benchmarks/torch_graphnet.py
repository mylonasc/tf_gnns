"""Matched factory GraphNet vs Torch MLPs and PyG scatter (no NNConv)."""

import argparse

import keras
import torch
from torch_geometric.utils import scatter

from benchmarks.torch_components import compare, measure
from tf_gnns import GraphNet, make_mlp_graphnet_functions


def reference_mlp(width, fields, device):
    return torch.nn.Sequential(
        torch.nn.Linear(fields * width, width, bias=False),
        torch.nn.Linear(width, width),
        torch.nn.ReLU(),
        torch.nn.Linear(width, width),
        torch.nn.ReLU(),
        torch.nn.Linear(width, width),
    ).to(device)


def benchmark(n, e, width, steps, device):
    graph = dict(
        nodes=torch.randn(n, width, device=device, requires_grad=True),
        edges=torch.randn(e, width, device=device, requires_grad=True),
        senders=torch.randint(n, (e,), device=device),
        receivers=torch.randint(n, (e,), device=device),
    )
    net = GraphNet(
        **make_mlp_graphnet_functions(
            width,
            node_input_size=width,
            edge_input_size=width,
            node_output_size=width,
            edge_output_size=width,
            aggregation_function="mean",
        )
    )
    edge = reference_mlp(width, 3, device)
    node = reference_mlp(width, 2, device)
    refs, params = [], []
    for mlp, model in [(edge, net.edge_function), (node, net.node_function)]:
        for i, linear in enumerate(
            layer for layer in mlp if isinstance(layer, torch.nn.Linear)
        ):
            dense = model.get_layer(f"dense_{i}")
            dense.kernel.assign(linear.weight.detach().T)
            if linear.bias is not None:
                dense.bias.assign(linear.bias.detach())
            refs.append(linear)
            params.append(dense)

    x, edges = graph["nodes"], graph["edges"]
    src, dst = graph["senders"], graph["receivers"]
    ref_inputs = (
        x,
        edges,
        *(r.bias for r in refs if r.bias is not None),
        *(r.weight for r in refs),
    )
    inputs = (
        x,
        edges,
        *(p.bias.value for p in params if p.bias is not None),
        *(p.kernel.value for p in params),
    )

    def reference():
        h, m = x, edges
        for _ in range(depth):
            m = edge(
                torch.cat((m, h.index_select(0, src), h.index_select(0, dst)), dim=1)
            )
            pooled = scatter(m, dst, dim=0, dim_size=n, reduce="mean")
            h = node(torch.cat((h, pooled), dim=1))
        return h

    def candidate():
        td = graph
        for _ in range(depth):
            td = net.eval_tensor_dict(td)
        return td["nodes"]

    for depth in (1, 3):
        compare(
            f"core{depth}",
            [(reference, ref_inputs), (candidate, inputs)],
            steps,
            False,
            transpose_from=len(inputs) - len(params),
        )

    # Include optimizer and loss on the three-step recurrent graph. Each side
    # owns its parameters; graph inputs are no longer differentiation targets.
    x.requires_grad_(False)
    edges.requires_grad_(False)
    for label, fn, variables in [
        ("reference", reference, ref_inputs),
        ("tf_gnns", candidate, inputs),
    ]:
        optimizer = torch.optim.Adam(variables[2:], lr=1e-3)

        def train():
            optimizer.zero_grad(set_to_none=True)
            loss = fn().square().mean()
            loss.backward()
            optimizer.step()

        print(label, "core3+Adam", measure(train, device, steps), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        device,
        "median(IQR) us: reference inference / forward+grad, tf_gnns inference / forward+grad",
    )
    for shape in [(64, 256, 32), (4096, 32768, 64)]:
        print(shape)
        benchmark(*shape, args.steps, device)
