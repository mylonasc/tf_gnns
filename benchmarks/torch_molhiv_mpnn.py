"""Matched MOLHIV encode/process/decode training with real bond features."""

import argparse
import gzip
from pathlib import Path

import keras
import numpy as np
import torch
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter

from benchmarks.torch_components import measure
from benchmarks.torch_molhiv import load
from tf_gnns.models.graphnet import GraphNetMPNN_MLP


def copy_mlp(model, pairs):
    layers = []
    for layer in model.layers:
        if not isinstance(layer, keras.layers.Dense):
            continue
        weight = layer.kernel.value
        dense = torch.nn.Linear(
            *weight.shape, bias=layer.use_bias, device=weight.device
        )
        pairs.append((weight, dense.weight, True))
        if layer.use_bias:
            pairs.append((layer.bias.value, dense.bias, False))
        layers.append(dense)
        if layer.activation is keras.activations.relu:
            layers.append(torch.nn.ReLU())
        else:
            assert layer.activation is keras.activations.linear
    return torch.nn.Sequential(*layers)


def benchmark(args, count, device):
    x, index, batch, labels = load(args.raw, count, device)
    src, dst = index
    with gzip.open(args.raw / "edge-feat.csv.gz") as stream:
        bonds = np.loadtxt(stream, delimiter=",", max_rows=len(src) // 2, ndmin=2)
    edges = torch.tensor(bonds, device=device, dtype=x.dtype).repeat(2, 1)
    td = dict(nodes=x, edges=edges, senders=src, receivers=dst)
    model = GraphNetMPNN_MLP(
        units=32,
        core_steps=3,
        recurrent=not args.independent,
        residual=not args.no_residual,
        node_output_size=1,
        edge_output_size=1,
        jit_compile=args.jit,
    )
    model(td)
    pairs = []

    def copy_block(block):
        return copy_mlp(block.node_function, pairs), copy_mlp(
            block.edge_function, pairs
        )

    encode = copy_block(model.g_enc_determ)
    cores = [copy_block(core) for core in dict.fromkeys(model.g_core_determ)]
    decode = copy_block(model.g_dec_determ)
    assert {id(p) for p in model.parameters()} == {id(p) for p, _, _ in pairs}
    with torch.no_grad():
        for p, q, transpose in pairs:
            q.copy_(p.T if transpose else p)

    def reference():
        h, m = encode[0](x), encode[1](edges)
        for i in range(3):
            node, edge = cores[i if args.independent else 0]
            update = edge(
                torch.cat([m, h.index_select(0, src), h.index_select(0, dst)], dim=1)
            )
            agg = scatter(update, dst, dim=0, dim_size=len(x), reduce="mean")
            new_h = node(torch.cat([h, agg], dim=1))
            h, m = (new_h, update) if args.no_residual else (h + new_h, m + update)
        return decode[0](h), decode[1](m)

    def candidate():
        result = model(td, training=True)
        return result["nodes"], result["edges"]

    # Use both output heads and identical per-graph readout on each side.
    edge_batch = batch[src]
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def step(fn, opt):
        opt.zero_grad(set_to_none=True)
        nodes, bonds = fn()
        logits = global_mean_pool(nodes, batch, size=count) + global_mean_pool(
            bonds, edge_batch, size=count
        )
        loss_fn(logits, labels).backward()
        opt.step()
        return logits.detach()

    ref_fn = torch.compile(reference, dynamic=True) if args.jit else reference
    ref_opt = torch.optim.Adam([q for _, q, _ in pairs])
    opt = torch.optim.Adam(model.parameters())
    expected = step(ref_fn, ref_opt)
    actual = step(candidate, opt)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    for p, q, transpose in pairs:
        torch.testing.assert_close(
            p.grad, q.grad.T if transpose else q.grad, atol=2e-5, rtol=2e-4
        )
    print(
        count,
        "graphs: Torch+PyG / tf_gnns train median(IQR) us",
        measure(lambda: step(ref_fn, ref_opt), device, args.steps),
        measure(lambda: step(candidate, opt), device, args.steps),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--jit", action="store_true")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--no-residual", action="store_true")
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch")
    keras.utils.set_random_seed(42)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device, args)
    for count in (1, 64, 512):
        benchmark(args, count, device)
