"""Seeded public layer coverage and portable reduction alternatives."""

import argparse

import keras
import torch

from benchmarks.torch_components import measure
from tf_gnns import backend_ops
from tf_gnns.models.gcn import GCNv2, SparseGCN, SparseGCNConv
from tf_gnns.models.graphnet import GNCellMLP, GraphIndep


def bench(name, fn, inputs, steps):
    result = fn()
    assert all(torch.isfinite(y).all() for y in result)
    upstream = tuple(torch.randn_like(y) for y in result)

    def backward():
        return torch.autograd.grad(fn(), inputs, upstream)

    grads = backward()
    assert all(torch.isfinite(g).all() for g in grads)
    device = result[0].device
    with torch.inference_mode():
        inference = measure(fn, device, steps)
    training = measure(backward, device, steps)
    print(name, inference, training, flush=True)


def reductions(data, args):
    values, ids = data["edges"], data["receivers"]
    n = len(data["nodes"])

    def scatter(x, index):
        target = keras.ops.zeros((n, x.shape[1]), dtype=x.dtype)
        return keras.ops.scatter_update(
            target, keras.ops.expand_dims(index, -1), x, reduction="add"
        )

    expected = values.new_zeros(n, values.shape[1]).index_add_(0, ids, values)
    upstream = torch.randn_like(expected)
    for name, op in [
        ("keras-segment", lambda x, i: keras.ops.segment_sum(x, i, n)),
        ("keras-scatter", scatter),
        ("facade", lambda x, i: backend_ops.segment_sum(x, i, n)),
    ]:
        if args.jit:
            op = torch.compile(op, dynamic=True)
        y = op(values, ids)
        torch.testing.assert_close(y, expected, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(
            torch.autograd.grad(y, values, upstream)[0], upstream[ids]
        )
        bench(name, lambda: (op(values, ids),), [values], args.steps)


def layers(data, args):
    width = data["nodes"].shape[-1]
    opts = dict(jit_compile=args.jit, batchnorm=False)
    cases = {
        "bare": lambda: SparseGCNConv(
            width,
            normalize=False,
            add_self_loops=False,
            use_root_transform=False,
            **opts,
        ),
        "loops": lambda: SparseGCNConv(
            width, normalize=False, use_root_transform=False, **opts
        ),
        "normalized": lambda: SparseGCNConv(width, use_root_transform=False, **opts),
        "root": lambda: SparseGCNConv(width, **opts),
        "weighted": lambda: SparseGCNConv(width, **opts),
        "plain": lambda: SparseGCN([width, width], **opts),
        "residual": lambda: SparseGCN([width, width], residual=True, **opts),
        "projection": lambda: SparseGCN(
            [width // 2, width], residual=True, residual_projection=True, **opts
        ),
        "v2": lambda: GCNv2(width, 5, num_layers=2, **opts),
        "v2-no-shortcut": lambda: GCNv2(
            width, 5, num_layers=2, use_shortcut=False, **opts
        ),
        "independent": lambda: GraphIndep(width, gn_mlp_units=width),
        "cell": lambda: GNCellMLP(width, core_size=width),
        "global": lambda: GNCellMLP(width, core_size=width),
        "custom": lambda: GNCellMLP(
            width, core_size=width, activation="tanh", layernorm_last_layer=True
        ),
    }
    for name, factory in cases.items():
        if args.case and name not in args.case:
            continue
        keras.utils.set_random_seed(42)
        model = factory()
        keys = ["nodes", "senders", "receivers"]
        outputs = ["nodes"]
        if isinstance(model, (GraphIndep, GNCellMLP)):
            keys.append("edges")
            outputs.append("edges")
            if name == "global":
                keys.extend(
                    ["global_attr", "global_reps_for_nodes", "global_reps_for_edges"]
                )
                outputs.append("global_attr")
        if name == "weighted":
            keys.append("edge_weights")
        td = {k: data[k] for k in keys}

        def run():
            y = model(td)
            return tuple(y[k] for k in outputs)

        run()
        params = [v for v in td.values() if v.requires_grad] + [
            v.value for v in model.trainable_variables
        ]
        bench(name, run, params, args.steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--jit", action="store_true")
    parser.add_argument("--reductions", action="store_true")
    parser.add_argument("--case", nargs="+")
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch")
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device, args, "inference and forward+grad median(IQR) us")
    for n, e, d in [(64, 256, 32), (4096, 32768, 64)]:
        print(n, e, d, flush=True)
        torch.manual_seed(42)
        ids = torch.arange(n, device=device) // 32
        src = torch.randint(n, (e,), device=device)
        dst = ids[src] * 32 + torch.randint(32, (e,), device=device)
        graph = dict(
            nodes=torch.randn(n, d, device=device, requires_grad=True),
            edges=torch.randn(e, d, device=device, requires_grad=True),
            senders=src,
            receivers=dst,
            edge_weights=torch.rand(e, device=device, requires_grad=True),
            global_attr=torch.randn(n // 32, d, device=device, requires_grad=True),
            global_reps_for_nodes=ids,
            global_reps_for_edges=ids[src],
        )
        (reductions if args.reductions else layers)(graph, args)
