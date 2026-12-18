"""Matched Torch backend benchmarks. Run with KERAS_BACKEND=torch, -m benchmarks.torch_components."""

import argparse
import statistics
import time

import keras
import torch
import torch_geometric
from torch_geometric.nn import GCNConv
from torch_geometric.utils import scatter

from tf_gnns import backend_ops as ops
from tf_gnns.models.gcn import SparseGCNConv


def measure(fn, device, steps):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(5):
        fn()
    sync()
    times = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(steps):
            fn()
        sync()
        times.append((time.perf_counter() - start) * 1e6 / steps)
    q1, median, q3 = statistics.quantiles(times, n=4)
    return f"{median:.1f}({q3 - q1:.1f})"


def compare(label, pair, steps, compile_model, transpose_from=None):
    # Each implementation supplies a closure and its input/parameter tensors
    # in matching logical order (including transposed linear kernels).
    upstream = None
    timings = []
    for fn, inputs in pair:
        if compile_model:
            fn = torch.compile(fn)
        out = fn()
        if upstream is None:
            upstream = torch.randn_like(out)
            expected = out.detach()
            gradients = torch.autograd.grad(out, inputs, upstream)
        else:
            torch.testing.assert_close(out, expected, atol=2e-5, rtol=2e-4)
            for i, (actual, ref) in enumerate(
                zip(torch.autograd.grad(out, inputs, upstream), gradients)
            ):
                if transpose_from is not None and i >= transpose_from:
                    ref = ref.T
                torch.testing.assert_close(actual, ref, atol=2e-4, rtol=2e-4)

        def forward_backward():
            return torch.autograd.grad(fn(), inputs, upstream)

        with torch.inference_mode():
            inference = measure(fn, out.device, steps)
        training = measure(forward_backward, out.device, steps)
        timings.extend([inference, training])
    print(label, *timings, flush=True)


def components(args, n, e, width, device):
    x = torch.randn(n, width, device=device, requires_grad=True)
    messages = torch.randn(e, width, device=device, requires_grad=True)
    src = torch.randint(n, (e,), device=device)
    dst = (src + torch.randint(1, n, (e,), device=device)) % n
    edge_index = torch.stack((src, dst))  # No existing loops in either GCN.
    ids = dst.int() if args.int32 else dst

    def run(label, ref, candidate, inputs):
        compare(label, [(ref, inputs), (candidate, inputs)], args.steps, args.compile)

    if not args.gcn_only:
        run("gather", lambda: x.index_select(0, dst), lambda: ops.gather(x, ids), (x,))
        run("concat", lambda: torch.cat([x, x], -1), lambda: ops.concat([x, x]), (x,))
        for name, reduce in [
            ("sum", ops.segment_sum),
            ("mean", ops.segment_mean),
            ("max", ops.segment_max_or_zero),
            ("min", ops.segment_min_or_zero),
        ]:
            run(
                name,
                lambda: scatter(messages, dst, dim=0, dim_size=n, reduce=name),
                lambda: reduce(messages, ids, n),
                (messages,),
            )
        batch = torch.arange(n, device=device) // 32
        run(
            "pool",
            lambda: scatter(x, batch, dim=0, dim_size=n // 32, reduce="mean"),
            lambda: ops.segment_mean(x, batch, n // 32),
            (x,),
        )

    for depth in (1, 2):
        graph = {"nodes": x, "senders": src, "receivers": dst}
        layers = [
            SparseGCNConv(width, use_root_transform=False, batchnorm=False)
            for _ in range(depth)
        ]
        refs = [GCNConv(width, width).to(device) for _ in layers]
        for layer, ref in zip(layers, refs):
            layer(graph)
            layer.kernel.assign(ref.lin.weight.detach().T)
            layer.bias.assign(ref.bias.detach())

        def reference():
            y = x
            for ref in refs:
                y = ref(y, edge_index)
            return y

        def candidate():
            td = graph
            for layer in layers:
                td = layer(td)
            return td["nodes"]

        compare(
            f"gcn{depth}",
            [
                (
                    reference,
                    (x, *(r.bias for r in refs), *(r.lin.weight for r in refs)),
                ),
                (
                    candidate,
                    (
                        x,
                        *(layer.bias.value for layer in layers),
                        *(layer.kernel.value for layer in layers),
                    ),
                ),
            ],
            args.steps,
            args.compile,
            transpose_from=depth + 1,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--int32", action="store_true", help="int32 facade IDs, PyG stays int64"
    )
    parser.add_argument("--gcn-only", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch before starting Python")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        device, keras.__version__, torch.__version__, torch_geometric.__version__, args
    )
    print(
        "median(IQR) us: reference inference / forward+grad, tf_gnns inference / forward+grad"
    )
    for shape in [(64, 256, 32), (4096, 32768, 64)]:
        print(shape)
        components(args, *shape, device)


if __name__ == "__main__":
    main()
