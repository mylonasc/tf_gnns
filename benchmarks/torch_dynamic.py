"""Warm and time a rotating set of GCN sizes; report Dynamo graph counts."""

import argparse
import itertools
import time

import keras
import torch
from torch_geometric.nn import GCNConv

from benchmarks.torch_components import measure
from tf_gnns.models.gcn import SparseGCN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--small", action="store_true", help="Repeat just the 64-node graph"
    )
    parser.add_argument(
        "--check-grad",
        action="store_true",
        help="Also check compiled training gradients",
    )
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        raise RuntimeError("Set KERAS_BACKEND=torch")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphs = []
    for n, e in [(64, 256), (195, 671), (1024, 3889), (4096, 32768)]:
        src = torch.randint(n, (e,), device=device)
        dst = (src + torch.randint(1, n, (e,), device=device)) % n
        graphs.append((torch.randn(n, 32, device=device), torch.stack((src, dst))))
        if args.small:
            break
    model = SparseGCN([32, 32], batchnorm=False, use_root_transform=False)
    layers = [GCNConv(32, 32).to(device) for _ in range(2)]

    def reference(x, index):
        return layers[1](layers[0](x, index).relu(), index)

    def candidate(x, index):
        return model(dict(nodes=x, senders=index[0], receivers=index[1]))["nodes"]

    candidate(*graphs[0])
    for conv, ref in zip(model.convs, layers):
        conv.kernel.assign(ref.lin.weight.detach().T)
        conv.bias.assign(ref.bias.detach())
    with torch.inference_mode():
        expected = [reference(*g) for g in graphs]

    def prebuilt(x, index):
        return model.call(dict(nodes=x, senders=index[0], receivers=index[1]))["nodes"]

    internal = SparseGCN(
        [32, 32], batchnorm=False, use_root_transform=False, jit_compile=True
    )

    def public_jit(x, index):
        return internal(dict(nodes=x, senders=index[0], receivers=index[1]))["nodes"]

    public_jit(*graphs[0])
    internal.set_weights(model.get_weights())

    if args.check_grad:
        run = torch.compile(prebuilt, dynamic=True, fullgraph=True)
        for x, index in graphs:
            x.requires_grad_(True)
            a, b = run(x, index), reference(x, index)
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
            upstream = torch.randn_like(a)
            actual = torch.autograd.grad(
                a, [x, *(c.kernel.value for c in model.convs)], upstream
            )
            target = torch.autograd.grad(
                b, [x, *(c.lin.weight for c in layers)], upstream
            )
            torch.testing.assert_close(
                actual, (target[0], target[1].T, target[2].T), atol=3e-4, rtol=3e-4
            )
            x.requires_grad_(False)
        print("Compiled input and kernel gradients matched PyG", flush=True)
    with torch.inference_mode():
        time_inference(
            reference, candidate, prebuilt, public_jit, graphs, expected, device
        )


def time_inference(
    reference, candidate, prebuilt, public_jit, graphs, expected, device
):
    for name, fn in [
        ("pyg", reference),
        ("tf_gnns", candidate),
        ("prebuilt", prebuilt),
        ("public-jit", public_jit),
    ]:
        for compiled in (False,) if fn is public_jit else (False, True):
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            run = (
                torch.compile(fn, dynamic=True, fullgraph=fn is prebuilt)
                if compiled
                else fn
            )
            start = time.perf_counter()
            outputs = [run(*g) for g in graphs]
            if device.type == "cuda":
                torch.cuda.synchronize()
            startup = time.perf_counter() - start
            torch.testing.assert_close(outputs, expected, atol=2e-5, rtol=2e-4)
            cycle = itertools.cycle(graphs)
            result = measure(lambda: run(*next(cycle)), device, 40)
            counters = torch._dynamo.utils.counters
            print(
                device,
                name,
                "dynamic" if compiled or fn is public_jit else "eager",
                f"first sweep {startup:.3f}s",
                result,
                "us",
                counters["stats"]["unique_graphs"],
                "graphs",
                sum(counters["graph_break"].values()),
                "breaks",
                flush=True,
            )


if __name__ == "__main__":
    main()
