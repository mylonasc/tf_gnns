"""Profile SparseGCN training with active normalization and dropout."""

import argparse
import time

import keras
import torch

from benchmarks.torch_components import measure
from tf_gnns.models.gcn import SparseGCN


def benchmark(norm, rate, steps):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    graphs = [
        dict(
            nodes=torch.randn(n, 32, device=device),
            senders=torch.randint(n, (4 * n,), device=device),
            receivers=torch.randint(n, (4 * n,), device=device),
        )
        for n in (64, 2048)
    ]
    initial = None
    for jit in (False, True):
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        layer = SparseGCN(
            [32, 32],
            batchnorm=norm == "batch",
            layernorm=norm == "layer",
            dropout_rate=rate,
            jit_compile=jit,
        )
        layer(graphs[0], training=False)
        if initial is None:
            initial = layer.get_weights()
        for graph in graphs:
            layer.set_weights(initial)
            opt = torch.optim.Adam(layer.parameters())

            def train():
                opt.zero_grad(set_to_none=True)
                nodes = layer(graph, training=True)["nodes"]
                loss = (nodes[:, 0] - graph["nodes"][:, 0]).square().mean()
                loss.backward()
                opt.step()
                return loss.detach()

            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            assert torch.isfinite(train())
            startup = time.perf_counter() - start
            result = measure(train, device, steps)
            assert torch.isfinite(train())
            counters = torch._dynamo.utils.counters
            print(
                device,
                norm,
                rate,
                len(graph["nodes"]),
                "jit",
                jit,
                "first seconds",
                round(startup, 3),
                "median(IQR) us",
                result,
                "graphs",
                counters["stats"]["unique_graphs"],
                "breaks",
                sum(counters["graph_break"].values()),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norm", choices=["batch", "layer", "none"], default="batch")
    parser.add_argument("--rate", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch")
    benchmark(args.norm, args.rate, args.steps)
