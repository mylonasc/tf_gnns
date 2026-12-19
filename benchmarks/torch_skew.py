"""Compare precision, degree skew and incremental CUDA peak memory on fixed graphs."""

import argparse

import keras
import torch

from benchmarks.torch_components import measure
from tf_gnns.models.gcn import SparseGCN
from tf_gnns.models.graphnet import GraphNetMPNN_MLP


def profile(fn, device, steps):
    timing = measure(fn, device, steps)
    if device.type != "cuda":
        return timing
    # measure() has synchronized after warmup and timing. Live parameters,
    # graph storage and existing compiler allocations are excluded.
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    return f"{timing} {peak / 2**20:.2f} MiB"


def benchmark(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    keras.utils.set_random_seed(42)
    n, e = 4096, 32768
    graph = dict(
        nodes=torch.randn(n, 32, device=device, requires_grad=True),
        senders=torch.randint(n, (e,), device=device),
        receivers=torch.randint(n, (e,), device=device),
    )
    if args.model == "mpnn":
        graph["edges"] = torch.randn(e, 8, device=device, requires_grad=True)

    def make(jit):
        if args.model == "mpnn":
            return GraphNetMPNN_MLP(
                units=32, core_steps=2, recurrent=True, jit_compile=jit
            )
        return SparseGCN([32, 32], batchnorm=False, jit_compile=jit)

    keras.mixed_precision.set_global_policy("float32")
    reference = make(False)
    reference(graph)
    keras.mixed_precision.set_global_policy(args.policy)
    layer = make(args.jit)
    layer(graph)
    layer.set_weights(reference.get_weights())
    inputs = [v for v in graph.values() if v.requires_grad]
    params = [v.value for v in layer.trainable_variables]

    def forward():
        result = layer(graph)
        return [result[k] for k in ("nodes", "edges") if k in result]

    def backward():
        loss = sum(y.float().square().mean() for y in forward())
        return torch.autograd.grad(loss, inputs + params)

    print(
        device, args, "inference / forward+grad median(IQR) us and peak allocated delta"
    )
    for skew in (False, True):
        if skew:
            graph["receivers"][: e // 2] = 0
        with torch.inference_mode():
            ref = reference(graph)["nodes"]
            actual = forward()[0].float()
            error = (actual - ref).norm() / ref.norm().clamp_min(1e-8)
            assert torch.isfinite(error) and error < (
                1e-4 if args.policy == "float32" else 0.05
            ), error
            inference = profile(forward, device, args.steps)
        assert all(torch.isfinite(g).all() for g in backward())
        training = profile(backward, device, args.steps)
        print(
            "hub" if skew else "uniform",
            f"relative L2 {error.item():.5g}",
            inference,
            training,
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["gcn", "mpnn"], default="gcn")
    parser.add_argument(
        "--policy",
        choices=["float32", "mixed_float16", "mixed_bfloat16"],
        default="float32",
    )
    parser.add_argument("--jit", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch")
    benchmark(parser.parse_args())
