"""Profile public Keras MPNN training, checking eager vs Inductor before timing."""

import argparse
import time

import keras
import torch

from benchmarks.torch_components import measure
from tf_gnns.models.graphnet import GraphNetMLP, GraphNetMPNN_MLP


def check_gradient(path, expected, actual, composite):
    if expected is None or actual is None:
        assert expected is actual, f"{path}: unused gradient mismatch"
        return
    if composite and expected.is_cuda:
        # Repeated CUDA scatter sums can change cancellation near zero even
        # between eager runs. Bound both worst-entry and L2 error per tensor.
        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-4 + 5e-5 * expected.abs().max().item(),
            rtol=0,
            msg=lambda s: f"{path}: {s}",
        )
        delta = (actual - expected).norm()
        assert delta <= 2e-4 + 5e-5 * expected.norm(), f"{path}: L2 error {delta}"
    else:
        torch.testing.assert_close(
            actual, expected, atol=2e-4, rtol=2e-4, msg=lambda s: f"{path}: {s}"
        )


def batch(n, device, globals_, empty=False):
    # Three disjoint graphs, including one with no edges. Repeated receivers,
    # non-contiguous features, and different node/edge widths are intentional.
    e = 0 if empty else n * 3
    src = torch.randint(n - 1, (e,), device=device)
    dst = torch.where(
        src < n // 2, (src + 2) % (n // 2), n // 2 + (src + 1) % (n - 1 - n // 2)
    )
    ids = torch.arange(n, device=device)
    data = dict(
        nodes=torch.randn(n, 18, device=device)[:, ::2],
        edges=torch.randn(e, 5, device=device),
        senders=src,
        receivers=dst,
        n_nodes=torch.tensor([n // 2, n - 1 - n // 2, 1], device=device),
        n_graphs=torch.tensor(3, device=device),
    )
    if globals_:
        data.update(
            global_attr=torch.randn(3, 4, device=device),
            global_reps_for_nodes=(ids >= n // 2).long() + (ids == n - 1).long(),
            global_reps_for_edges=(src >= n // 2).long(),
        )
    return data


def benchmark(name, steps, device):
    globals_ = name == "global"
    cls = GraphNetMLP if globals_ else GraphNetMPNN_MLP
    opts = dict(
        units=32,
        core_steps=3,
        recurrent=name == "recurrent",
        residual=name != "independent",
        aggregation_function={
            "recurrent": "mean",
            "independent": "sum",
            "global": "mean_max_min_sum",
        }[name],
        node_output_size=3,
        edge_output_size=2,
    )
    if globals_:
        opts["global_output_size"] = 1
    models = [cls(jit_compile=flag, **opts) for flag in (False, True)]
    warm = batch(64, device, globals_)
    for m in models:
        m(warm)
    models[1].set_weights(models[0].get_weights())
    parameters = [[v.value for v in m.trainable_variables] for m in models]
    optimizers = [torch.optim.Adam(m.parameters()) for m in models]
    keys = ["nodes", "edges"] + (["global_attr"] if globals_ else [])

    def backward(i, data, outputs):
        optimizers[i].zero_grad(set_to_none=True)
        result = models[i](data, training=True)
        sum(
            result[key].square().sum() / max(1, result[key].numel()) for key in outputs
        ).backward()
        return result

    for n, empty, outputs in [
        (64, False, keys),
        (97, False, ["nodes"]),
        (51, False, ["edges"]),
        (17, True, keys),
    ]:
        data = batch(n, device, globals_, empty)
        ref = backward(0, data, outputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        actual = backward(1, data, outputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        print(
            name,
            n,
            "first fwd+bwd seconds",
            round(time.perf_counter() - start, 3),
            flush=True,
        )
        for k in keys:
            torch.testing.assert_close(actual[k], ref[k], atol=2e-4, rtol=2e-4)
        for v, a, b in zip(models[0].trainable_variables, *parameters):
            check_gradient(v.path, a.grad, b.grad, globals_)
    initial = models[0].get_weights()
    for n in (64, 2048):
        data = batch(n, device, globals_)
        for i, model in enumerate(models):
            model.set_weights(initial)
            optimizers[i].state.clear()

            def train():
                backward(i, data, keys)
                optimizers[i].step()

            print(
                name,
                n,
                "jit",
                model.jit_compile,
                "Adam median(IQR) us",
                measure(train, device, steps),
                flush=True,
            )
            assert all(torch.isfinite(v).all() for v in parameters[i])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["recurrent", "independent", "global"])
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if keras.backend.backend() != "torch":
        parser.error("Set KERAS_BACKEND=torch")
    torch.set_num_threads(1)
    keras.utils.set_random_seed(42)
    benchmark(
        args.case,
        args.steps,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
