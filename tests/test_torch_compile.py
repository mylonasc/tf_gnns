"""Torch compilation through the public Keras layer and model APIs."""

import keras
import numpy as np
import pytest

from tf_gnns.models.gcn import GCNv2, SparseGCN, SparseGCNConv
from tf_gnns.models.graphnet import GraphNetMLP, GraphNetMPNN_MLP

pytestmark = pytest.mark.skipif(keras.backend.backend() != "torch", reason="Torch only")


@pytest.fixture
def captures(monkeypatch):
    # Exercise real Dynamo tracing in CI without requiring a C++ toolchain.
    import torch

    original = torch.compile
    graphs = []

    def capture(gm, inputs):
        graphs.append(gm)
        return gm.forward

    def compile_fn(fn, **kwargs):
        return original(fn, backend=capture, **kwargs)

    monkeypatch.setattr(torch, "compile", compile_fn)
    torch._dynamo.reset()
    yield graphs
    torch._dynamo.reset()


def graph(n):
    import torch

    return dict(
        nodes=torch.randn(n, 3),
        senders=torch.arange(n),
        receivers=torch.arange(n).roll(1),
    )


@pytest.mark.parametrize("policy", ["mixed_float16", "mixed_bfloat16"])
@pytest.mark.parametrize("cls", [SparseGCN, GraphNetMPNN_MLP])
def test_mixed_precision_matches_child_layers(monkeypatch, policy, cls):
    import torch

    from tf_gnns import _primitives

    old = keras.mixed_precision.global_policy()
    try:
        keras.mixed_precision.set_global_policy(policy)
        layer = (
            cls([8, 4], batchnorm=False)
            if cls is SparseGCN
            else cls(units=8, recurrent=True, core_steps=2)
        )
        g = graph(17)
        g["edges"] = torch.randn(17, 2)
        layer(g)
        actual = layer(g)["nodes"]
        assert actual.dtype == getattr(torch, layer.compute_dtype)
        params = tuple(layer.parameters())
        grad = torch.autograd.grad(
            actual.float().square().mean(), params, allow_unused=True
        )
        monkeypatch.setattr(_primitives, "can_inline", lambda x, dtype: False)
        expected = layer(g)["nodes"]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            grad,
            torch.autograd.grad(
                expected.float().square().mean(), params, allow_unused=True
            ),
            atol=1e-4,
            rtol=1e-3,
        )
    finally:
        keras.mixed_precision.set_global_policy(old)


@pytest.mark.parametrize("steps", [0, 2])
@pytest.mark.parametrize("with_global", [False, True])
def test_mpnn_explicit_widths_match_lazy_build(steps, with_global):
    import torch

    cls = GraphNetMLP if with_global else GraphNetMPNN_MLP
    opts = dict(
        units=8,
        core_steps=steps,
        recurrent=True,
        core_size=5,
        core_units=7,
        gi_units=6,
        edge_output_size=4,
        node_output_size=2,
    )
    sizes = dict(node_input_size=3, edge_input_size=2)
    data = graph(7)
    data["edges"] = torch.randn(7, 2)
    if with_global:
        sizes["global_input_size"] = 4
        opts["global_output_size"] = 1
        data.update(
            global_attr=torch.randn(1, 4),
            global_reps_for_nodes=torch.zeros(7, dtype=torch.long),
            global_reps_for_edges=torch.zeros(7, dtype=torch.long),
        )
    built = cls(**opts, **sizes)
    lazy = cls(**opts)
    expected = lazy(data)
    assert len(built.trainable_variables) == len(lazy.trainable_variables) > 0
    assert len(list(built.parameters())) == len(lazy.trainable_variables)
    built.set_weights(lazy.get_weights())
    torch.testing.assert_close(built(data), expected)


@pytest.mark.parametrize("objective", ["nodes", "edges"])
def test_partial_loss_preserves_unused_core_weights(monkeypatch, objective):
    import torch

    original = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda fn, **kw: original(fn, backend="aot_eager", **kw)
    )
    data = graph(7)
    data.update(
        edges=torch.randn(7, 2),
        global_attr=torch.randn(2, 3),
        global_reps_for_nodes=torch.zeros(7, dtype=torch.long),
        global_reps_for_edges=torch.zeros(7, dtype=torch.long),
    )
    model = GraphNetMLP(units=4, core_steps=2, recurrent=False, jit_compile=True)
    first = model(data)
    opt = torch.optim.Adam(model.parameters())
    # Populate momentum so zero gradients would actually change the weights.
    sum(first[k].sum() for k in ("nodes", "edges", "global_attr")).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    last = model.g_core_determ[-1]
    unused = list(last.global_function.weights)
    if objective == "edges":
        unused.extend(last.node_function.weights)
    before = [v.value.detach().clone() for v in unused]
    model(data)[objective].sum().backward()
    assert all(v.value.grad is None for v in unused)
    opt.step()
    for v, old in zip(unused, before):
        torch.testing.assert_close(v.value, old, atol=0, rtol=0)


@pytest.mark.parametrize(
    "cls", [SparseGCNConv, SparseGCN, GCNv2, GraphNetMLP, GraphNetMPNN_MLP]
)
def test_public_layer_jit(cls, captures):
    import torch

    if cls is GCNv2:
        layer = cls(8, 3, num_layers=2, batchnorm=False, jit_compile=True)
    elif cls in (SparseGCN, SparseGCNConv):
        layer = cls(8, batchnorm=False, jit_compile=True)
    else:
        layer = cls(units=8, recurrent=True, core_steps=2, jit_compile=True)

    def inputs(n):
        data = graph(n)
        if cls in (GraphNetMLP, GraphNetMPNN_MLP):
            data["edges"] = torch.randn(n, 2)
        if cls is GraphNetMLP:
            data.update(
                global_attr=torch.randn(2, 4),
                global_reps_for_edges=torch.arange(n) % 2,
                global_reps_for_nodes=torch.arange(n) % 2,
                n_graphs=torch.tensor(2),
            )
        return data

    first = inputs(7)
    layer(first)
    assert not captures
    parameters = tuple(layer.parameters())
    seen = []
    handle = layer.register_forward_hook(lambda *args: seen.append(True))
    try:
        for data in (first, inputs(11)):
            layer.jit_compile = False
            expected = layer(data)["nodes"]
            layer.jit_compile = True
            actual = layer(data)["nodes"]
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), parameters, allow_unused=True),
                torch.autograd.grad(expected.sum(), parameters, allow_unused=True),
            )
    finally:
        handle.remove()
    assert len(seen) == 4 and captures
    assert all(a is b for a, b in zip(parameters, layer.parameters()))


@pytest.mark.parametrize("trainer_jit", [False, True])
def test_fit_predict_and_reload(captures, tmp_path, trainer_jit):
    features = {
        "nodes": keras.Input((3,), name="nodes"),
        "senders": keras.Input((), dtype="int64", name="senders"),
        "receivers": keras.Input((), dtype="int64", name="receivers"),
    }
    layer = SparseGCN([8, 2], batchnorm=False, jit_compile=True)
    model = keras.Model(features, layer(features)["nodes"])
    model.compile(optimizer="adam", loss="mse", jit_compile=trainer_jit)
    x = {key: val.numpy() for key, val in graph(12).items()}
    y = np.ones((12, 2), dtype="float32")
    before = model.predict(x, verbose=0)
    epochs = []
    callback = keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs: epochs.append(epoch)
    )
    model.fit(
        x, y, batch_size=12, shuffle=False, epochs=2, callbacks=[callback], verbose=0
    )
    assert epochs == [0, 1] and captures
    assert np.isfinite(model.evaluate(x, y, verbose=0))
    after = model.predict(x, verbose=0)
    assert not np.allclose(before, after)
    path = tmp_path / "model.keras"
    model.save(path)
    restored = keras.models.load_model(path, custom_objects={"SparseGCN": SparseGCN})
    assert restored.get_layer(layer.name).jit_compile
    np.testing.assert_allclose(restored.predict(x, verbose=0), after, atol=1e-5)
