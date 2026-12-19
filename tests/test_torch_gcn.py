"""Check the native path against the portable GCN with identical weights."""

import keras
import pytest

from tf_gnns.models.gcn import SparseGCN, SparseGCNConv

pytestmark = pytest.mark.skipif(keras.backend.backend() != "torch", reason="Torch only")


@pytest.mark.parametrize("policy", ["mixed_float16", "mixed_bfloat16"])
@pytest.mark.parametrize("weighted", [False, True])
def test_hub_mixed_precision_and_empty_degree(policy, weighted):
    import torch

    # Repeated endpoint sums hit the unit increment limit in both low-precision
    # formats. The second receiver is isolated, and sender 1 has only its loop.
    e = 8192
    layer = SparseGCNConv(
        1, dtype=policy, use_bias=False, batchnorm=False, use_root_transform=False
    )
    g = dict(
        nodes=torch.ones(2, 1, requires_grad=True),
        senders=torch.ones(e, dtype=torch.long),
        receivers=torch.zeros(e, dtype=torch.long),
    )
    if weighted:
        g["edge_weights"] = torch.ones(e, requires_grad=True)
    layer(g)
    layer.kernel.assign([[1.0]])
    result = layer(g)["nodes"]
    assert result.dtype == getattr(torch, policy.removeprefix("mixed_"))
    expected = e / (e + 1) ** 0.5
    assert result[0].item() == pytest.approx(expected + 1 / (e + 1), rel=0.004)
    result.sum().backward()
    assert g["nodes"].grad[1].item() == pytest.approx(expected + 1, rel=0.004)
    if weighted:
        assert torch.isfinite(g["edge_weights"].grad).all()
    layer.add_self_loops = False
    g["edge_weights"] = torch.zeros(e)
    torch.testing.assert_close(layer(g)["nodes"], torch.zeros_like(result))


@pytest.mark.parametrize("frozen", [False, True])
def test_stack_training_matches_keras_batchnorm_and_dropout(frozen):
    import torch

    fast, reference = [
        SparseGCN([8, 4], batchnorm=True, dropout_rate=0.25) for _ in range(2)
    ]

    def graph(n):
        return dict(
            nodes=torch.randn(n, 4, requires_grad=True),
            senders=torch.arange(n),
            receivers=torch.arange(n).roll(1),
        )

    for model in (fast, reference):
        model(graph(7), training=False)
        for layer in model.convs:
            layer.bn.trainable = not frozen
    reference.set_weights(fast.get_weights())
    for n in (13, 5, 1):
        data = graph(n)
        torch.manual_seed(n)
        actual = fast(data, training=True)["nodes"]
        torch.manual_seed(n)
        hidden = reference.convs[0](data, training=True)
        hidden["nodes"] = reference.dropout(hidden["nodes"], training=True)
        expected = reference.convs[1](hidden, training=True)["nodes"]
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        upstream = torch.randn_like(actual)

        def grads(output, model):
            return torch.autograd.grad(
                output,
                [data["nodes"], *(v.value for v in model.trainable_variables)],
                upstream,
            )

        torch.testing.assert_close(
            grads(actual, fast), grads(expected, reference), atol=2e-4, rtol=2e-4
        )
        for a, b in zip(fast.convs, reference.convs):
            torch.testing.assert_close(a.bn.moving_mean.value, b.bn.moving_mean.value)
            torch.testing.assert_close(
                a.bn.moving_variance.value, b.bn.moving_variance.value
            )
    torch.testing.assert_close(
        fast(data, training=False)["nodes"], reference(data, training=False)["nodes"]
    )


@pytest.mark.parametrize("norm", ["batch", "layer", "none"])
def test_stack_inference_with_dropout_and_normalization(norm):
    import torch

    stack = SparseGCN(
        [8, 4], batchnorm=norm == "batch", layernorm=norm == "layer", dropout_rate=0.25
    )
    graph = {
        "nodes": torch.randn(17, 4),
        "senders": torch.arange(17),
        "receivers": torch.arange(17).roll(1),
    }
    # Exercise running moments and learned affine parameters, not just defaults.
    stack(graph, training=True)
    for conv in stack.convs:
        normalization = conv.bn if conv.bn is not None else conv.ln
        if normalization is not None:
            normalization.gamma.assign(torch.rand(conv.units))
            normalization.beta.assign(torch.rand(conv.units))
    actual = stack(graph, training=False)["nodes"]
    expected = graph
    for conv in stack.convs:
        expected = conv(expected, training=False)
    torch.testing.assert_close(actual, expected["nodes"])
    parameters = tuple(stack.trainable_variables)
    inputs = [v.value for v in parameters]
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected["nodes"].sum(), inputs),
        atol=2e-5,
        rtol=2e-4,
    )


@pytest.mark.parametrize("root", [False, True])
def test_stack_recomputes_topology_and_edge_gradients(root):
    import torch

    stack = SparseGCN([7, 3], batchnorm=False, use_root_transform=root)
    for n in (5, 8, 5):
        graph = {
            "nodes": torch.randn(n, 4, requires_grad=True),
            "senders": torch.arange(n),
            "receivers": torch.randperm(n),
            "edge_weights": torch.rand(n, requires_grad=True),
        }
        actual = stack(graph)["nodes"]
        expected = graph
        for conv in stack.convs:
            assert (conv.root_kernel is not None) == root
            expected = conv(expected)
        torch.testing.assert_close(actual, expected["nodes"])
        inputs = [graph["edge_weights"], graph["nodes"], *stack.parameters()]
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs),
            torch.autograd.grad(expected["nodes"].sum(), inputs),
        )


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_gcn_gradients_and_diagonal(monkeypatch, normalize, loops, weighted):
    import torch

    from tf_gnns import _primitives

    # Includes an existing diagonal edge, a duplicate edge and an isolated node.
    graph = {
        "nodes": torch.randn(4, 3, requires_grad=True),
        "senders": torch.tensor([0, 1, 1, 2, 1], dtype=torch.int32),
        "receivers": torch.tensor([1, 1, 2, 0, 2], dtype=torch.int32),
    }
    inputs = [graph["nodes"]]
    if weighted:
        graph["edge_weights"] = torch.tensor(
            [1.0, 2.0, 0.5, 1.0, 3.0], requires_grad=True
        )
        inputs.append(graph["edge_weights"])
    layer = SparseGCNConv(5, batchnorm=False, normalize=normalize, add_self_loops=loops)
    actual = layer(graph)["nodes"]
    inputs.extend(v.value for v in layer.trainable_variables)
    monkeypatch.setattr(_primitives, "native", lambda x: False)
    expected = layer(graph)["nodes"]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )


@pytest.mark.parametrize("policy", ["mixed_float16", "mixed_bfloat16"])
def test_local_mixed_precision_policy_on_stacks(policy):
    import torch

    from tf_gnns.models.gcn import GCNv2

    expected_dtype = getattr(torch, policy.removeprefix("mixed_"))
    g = dict(
        nodes=torch.randn(6, 3),
        senders=torch.arange(6),
        receivers=torch.arange(6).roll(1),
    )
    for layer in (
        SparseGCN(
            [8, 4],
            batchnorm=False,
            residual=True,
            residual_projection=True,
            dtype=policy,
        ),
        GCNv2(8, 4, num_layers=2, batchnorm=False, dtype=policy),
    ):
        first = layer(g, training=True)["nodes"]
        second = layer(g, training=True)["nodes"]
        assert first.dtype == expected_dtype
        assert second.dtype == expected_dtype
        assert torch.isfinite(second).all()


def test_primitives_dense_and_normalize_guards():
    import torch

    from tf_gnns import _primitives as prim

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dense_3d = keras.layers.Dense(4, use_bias=True)
    x3 = torch.randn(2, 5, 3, device=device)
    dense_3d(x3)
    torch.testing.assert_close(prim.dense(dense_3d, x3), dense_3d(x3))

    dense_reg = keras.layers.Dense(4, activity_regularizer=keras.regularizers.L2(0.1))
    x2 = torch.randn(5, 3, device=device)
    dense_reg(x2)
    dense_reg._losses.clear()
    prim.dense(dense_reg, x2)
    assert len(dense_reg.losses) == 1

    for center, scale in ((False, True), (True, False), (False, False)):
        bn_fast = keras.layers.BatchNormalization(center=center, scale=scale)
        bn_ref = keras.layers.BatchNormalization(center=center, scale=scale)
        x = torch.randn(12, 4, device=device)
        bn_fast(x, training=False)
        bn_ref(x, training=False)
        bn_ref.set_weights(bn_fast.get_weights())
        for training in (True, False):
            torch.testing.assert_close(
                prim.normalize(bn_fast, x, training=training),
                bn_ref(x, training=training),
                atol=1e-5,
                rtol=1e-5,
            )

    bn_3d = keras.layers.BatchNormalization()
    x3_bn = torch.randn(4, 5, 3, device=device)
    bn_3d(x3_bn, training=False)
    torch.testing.assert_close(
        prim.normalize(bn_3d, x3_bn, training=False),
        bn_3d(x3_bn, training=False),
        atol=1e-5,
        rtol=1e-5,
    )

    # Large-mean, small-variance input must not yield negative variance / NaN.
    bn_stable = keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
    x_shifted = 1e5 + torch.randn(32, 4, device=device, dtype=torch.float32)
    bn_stable(x_shifted, training=False)
    y_stable = prim.normalize(bn_stable, x_shifted, training=True)
    assert torch.isfinite(y_stable).all()
    assert (bn_stable.moving_variance.value > 0).all()

    for kwargs in (
        dict(center=False),
        dict(scale=False),
        dict(center=False, scale=False),
    ):
        ln = keras.layers.LayerNormalization(**kwargs)
        x = torch.randn(8, 4, device=device)
        ln(x)
        torch.testing.assert_close(
            prim.normalize(ln, x, training=False), ln(x), atol=1e-5, rtol=1e-5
        )


def test_gcn_device_alignment_on_cuda():
    import torch

    from tf_gnns.models.gcn import GCNv2

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cpu_graph = dict(
        nodes=torch.randn(6, 4),
        senders=torch.arange(6),
        receivers=torch.arange(6).roll(1),
    )
    for layer in (
        SparseGCNConv(4, batchnorm=False),
        SparseGCN([4, 4], batchnorm=False, residual=True),
        GCNv2(4, 3, num_layers=2, batchnorm=False, residual=True),
    ):
        out = layer(cpu_graph)["nodes"]
        assert out.device.type == "cuda"
        assert torch.isfinite(out).all()

    stack = SparseGCN([4, 4], batchnorm=False)
    cuda_graph = {k: v.cuda() for k, v in cpu_graph.items()}
    stack(cuda_graph)
    mixed_graph = dict(
        nodes=cuda_graph["nodes"],
        senders=cpu_graph["senders"],
        receivers=cpu_graph["receivers"],
    )
    out_mixed = stack(mixed_graph)["nodes"]
    assert out_mixed.device.type == "cuda"
    torch.testing.assert_close(out_mixed, stack(cuda_graph)["nodes"])
