"""Check the native path against the portable GCN with identical weights."""

import keras
import pytest

from tf_gnns.models.gcn import SparseGCNConv

pytestmark = pytest.mark.skipif(keras.backend.backend() != "torch", reason="Torch only")


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("loops", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_gcn_gradients_and_diagonal(monkeypatch, normalize, loops, weighted):
    import torch

    from tf_gnns.models import _torch_gcn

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
    monkeypatch.setattr(_torch_gcn, "project_graph", lambda layer, graph: None)
    expected = layer(graph)["nodes"]
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
    )
