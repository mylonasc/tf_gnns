import numpy as np
import pytest
import keras

from tf_gnns import GraphNet, make_mlp_graphnet_functions
from tf_gnns import backend_ops
from tf_gnns.tfgnns_datastructures import GraphTuple


pytestmark = pytest.mark.skipif(
    keras.backend.backend() != "torch",
    reason="Torch-backend runtime checks only",
)


def _to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach()
    return keras.ops.convert_to_numpy(x)


def _make_td(with_global=True):
    nodes = keras.ops.convert_to_tensor(
        [[1.0, 0.5], [2.0, -1.0], [0.0, 3.0], [4.0, 2.0]], dtype="float32"
    )
    edges = keras.ops.convert_to_tensor(
        [[0.2, 0.7], [1.0, -1.0], [3.0, 1.0], [-0.5, 2.5]], dtype="float32"
    )
    senders = keras.ops.convert_to_tensor([0, 1, 2, 3], dtype="int32")
    receivers = keras.ops.convert_to_tensor([1, 1, 3, 2], dtype="int32")
    n_nodes = [2, 2]
    n_edges = [2, 2]
    global_attr = None
    if with_global:
        global_attr = keras.ops.convert_to_tensor([[1.0, -1.0], [0.5, 2.0]], dtype="float32")

    gt = GraphTuple(
        nodes=nodes,
        edges=edges,
        senders=senders,
        receivers=receivers,
        n_nodes=n_nodes,
        n_edges=n_edges,
        global_attr=global_attr,
    )
    return gt.to_tensor_dict(), gt


def test_torch_backend_graphtuple_to_tensor_dict_is_backend_tensors():
    td, _ = _make_td(with_global=True)
    for key, value in td.items():
        if value is None:
            continue
        assert backend_ops.is_tensor(value), f"{key} is not a backend tensor"


def test_custom_cell_matches_keras_functional_layers(monkeypatch):
    import torch

    from tf_gnns.models.graphnet import GNCellMLP

    data, _ = _make_td(with_global=False)
    data.pop("global_attr", None)
    cell = GNCellMLP(8, core_size=8, activation="tanh", layernorm_last_layer=True)
    actual = cell(data)["nodes"]
    for fn in (cell.gn_core.edge_function, cell.gn_core.node_function):
        monkeypatch.setattr(fn, "_tfgnns_dense_call", None)
    expected = cell(data)["nodes"]
    params = tuple(cell.parameters())
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(
        torch.autograd.grad(actual, params, upstream),
        torch.autograd.grad(expected, params, upstream),
        atol=2e-4, rtol=2e-4,
    )


@pytest.mark.parametrize("with_global", [False, True])
def test_core_aggregation_is_used_even_with_isolated_nodes(with_global):
    import torch

    from tf_gnns.models.graphnet import GraphNetMLP, GraphNetMPNN_MLP

    td, _ = _make_td(with_global=with_global)
    cls = GraphNetMLP if with_global else GraphNetMPNN_MLP
    model = cls(units=8, aggregation_function="mean_max_min_sum")
    out = model(td)
    assert torch.isfinite(out["nodes"]).all()
    core = model.g_core_determ[0]
    pooled = core.edge_aggregation_function_seg(td["edges"], td["receivers"], 4)
    assert pooled.shape == (4, 8)
    torch.testing.assert_close(pooled[0], torch.zeros_like(pooled[0]))


def test_independent_global_reducers_match_graph_tuple_and_dict():
    import torch

    from tf_gnns.graphnet_utils import make_full_graphnet_functions

    td, gt = _make_td(with_global=True)
    net = GraphNet(**make_full_graphnet_functions(
        8, 2, aggregation_function="mean", node_to_global_aggr_fn="mean_max",
        edge_to_global_aggr_fn="mean_max_min_sum",
    ))
    widths = {x.name: x.shape[-1] for x in net.global_function.inputs}
    assert widths["node_state_agg"] == 4
    assert widths["edge_state_agg"] == 8
    actual = net.eval_tensor_dict(td)["global_attr"]
    expected = net.graph_tuple_eval(gt).global_attr
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("recurrent", [False, True])
def test_mpnn_optimizer_sees_all_parameters(recurrent):
    import torch

    from tf_gnns.models.graphnet import GraphNetMPNN_MLP

    td, _ = _make_td(with_global=False)
    model = GraphNetMPNN_MLP(units=8, core_steps=2, recurrent=recurrent)
    out = model(td)
    assert {id(p) for p in model.parameters()} == {
        id(v.value) for v in model.trainable_variables
    }
    optimizer = torch.optim.Adam(model.parameters())
    (out["nodes"].sum() + out["edges"].sum()).backward()
    optimizer.step()
    for v in model.trainable_variables:
        assert v.value in optimizer.state, v.path


def test_factory_mlp_uses_live_parameters_and_honors_hooks():
    import torch

    td, _ = _make_td(with_global=False)
    gn = GraphNet(**make_mlp_graphnet_functions(
        8, node_input_size=2, edge_input_size=2, node_output_size=2, edge_output_size=2
    ))
    weights = [v.value for v in gn.weights]
    def evaluate():
        result = gn.eval_tensor_dict(td)["nodes"]
        return result, torch.autograd.grad(result.sum(), weights)

    initial, _ = evaluate()
    with torch.no_grad():
        gn.node_function.get_layer("dense_3").bias.value.add_(1)
    actual = evaluate()
    torch.testing.assert_close(actual[0], initial + 1)
    seen = []
    handles = [model.register_forward_hook(lambda *args: seen.append(True))
               for model in (gn.edge_function, gn.node_function)]
    try:
        expected = evaluate()
    finally:
        for handle in handles:
            handle.remove()
    assert len(seen) == 2
    torch.testing.assert_close(actual, expected)


def test_torch_backend_eval_tensor_dict_matches_graph_tuple_eval():
    td, gt = _make_td(with_global=True)
    gn_args = make_mlp_graphnet_functions(
        12,
        node_input_size=2,
        node_output_size=3,
        edge_input_size=2,
        edge_output_size=4,
        use_global_input=True,
        use_global_to_edge=True,
        use_global_to_node=True,
        create_global_function=True,
        global_input_size=2,
        global_output_size=5,
        graph_indep=False,
        aggregation_function="mean",
    )
    gn = GraphNet(**gn_args)

    out_td = gn.eval_tensor_dict(td.copy())
    out_gt = gn.graph_tuple_eval(gt.copy())

    np.testing.assert_allclose(_to_numpy(out_td["edges"]), _to_numpy(out_gt.edges), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(_to_numpy(out_td["nodes"]), _to_numpy(out_gt.nodes), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(
        _to_numpy(out_td["global_attr"]), _to_numpy(out_gt.global_attr), atol=1e-6, rtol=1e-6
    )


def test_factory_mlp_preserves_activity_regularizer():
    import torch

    from tf_gnns.graphnet_utils import _apply_update

    gn = GraphNet(
        **make_mlp_graphnet_functions(
            8,
            node_input_size=2,
            node_output_size=2,
            edge_input_size=2,
            edge_output_size=2,
        )
    )
    dense0 = next(
        layer for layer in gn.node_function.layers if type(layer) is keras.layers.Dense
    )
    dense0.activity_regularizer = keras.regularizers.L2(0.1)
    device = dense0.kernel.value.device
    dense0._losses.clear()
    _apply_update(
        gn.node_function,
        {
            "node_state": torch.randn(4, 2, device=device),
            "edge_state_agg": torch.randn(4, 2, device=device),
        },
    )
    assert len(gn.node_function.losses) == 1


def test_factory_dict_omits_default_edge_to_global_key():
    from tf_gnns.graphnet_utils import make_full_graphnet_functions

    default_fns = make_full_graphnet_functions(8, 2, aggregation_function="mean")
    assert "edge_to_global_aggregation_function" not in default_fns

    override_fns = make_full_graphnet_functions(
        8, 2, aggregation_function="mean", edge_to_global_aggr_fn="sum"
    )
    assert override_fns["edge_to_global_aggregation_function"] is not None


def test_cpu_model_graph_tuple_on_cuda_host():
    import torch

    from tf_gnns.graphnet_utils import make_full_graphnet_functions

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    gn = GraphNet(**make_full_graphnet_functions(8, 2, aggregation_function="mean"))
    for fn in (gn.edge_function, gn.node_function, gn.global_function):
        fn.to("cpu")
    gt = GraphTuple(
        nodes=torch.randn(4, 2, device="cpu"),
        edges=torch.randn(4, 2, device="cpu"),
        senders=torch.tensor([0, 1, 2, 3], device="cpu"),
        receivers=torch.tensor([1, 2, 3, 0], device="cpu"),
        n_nodes=[2, 2],
        n_edges=[2, 2],
        global_attr=torch.randn(2, 2, device="cpu"),
    )
    out = gn.graph_tuple_eval(gt)
    assert out.nodes.device.type == "cpu"
    assert out.global_attr.device.type == "cpu"
