"""Keras layer wrappers for common GraphNet model stacks."""

from tf_gnns.graphnet_utils import (
    make_full_graphnet_functions,
    make_mlp_graphnet_functions,
    make_mpnn_graphnet_noglobal_functions,
)
from tf_gnns.graphnet_utils import (
    make_graph_indep_graphnet_functions,
    make_graph_to_graph_and_global_functions,
)
from tf_gnns.graphnet_utils import GraphNet

from tf_gnns.lib.gt_ops import _assign_add_tensor_dict

import keras
from ._compile import compile_graph_call


def _scoped_functions(scope, factory, *args, **kwargs):
    """Keep same-named MLPs in separate encoder/core/decoder parameter paths."""
    with keras.name_scope(scope):
        return factory(*args, **kwargs)


def _process_stack(layer, graph):
    # AOTAutograd materializes zeros for unused outputs. A node-only objective
    # must not update the last global function (likewise an edge-only objective
    # and the last node function). Keep the final independent step outside the
    # compiled region during training. Shared weights already participate in
    # earlier steps, so recurrent stacks can compile the entire loop.
    steps = len(layer.g_core_determ)
    if not steps:
        return layer.g_enc_determ.eval_tensor_dict(graph)
    if layer.jit_compile and keras.backend.backend() == "torch":
        import torch

        if torch.is_grad_enabled() and (not layer._is_recurrent or steps == 1):
            graph = layer._process(graph, steps - 1)
            return _update_core(layer.g_core_determ[-1], graph, layer.is_residual)
    return layer._process(graph, steps)


def _update_core(core, graph, residual):
    updated = core.eval_tensor_dict(graph)
    if not residual:
        return updated
    result = dict(graph)
    keys = ("nodes", "edges")
    if core.global_function is not None:
        keys += ("global_attr",)
    for key in keys:
        if updated.get(key) is not None:
            result[key] = (
                updated[key] if graph.get(key) is None else graph[key] + updated[key]
            )
    return result


class GNCellMLP(keras.layers.Layer):
    """Single GraphNet processing block implemented with MLPs.

    This layer is close to `MLPGraphNetwork` from the `graph_nets` examples.
    """

    def __init__(
        self,
        gn_mlp_units,
        core_size=None,
        node_output_size=None,
        edge_output_size=None,
        global_output_size=None,
        aggregation_function="mean",
        *args,
        **kwargs,
    ):

        layer_constr_kwargs = {}
        make_mlp_kwarg_keys = [
            "layernorm_last_layer",
            "activate_last_layer",
            "activation",
        ]
        for k in make_mlp_kwarg_keys:
            if k in kwargs.keys():
                layer_constr_kwargs.update({k: kwargs[k]})
                kwargs.pop(k)
        self.layer_constr_kwargs = layer_constr_kwargs

        super(GNCellMLP, self).__init__(*args, **kwargs)

        self._gn_mlp_units = gn_mlp_units

        self.is_built = False
        self.aggregation_function = aggregation_function
        if node_output_size is None:
            node_output_size = core_size
        if edge_output_size is None:
            edge_output_size = core_size
        if global_output_size is None:
            global_output_size = core_size

        self.node_output_size = node_output_size
        self.edge_output_size = edge_output_size
        self.global_output_size = global_output_size

    def build(self, input_shape):
        if "global_attr" in input_shape:
            gnfns = make_full_graphnet_functions(
                self._gn_mlp_units,
                node_or_core_input_size=input_shape["nodes"][1],
                edge_input_size=input_shape["edges"][1],
                global_input_size=input_shape["global_attr"][1],
                node_or_core_output_size=self.node_output_size,
                edge_output_size=self.edge_output_size,
                global_output_size=self.global_output_size,
                aggregation_function=self.aggregation_function,
                **self.layer_constr_kwargs,
            )
        else:
            gnfns = make_mpnn_graphnet_noglobal_functions(
                self._gn_mlp_units,
                node_or_core_input_size=input_shape["nodes"][1],
                edge_input_size=input_shape["edges"][1],
                node_or_core_output_size=self.node_output_size,
                edge_output_size=self.edge_output_size,
                aggregation_function=self.aggregation_function,
                **self.layer_constr_kwargs,
            )

        self.gn_core = GraphNet(**gnfns)
        self.all_weights = self.gn_core.weights
        self.is_built = True

    def call(self, g_):
        """Run one GraphNet update step on a tensor dictionary."""
        return self.gn_core.eval_tensor_dict(g_)


class GraphNetMLP(keras.layers.Layer):
    """Encode-process-decode GraphNet model implemented with MLPs."""

    def __init__(
        self,
        units=32,
        core_units=None,
        core_size=None,
        gi_units=None,
        core_steps=1,
        edge_input_size=None,
        node_input_size=None,
        global_input_size=None,
        edge_output_size=None,
        node_output_size=None,
        global_output_size=None,
        recurrent=False,
        residual=True,
        aggregation_function="mean",
        *args,
        jit_compile=False,
        **kwargs,
    ):
        super(GraphNetMLP, self).__init__(*args, **kwargs)
        self.jit_compile = bool(jit_compile)

        self.aggregation_function = aggregation_function

        if core_units is None:
            core_units = units
        if gi_units is None:
            gi_units = units
        if core_size is None:
            core_size = units

        self.core_units = core_units
        self.gi_units = gi_units

        self.edge_output_size = edge_output_size
        self.node_output_size = node_output_size
        self.global_output_size = global_output_size
        self._is_recurrent = recurrent
        self.core = core_size
        self.is_built = False
        self.is_residual = residual
        self.core_steps = core_steps

        self.all_weights = []
        if edge_input_size is not None and node_input_size is not None:
            shapes = {"nodes": (None, node_input_size), "edges": (None, edge_input_size)}
            if global_input_size is not None:
                shapes["global_attr"] = (None, global_input_size)
            self.build(shapes)

    def build(self, d_shapes):
        node_input_size, edge_input_size = d_shapes["nodes"][-1], d_shapes["edges"][-1]
        if "global_attr" in d_shapes.keys():
            global_input_size = d_shapes["global_attr"][-1]
        else:
            global_input_size = None

        if self.edge_output_size is None:
            self.edge_output_size = edge_input_size
        if self.node_output_size is None:
            self.node_output_size = node_input_size
        if self.global_output_size is None:
            self.global_output_size = global_input_size

        if global_input_size is None:
            self.g_enc_determ = GraphNet(
                **_scoped_functions(
                    "encoder", make_graph_to_graph_and_global_functions,
                    self.gi_units,
                    node_or_core_input_size=node_input_size,
                    node_or_core_output_size=self.core,
                    global_output_size=self.core,
                    edge_input_size=edge_input_size,
                    edge_output_size=self.core,
                    aggregation_function=self.aggregation_function,
                )
            )
        else:
            self.g_enc_determ = GraphNet(
                **_scoped_functions(
                    "encoder", make_graph_indep_graphnet_functions,
                    self.gi_units,
                    node_or_core_input_size=node_input_size,
                    node_or_core_output_size=self.core,
                    edge_input_size=edge_input_size,
                    global_input_size=global_input_size,
                    global_output_size=self.core,
                    edge_output_size=self.core,
                )
            )
        g_core_determ_list = []
        for c_ in range(self.core_steps):
            if (c_ == 0) or ((not self._is_recurrent) and c_ > 0):
                g = GraphNet(
                    **_scoped_functions(
                        f"core_{c_}", make_full_graphnet_functions,
                        self.core_units, node_or_core_input_size=self.core,
                        aggregation_function=self.aggregation_function,
                    )
                )

            g_core_determ_list.append(
                g
            )  # if it is recurrent, it's multiple times the same network.

        self.g_dec_determ = GraphNet(
            **_scoped_functions(
                "decoder", make_graph_indep_graphnet_functions,
                self.core_units,
                node_or_core_input_size=self.core,
                node_or_core_output_size=self.node_output_size,
                edge_input_size=self.core,
                global_input_size=self.core,
                global_output_size=self.global_output_size,
                edge_output_size=self.edge_output_size,
                aggregation_function=self.aggregation_function,
            )
        )

        self.is_built = True

        if self._is_recurrent and g_core_determ_list:
            core_weights = g_core_determ_list[0].weights
        else:
            core_weights = []
            for w in g_core_determ_list:
                core_weights.extend(w.weights)

        self.all_weights.extend(
            [*self.g_enc_determ.weights, *core_weights, *self.g_dec_determ.weights]
        )
        self.g_core_determ = g_core_determ_list

    def _repr_html_(self):

        s = ""
        s += "<h> GN Deterministic path containing the following GNs (%s,%s): </h> " % (
            self.name,
            id(self),
        )
        if not self.is_built:
            s += "Layer not yet built."
            return s

        s += self.g_enc_determ._repr_html_()

        for g_ in self.g_core_determ:
            s += g_._repr_html_()

        s += self.g_dec_determ._repr_html_()
        return s

    def call(self, g_):
        """Evaluate the full encode-process-decode GraphNet pipeline."""
        # Keep independent output heads outside AOTAutograd: unused decoder
        # parameters must receive None, not materialized zero gradients.
        return self.g_dec_determ.eval_tensor_dict(_process_stack(self, g_))

    @compile_graph_call
    def _process(self, g_, steps):
        g_ = self.g_enc_determ.eval_tensor_dict(g_)
        for i in range(steps):
            g_ = _update_core(self.g_core_determ[i], g_, self.is_residual)
        return g_


class GraphIndep(keras.layers.Layer):
    """Graph-independent block with optional global input handling."""

    def __init__(
        self,
        units_out,
        gn_mlp_units=[],
        node_output_size=None,
        edge_output_size=None,
        global_output_size=None,
        activation="relu",
        *args,
        **kwargs,
    ):

        layer_constr_kwargs = {}
        make_mlp_kwarg_keys = [
            "layernorm_last_layer",
            "activate_last_layer",
            "activation",
        ]
        for k in make_mlp_kwarg_keys:
            if k in kwargs.keys():
                layer_constr_kwargs.update({k: kwargs[k]})
                kwargs.pop(k)
        super(GraphIndep, self).__init__(*args, **kwargs)
        self.layer_constr_kwargs = layer_constr_kwargs

        self.units = units_out
        self._gn_mlp_units = gn_mlp_units
        self.is_built = False
        if node_output_size is None:
            node_output_size = self.units
        if edge_output_size is None:
            edge_output_size = self.units
        if global_output_size is None:
            global_output_size = self.units

        self.node_output_size = node_output_size
        self.edge_output_size = edge_output_size
        self.global_output_size = global_output_size

    def _repr_html_(self):

        s = ""
        s += "<h> GraphIndep (%s,%s): </h> " % (self.name, id(self))
        try:
            s += self.gn_graph_indep._repr_html_()
        except AttributeError:
            s += "Not built!"
        return s

    def build(self, input_shape):
        if "global_attr" in input_shape:
            gnfns = make_graph_indep_graphnet_functions(
                self._gn_mlp_units,
                node_or_core_input_size=input_shape["nodes"][1],
                edge_input_size=input_shape["edges"][1],
                global_input_size=input_shape["global_attr"][1],
                node_or_core_output_size=self.node_output_size,
                edge_output_size=self.edge_output_size,
                global_output_size=self.global_output_size,
                **self.layer_constr_kwargs,
            )
        else:
            gnfns = make_graph_indep_graphnet_functions(
                self._gn_mlp_units,
                node_or_core_input_size=input_shape["nodes"][1],
                edge_input_size=input_shape["edges"][1],
                node_or_core_output_size=self.node_output_size,
                edge_output_size=self.edge_output_size,
                global_output_size=self.global_output_size,
                use_global_input=False,
                create_global_function=False,
                **self.layer_constr_kwargs,
            )

        self.gn_graph_indep = GraphNet(**gnfns)
        self.all_weights = self.gn_graph_indep.weights
        self.is_built = True

    def call(self, g_):
        """Apply graph-independent transforms to nodes/edges/globals."""
        return self.gn_graph_indep.eval_tensor_dict(g_)


class GraphNetMPNN_MLP(keras.layers.Layer):
    """MLP-based MPNN without graph-level global state updates."""

    def __init__(
        self,
        units=32,
        core_units=None,
        core_size=None,
        gi_units=None,
        core_steps=1,
        edge_input_size=None,
        node_input_size=None,
        edge_output_size=None,
        node_output_size=None,
        recurrent=False,
        residual=True,
        aggregation_function="mean",
        *args,
        jit_compile=False,
        **kwargs,
    ):
        super(GraphNetMPNN_MLP, self).__init__(*args, **kwargs)
        self.jit_compile = bool(jit_compile)
        """Initialize the no-global encode-process-decode MPNN layer.

        Args:
            units: Base hidden size for default sub-networks.
            core_units: Hidden units used by core message-passing blocks.
            core_size: Latent state size in the process stack.
            gi_units: Hidden units used by the encoder stack.
            core_steps: Number of process steps.
            edge_input_size: Optional known edge input size.
            node_input_size: Optional known node input size.
            edge_output_size: Optional edge output size.
            node_output_size: Optional node output size.
            recurrent: Reuse one process block across all `core_steps`.
            residual: Add residual updates at each process step.
            aggregation_function: Edge aggregation mode.
            *args: Forwarded to `keras.layers.Layer`.
            **kwargs: Forwarded to `keras.layers.Layer`.
        """

        self.aggregation_function = aggregation_function

        if core_units is None:
            core_units = units
        if gi_units is None:
            gi_units = units
        if core_size is None:
            core_size = units

        self.core_units = core_units
        self.gi_units = gi_units

        self.edge_output_size = edge_output_size
        self.node_output_size = node_output_size
        self._is_recurrent = recurrent
        self.core = core_size
        self.is_built = False
        self.is_residual = residual
        self.core_steps = core_steps

        self.all_weights = []
        if edge_input_size is not None and node_input_size is not None:
            self.build({"nodes": (None, node_input_size), "edges": (None, edge_input_size)})

    def build(self, d_shapes):
        """Build encoder, processor, and decoder GraphNet modules."""
        node_input_size, edge_input_size = d_shapes["nodes"][-1], d_shapes["edges"][-1]
        if self.edge_output_size is None:
            self.edge_output_size = edge_input_size
        if self.node_output_size is None:
            self.node_output_size = node_input_size
        self.g_enc_determ = GraphNet(
            **_scoped_functions(
                "encoder", make_graph_indep_graphnet_functions,
                self.gi_units,
                node_or_core_input_size=node_input_size,
                node_or_core_output_size=self.core,
                edge_input_size=edge_input_size,
                global_output_size=self.core,
                edge_output_size=self.core,
                use_global_input=False,
                create_global_function=False,
            )
        )
        g_core_determ_list = []
        core_params = {
            "aggregation_function": self.aggregation_function,
            "node_input_size": self.core,
            "node_output_size": self.core,
            "use_global_to_edge": False,
            "use_global_to_node": False,
            "use_global_input": False,
            "edge_input_size": self.core,
            "edge_output_size": self.core,
            "create_global_function": False,
            "global_input_size": None,
            "global_output_size": None,
            "graph_indep": False,
        }
        for c_ in range(self.core_steps):
            if (c_ == 0) or ((not self._is_recurrent) and c_ > 0):
                g = GraphNet(**_scoped_functions(
                    f"core_{c_}", make_mlp_graphnet_functions, self.core_units, **core_params
                ))

            g_core_determ_list.append(
                g
            )  # if it is recurrent, it's multiple times the same network.

        self.g_dec_determ = GraphNet(
            **_scoped_functions(
                "decoder", make_graph_indep_graphnet_functions,
                self.core_units,
                node_or_core_input_size=self.core,
                node_or_core_output_size=self.node_output_size,
                edge_input_size=self.core,
                global_input_size=self.core,
                edge_output_size=self.edge_output_size,
                aggregation_function=self.aggregation_function,
                use_global_input=False,
                create_global_function=False,
            )
        )
        self.is_built = True
        if self._is_recurrent and g_core_determ_list:
            core_weights = g_core_determ_list[0].weights
        else:
            core_weights = []
            for w in g_core_determ_list:
                core_weights.extend(w.weights)
        self.all_weights.extend(
            [*self.g_enc_determ.weights, *core_weights, *self.g_dec_determ.weights]
        )
        self.g_core_determ = g_core_determ_list

    def _repr_html_(self):
        s = ""
        s += "<h> GN Deterministic path containing the following GNs (%s,%s): </h> " % (
            self.name,
            id(self),
        )
        if not self.is_built:
            s += "Layer not yet built."
            return s
        s += self.g_enc_determ._repr_html_()
        for g_ in self.g_core_determ:
            s += g_._repr_html_()
        s += self.g_dec_determ._repr_html_()
        return s

    def call(self, g_):
        """Run the MPNN-style no-global encode-process-decode stack."""
        return self.g_dec_determ.eval_tensor_dict(_process_stack(self, g_))

    @compile_graph_call
    def _process(self, g_, steps):
        g_ = self.g_enc_determ.eval_tensor_dict(g_)
        for i in range(steps):
            g_ = _update_core(self.g_core_determ[i], g_, self.is_residual)
        return g_
