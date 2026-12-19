"""Optional compilation inside the ordinary Keras layer lifecycle."""

from functools import wraps

import keras


def split_output_step(layer):
    """Avoid materializing gradients for unused independent output heads."""
    if not layer.jit_compile or keras.backend.backend() != "torch":
        return False
    import torch

    return torch.is_grad_enabled()


def compile_graph_call(call):
    """Keep build, symbolic shape inference and outer Keras hooks eager."""
    if keras.backend.backend() != "torch":
        return call

    import torch

    @wraps(call)
    def dispatch(self, *args, **kwargs):
        if not self.jit_compile or torch.compiler.is_compiling():
            return call(self, *args, **kwargs)
        graph = args[0] if args else kwargs.get("d", kwargs.get("g_"))
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        if not isinstance(nodes, torch.Tensor) or nodes.is_meta or not self.built:
            return call(self, *args, **kwargs)

        compiled = getattr(self, "_compiled_graph_call", None)
        if compiled is None:
            # Finish lazy child builds before Dynamo sees any parameters. Cache
            # an unbound function, never a second Module or copies of variables.
            result = call(self, *args, **kwargs)
            self._compiled_graph_call = torch.compile(call, dynamic=True)
            return result
        return compiled(self, *args, **kwargs)

    return dispatch
