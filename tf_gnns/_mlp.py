"""Evaluate the ordered layers of make_mlp via shared primitives when eligible."""

import keras
from . import _primitives as prim
from . import backend_ops


def dense_call(model):
    # Only called by our factory: arbitrary Functional graphs cannot be
    # reconstructed from the list of layers. Keep Keras as the weight owner.
    fields = tuple((t.name, t.shape[-1]) for t in model.inputs)
    layers = tuple(model.layers)
    dense = tuple(layer for layer in layers if type(layer) is keras.layers.Dense)
    norm = layers[-1] if type(layers[-1]) is keras.layers.LayerNormalization else None
    if not dense:
        return None
    dtype = dense[0].compute_dtype
    if any(
        layer.compute_dtype != dtype
        or layer.activation
        not in (
            keras.activations.linear,
            keras.activations.relu,
            keras.activations.tanh,
        )
        for layer in dense
    ):
        return None

    def evaluate(inputs):
        tensors = []
        for key, width in fields:
            x = inputs.get(key)
            if not (
                prim.can_inline(x, dtype)
                and x.ndim == 2
                and x.shape[1] == width
                and getattr(x, "_keras_mask", None) is None
            ):
                return None
            tensors.append(x)
        for layer in (model, *layers):
            if prim.has_hooks(layer):
                return None
        x = tensors[0] if len(tensors) == 1 else backend_ops.concat(tensors, axis=1)
        for layer in dense:
            if (
                getattr(layer, "activity_regularizer", None) is not None
                or getattr(layer, "quantization_mode", None) is not None
                or getattr(layer, "lora_enabled", False)
            ):
                return None
            weight = prim.kernel_variable(layer).value
            if not prim.compatible(x, weight):
                return None
            bias = layer.bias
            if bias is not None and not prim.compatible(x, bias.value):
                return None
            if layer.activation not in (
                keras.activations.linear,
                keras.activations.relu,
                keras.activations.tanh,
            ):
                return None
            x = prim.activation(
                layer.activation, prim.linear_values(x, weight, bias)
            )
        if norm is not None:
            x = prim.normalize(norm, x, training=False)
        return x

    return evaluate
