"""Native evaluation of the simple concat/dense chains built by make_mlp."""

import keras
import torch


def dense_call(model):
    # Only called by our factory: arbitrary Functional graphs cannot be
    # reconstructed from the list of layers. Keep Keras as the weight owner.
    fields = tuple((t.name, t.shape[-1]) for t in model.inputs)
    layers = tuple(model.layers)
    dense = tuple(layer for layer in layers if type(layer) is keras.layers.Dense)
    if not dense or any(
        layer.compute_dtype != "float32"
        or layer.activation not in (keras.activations.linear, keras.activations.relu)
        for layer in dense
    ):
        return None

    def evaluate(inputs):
        tensors = []
        for key, width in fields:
            x = inputs.get(key)
            if not (
                isinstance(x, torch.Tensor)
                and x.ndim == 2
                and x.shape[1] == width
                and x.dtype == torch.float32
                and getattr(x, "_keras_mask", None) is None
            ):
                return None
            tensors.append(x)
        for layer in (model, *layers):
            if (
                layer._forward_hooks
                or layer._forward_pre_hooks
                or layer._backward_hooks
                or layer._backward_pre_hooks
            ):
                return None
        x = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=1)
        for layer in dense:
            if getattr(layer, "quantization_mode", None) is not None or getattr(
                layer, "lora_enabled", False
            ):
                return None
            kernel = layer.kernel.value
            if kernel.dtype != x.dtype or kernel.device != x.device:
                return None
            if layer.bias is None:
                x = x @ kernel
            else:
                x = torch.addmm(layer.bias.value, x, kernel)
            if layer.activation is keras.activations.relu:
                x = torch.relu(x)
            elif layer.activation is not keras.activations.linear:
                return None
        return x

    return evaluate
