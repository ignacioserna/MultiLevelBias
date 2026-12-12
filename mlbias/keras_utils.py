"""Helpers to read embeddings, activations and parameters from Keras models."""

import numpy as np
import tensorflow as tf

from .activationbias import lambda_from_feature_maps


def _as_float(batch):
    """uint8 images are scaled to [0, 1]; anything else is cast to float32."""
    batch = np.asarray(batch)
    if batch.dtype == np.uint8:
        return batch.astype(np.float32) / 255.0
    return batch.astype(np.float32, copy=False)


def _batches(x, batch_size):
    for start in range(0, len(x), batch_size):
        yield _as_float(x[start:start + batch_size])


# ---------------------------------------------------------------------------
# Level 2: latent space
# ---------------------------------------------------------------------------

def embedding_layer_output(model):
    """Output tensor of the last layer before the classification layer.

    The classification layer is the last ``Dense`` layer of the model and the
    latent space is its input (at inference time ``Dropout`` is the identity).
    For the models of the paper this is the 64-d (colored MNIST) or 128-d
    (tiny face model) dense layer, and the 256-d global average pooling of the
    ResNet.
    """
    dense = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
    if not dense:
        raise ValueError("the model has no Dense classification layer; pass `layer` explicitly")
    return dense[-1].input


def embedding_model(model, layer=None):
    """Sub-model that outputs the latent representation analysed by SpaceBias.

    Args:
        model: Keras model.
        layer: optional layer name or layer object to use instead of the
            default (the layer before the classification layer).
    """
    if layer is None:
        output = embedding_layer_output(model)
    elif isinstance(layer, str):
        output = model.get_layer(layer).output
    else:
        output = layer.output
    return tf.keras.Model(model.inputs, output)


def get_embeddings(model, x, layer=None, batch_size=256):
    """Latent representations of the images ``x``, flattened to ``(n, dim)``."""
    sub = embedding_model(model, layer)
    out = [np.asarray(sub.predict_on_batch(b)).reshape(len(b), -1) for b in _batches(x, batch_size)]
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# Level 3: activations
# ---------------------------------------------------------------------------

def activation_layers(model):
    """Layers whose outputs are the post-activation feature maps.

    If the model has ``Activation`` layers producing feature maps (e.g. the
    ResNet: 22 ReLU layers) those are returned; otherwise the ``Conv2D`` layers
    with a non-linear activation (e.g. the colored-MNIST and tiny face models).
    Layers are returned in network order.
    """
    acts = [layer for layer in model.layers
            if isinstance(layer, tf.keras.layers.Activation) and len(layer.output.shape) == 4]
    if acts:
        return acts
    return [layer for layer in model.layers
            if layer.__class__.__name__ == "Conv2D"
            and getattr(layer.activation, "__name__", "linear") != "linear"]


def activation_probe(model, layer_list=None):
    """Sub-model returning the feature maps of several layers at once."""
    layer_list = activation_layers(model) if layer_list is None else layer_list
    layer_list = [model.get_layer(item) if isinstance(item, str) else item for item in layer_list]
    return tf.keras.Model(model.inputs, [layer.output for layer in layer_list]), layer_list


def activation_lambdas(model, x, layer_list=None, batch_size=64):
    """Activation lambda (Eqs. 7-8) of every image at every analysed layer.

    Args:
        model: Keras model.
        x: images (uint8 are scaled to [0, 1]).
        layer_list: layers or layer names; default :func:`activation_layers`.
        batch_size: images per forward pass.

    Returns:
        ``{layer name: lambdas (n,)}`` in network order.
    """
    probe, layer_list = activation_probe(model, layer_list)
    out = {layer.name: [] for layer in layer_list}
    for batch in _batches(x, batch_size):
        maps = probe.predict_on_batch(batch)
        if not isinstance(maps, (list, tuple)):
            maps = [maps]
        for layer, fm in zip(layer_list, maps):
            out[layer.name].append(lambda_from_feature_maps(fm))
    return {name: np.concatenate(v) for name, v in out.items()}


def embeddings_and_lambdas(model, x, layer_list=None, batch_size=256):
    """Latent representations and last-layer lambdas in a single forward pass.

    Returns:
        ``(embeddings (n, dim), {layer name: lambdas (n,)})``.
    """
    layer_list = activation_layers(model) if layer_list is None else layer_list
    layer_list = [model.get_layer(item) if isinstance(item, str) else item for item in layer_list]
    probe = tf.keras.Model(model.inputs,
                           [embedding_layer_output(model)] + [layer.output for layer in layer_list])
    emb, lam = [], {layer.name: [] for layer in layer_list}
    for batch in _batches(x, batch_size):
        outs = probe.predict_on_batch(batch)
        if not isinstance(outs, (list, tuple)):
            outs = [outs]
        emb.append(np.asarray(outs[0]).reshape(len(batch), -1))
        for layer, fm in zip(layer_list, outs[1:]):
            lam[layer.name].append(lambda_from_feature_maps(fm))
    return np.concatenate(emb), {k: np.concatenate(v) for k, v in lam.items()}


# ---------------------------------------------------------------------------
# Level 4: parameters
# ---------------------------------------------------------------------------

def conv_layer_parameters(model):
    """Inputs of the WeightBias detector: ``[kernel_1, bias_1, kernel_2, bias_2, ...]``.

    One kernel (and bias, when the layer has one) per ``Conv2D`` layer, in
    network order.
    """
    params = []
    for layer in model.layers:
        if layer.__class__.__name__ == "Conv2D":
            params.extend(layer.get_weights())
    return params


def conv_parameter_positions(model):
    """Indices, within ``model.get_weights()``, of the tensors returned by
    :func:`conv_layer_parameters`. Used to slice population matrices."""
    positions, pos = [], 0
    for layer in model.layers:
        n = len(layer.get_weights())
        if layer.__class__.__name__ == "Conv2D":
            positions.extend(range(pos, pos + n))
        pos += n
    return positions


def flatten_weights(model):
    """All parameters of a model as one vector (a row of a population matrix)."""
    return np.concatenate([w.ravel() for w in model.get_weights()])


def inject_weights(model, flattened_weights):
    """Load a flattened weight vector (see :func:`flatten_weights`) into ``model``."""
    shapes = [w.shape for w in model.get_weights()]
    new_weights, current = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        new_weights.append(np.asarray(flattened_weights[current:current + size]).reshape(shape))
        current += size
    if current != len(flattened_weights):
        raise ValueError(f"vector has {len(flattened_weights)} values, the model needs {current}")
    model.set_weights(new_weights)
    return model
