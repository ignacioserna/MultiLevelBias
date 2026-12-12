"""Level 4 -- WeightBias: bias in the learned parameters.

Extension of IFBiD (Serna et al., AAAI SafeAI workshop). A secondary network,
the detector, classifies the bias of a task model from its convolutional
parameters alone, without any input image. The detector receives, for every
``Conv2D`` layer of the audited model, its kernel ``(d, d, c, r)`` and its bias
``(r,)``; each one goes through a small block and the features of all blocks
are concatenated and classified by a dense softmax layer.

Kernel blocks (``r`` = filters of the audited layer, ``f`` = filters of the
block, ``f = r`` by default):

* ``mlp``: Flatten -> Dense(f)
* ``1x1-conv``: Conv2D(1x1) on every filter -> max over d x d -> Conv1D(1) -> max over the r filters
* ``1x1-max``: Conv2D(1x1) on every filter -> max over d x d and over the r filters
* ``dxd-conv``: Conv2D(d x d) on every filter -> Conv1D(1) -> max over the r filters
* ``dxd-max``: Conv2D(d x d) on every filter -> max over the r filters
* ``1x1x1-max``: Conv3D(1x1x1) over the d x d x c volume -> max over d x d x c
* ``dxdxc``: Conv3D(d x d x c) over the d x d x c volume

Every convolution uses ReLU. The per-filter blocks (``1x1-*`` and ``dxd-*``)
apply the same convolution to every filter of a layer and max-pool the result
over the filters. The best results in the paper were obtained with
``dxd-max`` and ``dxd-conv``.
"""

import os
import random

import numpy as np
import tensorflow as tf

from .keras_utils import conv_layer_parameters, conv_parameter_positions
from .weights import select_tensors

L = tf.keras.layers

BLOCKS = ("mlp", "1x1-conv", "1x1-max", "dxd-conv", "dxd-max", "1x1x1-max", "dxdxc")

#: How the bias vector of each layer is processed with each block.
#: ``dense``: Flatten -> Dense(f); ``conv``: Conv1D(1) over the r biases -> max
#: pooling; ``raw``: the bias vector is concatenated as it is.
BIAS_BRANCH = {
    "mlp": "dense",
    "1x1-conv": "conv",
    "1x1-max": "raw",
    "dxd-conv": "raw",
    "dxd-max": "conv",
    "1x1x1-max": "raw",
    "dxdxc": "raw",
}

#: Blocks that use dropout (rate 0.1 in the paper).
_DROPOUT_BLOCKS = ("mlp", "dxd-max")


def _kernel_branch(inp, shape, block, filters, dropout):
    d1, d2, c, r = shape
    if block == "mlp":
        x = L.Flatten()(inp)
        x = L.Dropout(dropout)(x)
        return L.Dense(filters, activation="relu")(x)
    if block == "1x1x1-max":
        # (d, d, c) volume whose channels are the r filters
        x = L.Conv3D(filters, (1, 1, 1), activation="relu")(inp)
        x = L.MaxPooling3D((d1, d2, c))(x)
        return L.Flatten()(x)
    if block == "dxdxc":
        x = L.Conv3D(filters, (d1, d2, c), activation="relu")(inp)
        return L.Flatten()(x)

    # The remaining blocks process each of the r filters (d x d x c) on its own.
    x = L.Permute((4, 1, 2, 3))(inp)                              # (r, d, d, c)
    if block in ("1x1-conv", "1x1-max"):
        x = L.Conv2D(filters, (1, 1), activation="relu")(x)        # (r, d, d, f)
        x = L.MaxPooling3D((1, d1, d2))(x)                          # (r, 1, 1, f)
    else:
        x = L.Conv2D(filters, (d1, d2), activation="relu")(x)      # (r, 1, 1, f)
    if block == "dxd-max":
        x = L.Dropout(dropout)(x)
    if block in ("1x1-conv", "dxd-conv"):
        x = L.Conv1D(filters, 1, activation="relu")(x)             # (r, 1, 1, f)
    x = L.Permute((2, 3, 1, 4))(x)                                 # (1, 1, r, f)
    x = L.MaxPooling3D((1, 1, r))(x)                               # (1, 1, 1, f)
    return L.Flatten()(x)


def _bias_branch(inp, r, kind, filters, dropout, use_dropout):
    if kind == "raw":
        return inp
    if kind == "dense":
        x = L.Flatten()(inp)
        x = L.Dropout(dropout)(x)
        return L.Dense(filters, activation="relu")(x)
    x = L.Reshape((r, 1))(inp)
    x = L.Conv1D(filters, 1, activation="relu")(x)                 # (r, f)
    if use_dropout:
        x = L.Dropout(dropout)(x)
    x = L.Permute((2, 1))(x)                                       # (f, r)
    x = L.MaxPooling1D(filters)(x)                                 # (1, r)
    return L.Flatten()(x)


def build_detector(input_shapes, n_classes, block="dxd-max", width=1.0, dropout=0.1,
                   bias_branch=None):
    """WeightBias detector for a given audited architecture.

    Args:
        input_shapes: shapes of ``conv_layer_parameters(model)`` of the audited
            architecture: 4-d kernels ``(d, d, c, r)`` and 1-d biases ``(r,)``.
        n_classes: number of bias classes.
        block: one of :data:`BLOCKS`.
        width: filters of each block relative to the filters ``r`` of the
            audited layer (1.0 in the paper).
        dropout: dropout rate of the blocks that use it.
        bias_branch: override :data:`BIAS_BRANCH` for this block.

    Returns:
        A compiled ``tf.keras.Model`` (Adam, categorical cross-entropy) whose
        inputs are the arrays of ``conv_layer_parameters`` in the same order.
    """
    if block not in BLOCKS:
        raise ValueError(f"block must be one of {BLOCKS}, got {block!r}")
    kind = bias_branch or BIAS_BRANCH[block]

    inputs, features = [], []
    for shape in input_shapes:
        shape = tuple(int(s) for s in shape)
        inp = L.Input(shape=shape)
        inputs.append(inp)
        r = shape[-1]
        filters = max(1, int(round(r * width)))
        if len(shape) == 4:
            features.append(_kernel_branch(inp, shape, block, filters, dropout))
        elif len(shape) == 1:
            features.append(_bias_branch(inp, r, kind, filters, dropout, block == "dxd-max"))
        else:
            raise ValueError(f"unexpected parameter shape {shape}")

    x = L.Concatenate()(features) if len(features) > 1 else features[0]
    if block in _DROPOUT_BLOCKS:
        x = L.Dropout(dropout)(x)
    outputs = L.Dense(n_classes, activation="softmax")(x)

    detector = tf.keras.Model(inputs, outputs, name=f"weightbias_{block}")
    detector.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return detector


def detector_for(template, n_classes, block="dxd-max", **kwargs):
    """Detector for the architecture of the Keras model ``template``."""
    return build_detector([p.shape for p in conv_layer_parameters(template)], n_classes,
                          block=block, **kwargs)


# ---------------------------------------------------------------------------
# Data: populations of task models
# ---------------------------------------------------------------------------

def population_inputs(matrices, template, rows=None):
    """Detector inputs from population matrices, one matrix per bias class.

    Args:
        matrices: list of ``(n_models, n_parameters)`` arrays (see
            :mod:`mlbias.weights`); the position in the list is the class.
        template: Keras model of the audited architecture.
        rows: optional subset of rows taken from every matrix.

    Returns:
        ``(inputs, labels)``: list of arrays ``(n_total, *shape)`` and the
        integer class of every model.
    """
    shapes = [w.shape for w in template.get_weights()]
    positions = conv_parameter_positions(template)
    columns = [[] for _ in positions]
    labels = []
    for label, matrix in enumerate(matrices):
        parts = select_tensors(matrix, shapes, positions, rows)
        for i, part in enumerate(parts):
            columns[i].append(part)
        labels.append(np.full(len(parts[0]), label))
    return [np.concatenate(c) for c in columns], np.concatenate(labels)


def list_weight_files(directory, class_names):
    """Weight files stored as ``<directory>/<class name>/<model>.h5``.

    Returns:
        ``(paths, labels)`` with the class index of every file.
    """
    paths, labels = [], []
    for label, name in enumerate(class_names):
        folder = os.path.join(directory, name)
        for fname in sorted(os.listdir(folder)):
            if fname.endswith(".h5"):
                paths.append(os.path.join(folder, fname))
                labels.append(label)
    return paths, np.asarray(labels)


def load_weight_files(paths, template):
    """Detector inputs of a list of weight files (all loaded in memory)."""
    columns = None
    for path in paths:
        template.load_weights(path)
        params = conv_layer_parameters(template)
        if columns is None:
            columns = [[] for _ in params]
        for i, p in enumerate(params):
            columns[i].append(p)
    return [np.stack(c) for c in columns]


class WeightFileSequence(tf.keras.utils.Sequence):
    """Streams detector batches from weight files, for populations too large
    to hold in memory. Files are shuffled at every epoch."""

    def __init__(self, paths, labels, template, n_classes, batch_size=20, shuffle=True, seed=None):
        super().__init__()
        self.items = list(zip(paths, np.asarray(labels).tolist()))
        self.template = template
        self.n_classes = n_classes
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed)
        if shuffle:
            self.rng.shuffle(self.items)

    def __len__(self):
        return int(np.ceil(len(self.items) / self.batch_size))

    def __getitem__(self, index):
        batch = self.items[index * self.batch_size:(index + 1) * self.batch_size]
        x = load_weight_files([p for p, _ in batch], self.template)
        y = tf.keras.utils.to_categorical([lab for _, lab in batch], self.n_classes)
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.items)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def per_class_accuracy(detector, inputs, labels, class_names=None, batch_size=256):
    """Accuracy of the detector on the models of each bias class.

    Returns:
        ``{class name: accuracy}`` plus the overall accuracy under ``"all"``.
    """
    labels = np.asarray(labels)
    pred = np.argmax(detector.predict(inputs, batch_size=batch_size, verbose=0), axis=1)
    names = class_names or [str(c) for c in range(int(labels.max()) + 1)]
    out = {name: float(np.mean(pred[labels == c] == c)) for c, name in enumerate(names)
           if np.any(labels == c)}
    out["all"] = float(np.mean(pred == labels))
    return out
