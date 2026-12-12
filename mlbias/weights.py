"""NumPy helpers for populations of trained models stored as weight matrices.

A population is a ``float32`` matrix of shape ``(n_models, n_parameters)``;
each row is ``np.concatenate([w.ravel() for w in model.get_weights()])`` of one
trained model (see :func:`mlbias.keras_utils.flatten_weights`). The helpers in
this module slice such matrices without building any Keras model, which keeps
loading tens of thousands of models fast and memory-friendly (the matrices can
be memory-mapped).
"""

import numpy as np


def load_population(path, mmap=True):
    """Load a population matrix saved with ``np.save``.

    Args:
        path: ``.npy`` file.
        mmap: memory-map the file instead of reading it into RAM.
    """
    return np.load(path, mmap_mode="r" if mmap else None)


def offsets(shapes):
    """Start offset of every weight tensor inside a flattened row."""
    sizes = [int(np.prod(s)) for s in shapes]
    return np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)


def unflatten(row, shapes):
    """Split one flattened row back into the list of weight tensors."""
    row = np.asarray(row)
    starts = offsets(shapes)
    if row.shape[-1] != starts[-1]:
        raise ValueError(f"row has {row.shape[-1]} values, the shapes need {starts[-1]}")
    return [row[starts[i]:starts[i + 1]].reshape(s) for i, s in enumerate(shapes)]


def select_tensors(matrix, shapes, positions, rows=None, dtype=np.float32):
    """Extract some weight tensors of every model of a population.

    Args:
        matrix: population matrix ``(n_models, n_parameters)``.
        shapes: shapes of ``model.get_weights()`` of the architecture.
        positions: indices (into ``shapes``) of the tensors to extract.
        rows: optional subset of models (slice or index array).
        dtype: output dtype.

    Returns:
        A list with one array ``(n_models, *shape)`` per position.
    """
    starts = offsets(shapes)
    if matrix.shape[1] != starts[-1]:
        raise ValueError(f"matrix has {matrix.shape[1]} columns, the shapes need {starts[-1]}")
    sub = matrix if rows is None else matrix[rows]
    n = sub.shape[0]
    return [np.asarray(sub[:, starts[p]:starts[p + 1]], dtype=dtype).reshape((n,) + tuple(shapes[p]))
            for p in positions]
