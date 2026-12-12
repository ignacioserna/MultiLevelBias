import numpy as np
import pytest

from mlbias import weights

# get_weights() shapes of mlbias.models.mnist_cnn
MNIST_SHAPES = [(5, 5, 3, 16), (16,), (3, 3, 16, 32), (32,), (3, 3, 32, 64), (64,),
                (64, 64), (64,), (64, 10), (10,)]


def test_mnist_cnn_parameter_count():
    assert weights.offsets(MNIST_SHAPES)[-1] == 29162


def test_unflatten_roundtrip():
    tensors = [np.random.default_rng(i).normal(size=s) for i, s in enumerate(MNIST_SHAPES)]
    row = np.concatenate([t.ravel() for t in tensors])
    for a, b in zip(weights.unflatten(row, MNIST_SHAPES), tensors):
        np.testing.assert_array_equal(a, b)


def test_select_tensors(tmp_path):
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(6, 29162)).astype(np.float32)
    path = tmp_path / "population.npy"
    np.save(path, matrix)
    population = weights.load_population(path)
    conv = weights.select_tensors(population, MNIST_SHAPES, [0, 1, 2, 3, 4, 5], rows=slice(1, 4))
    assert [c.shape for c in conv] == [(3,) + s for s in MNIST_SHAPES[:6]]
    np.testing.assert_array_equal(conv[2][1], weights.unflatten(matrix[2], MNIST_SHAPES)[2])
    with pytest.raises(ValueError):
        weights.select_tensors(matrix[:, :100], MNIST_SHAPES, [0])
