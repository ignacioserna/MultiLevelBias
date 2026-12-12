import numpy as np
import pytest

from mlbias import colored_mnist


@pytest.fixture(scope="module")
def splits():
    rng = np.random.default_rng(0)
    train_counts = [592, 674, 595, 613, 584, 542, 591, 626, 585, 594]
    test_counts = [98, 113, 103, 101, 98, 89, 95, 102, 97, 100]
    y_train = rng.permutation(np.concatenate([np.full(c, d) for d, c in enumerate(train_counts)]))
    y_test = rng.permutation(np.concatenate([np.full(c, d) for d, c in enumerate(test_counts)]))
    x_train = rng.integers(0, 256, size=(len(y_train), 28, 28), dtype=np.uint8)
    x_test = rng.integers(0, 256, size=(len(y_test), 28, 28), dtype=np.uint8)
    return colored_mnist.build_colored_mnist(x_train, y_train, x_test, y_test, seed=42)


def test_partitions_are_balanced(splits):
    for name in ("p1", "p2", "test"):
        split = splits[name]
        sizes = [len(i) for i in split.color_index]
        assert sizes[0] == sizes[1] == sizes[2]
        for digit in range(10):
            per_colour = [np.sum(split.y[i] == digit) for i in split.color_index]
            assert per_colour[0] == per_colour[1] == per_colour[2]
    assert len(splits["p1"].y) == len(splits["p2"].y)


def test_reproducible():
    rng = np.random.default_rng(5)
    y = np.repeat(np.arange(10), 30)
    x = rng.integers(0, 256, size=(300, 28, 28), dtype=np.uint8)
    a = colored_mnist.build_colored_mnist(x, y, x[:60], y[:60])
    b = colored_mnist.build_colored_mnist(x, y, x[:60], y[:60])
    assert np.array_equal(a["p1"].x, b["p1"].x)
    assert all(np.array_equal(i, j) for i, j in zip(a["p2"].color_index, b["p2"].color_index))


def test_colorize_white_digit_on_coloured_background():
    x = np.zeros((2, 28, 28), dtype=np.float32)
    x[:, 10, 10] = 1.0
    out = colored_mnist.colorize(x, [0, 2])
    assert out.shape == (2, 28, 28, 3)
    np.testing.assert_array_equal(out[0, 0, 0], [1, 0, 0])
    np.testing.assert_array_equal(out[1, 0, 0], [0, 0, 1])
    np.testing.assert_array_equal(out[0, 10, 10], [1, 1, 1])


def test_configuration_counts():
    assert colored_mnist.configuration_counts("red", "I") == (None, 50, 50)
    assert colored_mnist.configuration_counts("green", "II") == (505, 9090, 505)
    assert colored_mnist.configuration_counts("blue", "IV") == (2020, 2020, 6060)
    assert colored_mnist.configuration_counts("unbiased") == (3367, 3367, 3367)
    assert colored_mnist.configuration_name("blue", "III") == "blue_biased_III"
    with pytest.raises(ValueError):
        colored_mnist.configuration_counts("red")


def test_sampling(splits):
    pools = splits["p1"].color_index
    rng = np.random.default_rng(0)
    idx = colored_mnist.sample_training_indices(pools, (None, 5, 7), rng)
    assert len(idx) == len(pools[0]) + 12
    assert len(np.unique(idx)) == len(idx)
    assert np.sum(np.isin(idx, pools[1])) == 5 and np.sum(np.isin(idx, pools[2])) == 7
