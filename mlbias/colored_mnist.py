"""Colored MNIST with controlled colour bias (Section 4.2 of the paper).

Every MNIST image is turned into RGB by colouring the background red, green or
blue while the digit strokes stay white. The MNIST training set is split into
two halves (partition 1 and partition 2), balanced per digit, and every
partition, as well as the test set, gets exactly one third of each digit in
each colour. Bias is introduced only through the colour distribution of the
training subset of each model.

:func:`build_colored_mnist` reproduces the splits used in the paper (global
NumPy seed 42 and the same sequence of random operations).
"""

from dataclasses import dataclass

import numpy as np

COLORS = ("red", "green", "blue")

#: RGB mask of each colour.
COLOR_MASKS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)

#: Training images per colour (majority, minority, minority) of each severity.
#: ``None`` means "every image of that colour in the partition" (about 10,000).
SEVERITIES = {
    "I": (None, 50, 50),        # ~99 / 0.5 / 0.5 %
    "II": (9090, 505, 505),     # 90 / 5 / 5 %
    "III": (8080, 1010, 1010),  # 80 / 10 / 10 %
    "IV": (6060, 2020, 2020),   # 60 / 20 / 20 %
}

#: Training images per colour of the unbiased configuration.
UNBIASED = (3367, 3367, 3367)


@dataclass
class ColoredSplit:
    """One colored-MNIST split.

    Attributes:
        x: images, float32 ``(n, 28, 28, 3)`` in [0, 1].
        y: digit labels ``(n,)``.
        color_index: three index arrays with the images of each colour
            (red, green, blue). The few images left over when a digit count is
            not divisible by three belong to none of them.
        colors: colour of every image (left-over images are drawn red but are
            marked ``-1`` here, so they can be excluded from group comparisons).
    """

    x: np.ndarray
    y: np.ndarray
    color_index: list
    colors: np.ndarray


def colorize(x, color_labels):
    """White digits on a coloured background.

    Args:
        x: grey-level images in [0, 1], shape ``(n, 28, 28)``.
        color_labels: colour index (0 red, 1 green, 2 blue) of every image.
    """
    masks = COLOR_MASKS[np.asarray(color_labels)][:, np.newaxis, np.newaxis, :]
    x = np.asarray(x, dtype=np.float32)[..., np.newaxis]
    return x * (1 - masks) + masks


def build_colored_mnist(x_train, y_train, x_test, y_test, seed=42):
    """Partitions 1 and 2 and the test set, exactly as in the paper.

    Args:
        x_train, y_train, x_test, y_test: the arrays returned by
            ``tf.keras.datasets.mnist.load_data()`` (uint8 images).
        seed: global NumPy seed (42 in the paper).

    Returns:
        ``{"p1": ColoredSplit, "p2": ColoredSplit, "test": ColoredSplit}``.
    """
    x_train = np.asarray(x_train, dtype=np.float32) / 255
    x_test = np.asarray(x_test, dtype=np.float32) / 255
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    np.random.seed(seed)

    # 1. Split the training set into two halves, balanced per digit.
    half1_idx, half2_idx = [], []
    for digit in range(10):
        idx = np.where(y_train == digit)[0]
        np.random.shuffle(idx)
        n_half = len(idx) // 2
        half1_idx.extend(idx[:n_half])
        half2_idx.extend(idx[n_half:2 * n_half])
    np.random.shuffle(half1_idx)
    np.random.shuffle(half2_idx)

    datasets = {
        "p1": (x_train[half1_idx], y_train[half1_idx]),
        "p2": (x_train[half2_idx], y_train[half2_idx]),
        "test": (x_test, y_test),
    }

    # 2. Colour exactly one third of each digit in each colour.
    splits = {}
    for name in ("p1", "p2", "test"):
        x, y = datasets[name]
        color_index = [np.array([], dtype=np.int64) for _ in COLORS]
        for digit in range(10):
            idx = np.where(y == digit)[0]
            np.random.shuffle(idx)
            n_third = len(idx) // 3
            color_index = [np.concatenate([color_index[c], idx[c * n_third:(c + 1) * n_third]])
                           for c in range(len(COLORS))]

        color_labels = np.zeros(len(y), dtype=int)
        colors = np.full(len(y), -1, dtype=int)
        for c, lst in enumerate(color_index):
            color_labels[lst] = c
            colors[lst] = c
        splits[name] = ColoredSplit(colorize(x, color_labels), y, color_index, colors)
    return splits


def configuration_counts(bias, severity=None):
    """Training images per colour (red, green, blue) of a configuration.

    Args:
        bias: ``"red"``, ``"green"``, ``"blue"`` or ``"unbiased"``.
        severity: ``"I"``, ``"II"``, ``"III"`` or ``"IV"`` (ignored if unbiased).

    Example:
        >>> configuration_counts("green", "II")
        (505, 9090, 505)
    """
    if bias == "unbiased":
        return UNBIASED
    if bias not in COLORS:
        raise ValueError(f"bias must be one of {COLORS + ('unbiased',)}, got {bias!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {tuple(SEVERITIES)}, got {severity!r}")
    majority, minority, _ = SEVERITIES[severity]
    return tuple(majority if c == bias else minority for c in COLORS)


def configuration_name(bias, severity=None):
    """File-name style identifier, e.g. ``"red_biased_II"`` or ``"unbiased"``."""
    return "unbiased" if bias == "unbiased" else f"{bias}_biased_{severity}"


def sample_training_indices(color_index, counts, rng):
    """Indices of the (biased) training subset of one model.

    Args:
        color_index: the three per-colour index arrays of a partition.
        counts: images to draw per colour; ``None`` (or a count larger than the
            pool) takes every image of that colour.
        rng: ``numpy.random.Generator`` of the model.

    Returns:
        Concatenated indices, colour by colour (red, green, blue).
    """
    parts = []
    for pool, n in zip(color_index, counts):
        if n is None or n >= len(pool):
            parts.append(np.asarray(pool))
        else:
            parts.append(rng.choice(pool, size=n, replace=False))
    return np.concatenate(parts)
