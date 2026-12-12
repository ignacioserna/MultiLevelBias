"""Training of task models and of populations of task models."""

import numpy as np
import tensorflow as tf
from joblib import Parallel, delayed

from .colored_mnist import sample_training_indices
from .keras_utils import flatten_weights
from .models import mnist_cnn


def train_colored_mnist_model(x, y_onehot, epochs=10, batch_size=32, seed=None):
    """Train one colored-MNIST model with the settings of the paper."""
    tf.keras.backend.clear_session()
    if seed is not None:
        tf.keras.utils.set_random_seed(int(seed))
    model = mnist_cnn()
    model.fit(x, y_onehot, batch_size=batch_size, epochs=epochs, shuffle=True, verbose=0)
    return model


def _train_population_member(seed, x_full, y_full, color_index, counts, epochs, batch_size):
    """Worker: sample a biased training subset, train a model, return its weights."""
    rng = np.random.default_rng(seed)
    idx = sample_training_indices(color_index, counts, rng)
    model = train_colored_mnist_model(x_full[idx], y_full[idx], epochs, batch_size, seed=seed)
    return flatten_weights(model).astype(np.float32)


def population_seeds(n_models, master_seed=42):
    """Per-model seeds (one master seed for the whole population)."""
    return np.random.default_rng(master_seed).integers(0, 2**32 - 1, size=n_models)


def train_colored_mnist_population(split, counts, n_models, master_seed=42, epochs=10,
                                   batch_size=32, n_jobs=-1, progress=True):
    """Train a population of colored-MNIST models with the same training distribution.

    Every model gets its own seed, used both to draw its training subset and
    to initialise and shuffle the network.

    Args:
        split: a :class:`~mlbias.colored_mnist.ColoredSplit` (partition 1 or 2).
        counts: images per colour (red, green, blue), see
            :func:`~mlbias.colored_mnist.configuration_counts`.
        n_models: number of models (5,000 on partition 1 and 2,000 on
            partition 2 in the paper).
        master_seed: seed of the per-model seeds.
        n_jobs: parallel workers (joblib); -1 uses every core.

    Returns:
        ``float32`` matrix ``(n_models, n_parameters)``, one flattened model
        per row (the format of the released populations).
    """
    y_onehot = tf.keras.utils.to_categorical(split.y, 10)
    jobs = (delayed(_train_population_member)(seed, split.x, y_onehot, split.color_index, counts,
                                              epochs, batch_size)
            for seed in population_seeds(n_models, master_seed))
    results = Parallel(n_jobs=n_jobs, return_as="generator")(jobs)
    if progress:
        from tqdm.auto import tqdm
        results = tqdm(results, total=n_models, desc="Training models", smoothing=0.1)
    return np.vstack(list(results))
