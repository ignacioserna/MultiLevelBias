"""Level 2 -- SpaceBias: bias in the learned latent space.

The latent space analysed is the representation that feeds the classification
layer (the last layer before the classifier). For every sample *i* we take its
N nearest neighbours in that space (Euclidean distance, the sample itself
excluded) and compute the probability that a neighbour, drawn with probability
proportional to ``exp(-d_ij)``, shares the target class of *i*::

    p_ij = exp(-d_ij) / sum_{k in N_i} exp(-d_ik)        j in N_i       (Eq. 1)
    p_i  = sum_{j in N_i, c_j = c_i} p_ij                                (Eq. 2)

The distributions of ``p_i`` of every pair of groups (e.g. ethnicities, colours)
are compared with the two-sample Kolmogorov-Smirnov test. The largest pairwise
KS statistic, Gamma, is the latent-space bias indicator, and a model is flagged
as biased when ``Gamma > threshold``.

``d_ij`` is the plain (non-squared) Euclidean distance, as in the experiments of
the paper.

This module only needs NumPy, SciPy and scikit-learn.
"""

from itertools import combinations

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import pairwise_distances

from .results import BiasResult, PairTest, group_values_and_names

#: Neighbourhood sizes used in the paper.
DEFAULT_NEIGHBORS = (2, 5, 10, 25, 50, 100)

#: Threshold on Gamma calibrated in the paper on colored MNIST (N = 100,
#: 5 % false positives on unbiased models). Re-calibrate it for other domains.
DEFAULT_THRESHOLD = 0.06


def nearest_neighbors(embeddings, n_neighbors, chunk_size=2048):
    """Exact nearest neighbours of every sample, the sample itself excluded.

    Distances are computed in chunks, so the full ``n x n`` distance matrix is
    never held in memory.

    Args:
        embeddings: array of shape ``(n_samples, ...)``; extra dimensions are
            flattened.
        n_neighbors: number of neighbours to return.
        chunk_size: number of rows processed at a time.

    Returns:
        ``(distances, indices)``, both of shape ``(n_samples, n_neighbors)`` and
        sorted by increasing distance.
    """
    x = np.asarray(embeddings, dtype=np.float64).reshape(len(embeddings), -1)
    n = x.shape[0]
    if not 0 < n_neighbors < n:
        raise ValueError(f"n_neighbors must be in [1, {n - 1}], got {n_neighbors}")

    distances = np.empty((n, n_neighbors), dtype=np.float64)
    indices = np.empty((n, n_neighbors), dtype=np.int64)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        d = pairwise_distances(x[start:stop], x)  # Euclidean
        rows = np.arange(stop - start)
        d[rows, rows + start] = np.inf  # a sample is not its own neighbour
        part = np.argpartition(d, n_neighbors - 1, axis=1)[:, :n_neighbors]
        d_part = np.take_along_axis(d, part, axis=1)
        order = np.argsort(d_part, axis=1, kind="stable")
        indices[start:stop] = np.take_along_axis(part, order, axis=1)
        distances[start:stop] = np.take_along_axis(d_part, order, axis=1)
    return distances, indices


def clustering_probabilities(embeddings, labels, n_neighbors=100, chunk_size=2048):
    """Clustering probability ``p_i`` of every sample (Eqs. 1-2).

    Args:
        embeddings: array ``(n_samples, dim)`` with the latent representations.
        labels: target class of every sample (e.g. gender, digit).
        n_neighbors: an int, or a sequence of ints to evaluate several
            neighbourhood sizes with a single neighbour search.
        chunk_size: rows per chunk in the neighbour search.

    Returns:
        An array ``(n_samples,)`` if ``n_neighbors`` is an int, otherwise a dict
        ``{N: array}``.
    """
    labels = np.asarray(labels)
    single = np.isscalar(n_neighbors)
    sizes = [int(n_neighbors)] if single else [int(k) for k in n_neighbors]

    dist, idx = nearest_neighbors(embeddings, max(sizes), chunk_size=chunk_size)
    same_class = labels[idx] == labels[:, None]
    # exp(-d) relative to the closest neighbour: the ratios of Eq. 1 are
    # unchanged and large distances cannot underflow to 0/0.
    weights = np.exp(-(dist - dist[:, :1]))

    out = {}
    for k in sizes:
        w = weights[:, :k]
        out[k] = (w * same_class[:, :k]).sum(axis=1) / w.sum(axis=1)
    return out[sizes[0]] if single else out


def ks_critical_value(n1, n2, alpha=0.01):
    """Large-sample rejection threshold of the two-sample KS test (Eq. 4)."""
    return float(np.sqrt(-np.log(alpha / 2) * (n1 + n2) / (2 * n1 * n2)))


def pairwise_ks(p, groups, compare_groups=None, group_names=None, alpha=0.01):
    """Two-sample KS test between the ``p_i`` distributions of every pair of groups.

    Args:
        p: clustering probabilities, one per sample.
        groups: group of every sample (e.g. ethnicity, colour).
        compare_groups: group values to compare; samples of any other group are
            ignored. Defaults to all groups present.
        group_names: display names, as a list aligned with ``compare_groups`` or
            a dict ``{group value: name}``.
        alpha: significance level of the rejection rule of Eq. 4.

    Returns:
        A list of :class:`PairTest`, in the order (0, 1), (0, 2), (1, 2), ...
    """
    p = np.asarray(p, dtype=np.float64)
    groups = np.asarray(groups)
    values, names = group_values_and_names(groups, compare_groups, group_names)

    results = []
    for a, b in combinations(range(len(values)), 2):
        pa, pb = p[groups == values[a]], p[groups == values[b]]
        res = ks_2samp(pa, pb)
        crit = ks_critical_value(len(pa), len(pb), alpha)
        results.append(PairTest(names[a], names[b], float(res.statistic), float(res.pvalue),
                                bool(res.statistic > crit), {"critical_value": crit}))
    return results


def detect(embeddings, labels, groups, n_neighbors=100, threshold=DEFAULT_THRESHOLD,
              compare_groups=None, group_names=None, alpha=0.01, chunk_size=2048):
    """SpaceBias test of one model (Definition 1 of the paper).

    Args:
        embeddings: latent representations ``(n_samples, dim)`` taken from the
            layer before the classification layer.
        labels: target class of every sample (the task label).
        groups: demographic or bias group of every sample.
        n_neighbors: neighbourhood size N.
        threshold: decision threshold on Gamma.
        compare_groups, group_names, alpha: see :func:`pairwise_ks`.

    Returns:
        A :class:`BiasResult` whose ``indicator`` is Gamma, the largest pairwise
        KS statistic. ``result.params["p"]`` holds the per-sample ``p_i``.
    """
    p = clustering_probabilities(embeddings, labels, int(n_neighbors), chunk_size=chunk_size)
    pairs = pairwise_ks(p, groups, compare_groups, group_names, alpha)
    groups = np.asarray(groups)
    values, names = group_values_and_names(groups, compare_groups, group_names)
    means = {name: float(p[groups == v].mean()) for v, name in zip(values, names)}
    return BiasResult("SpaceBias", max(t.statistic for t in pairs), threshold, pairs, means,
                      {"n_neighbors": int(n_neighbors), "p": p})


def curve(embeddings, labels, groups, neighbors=DEFAULT_NEIGHBORS,
                    compare_groups=None, group_names=None, alpha=0.01, chunk_size=2048):
    """Pairwise KS statistics and p-values for several neighbourhood sizes.

    One neighbour search serves every N.

    Returns:
        ``{N: [PairTest, ...]}``.
    """
    probs = clustering_probabilities(embeddings, labels, list(neighbors), chunk_size=chunk_size)
    return {k: pairwise_ks(probs[k], groups, compare_groups, group_names, alpha) for k in probs}
