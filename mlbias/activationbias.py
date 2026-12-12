"""Level 3 -- ActivationBias: bias in the activations of the layers.

Extension of InsideBias (Serna et al., ICPR 2021). For every image and every
convolutional layer *l* we compute

    A_i = mean over the spatial positions of feature map i          (Eq. 7)
    lambda = max_i A_i                                               (Eq. 8)

where the feature maps are taken after the activation function. Groups that
are under-represented in the training data activate the last, task-specific
layers less. For every pair of groups the lambda distributions are compared
with the Mann-Whitney U test; its normalised statistic is the probability of
superiority

    theta = U / (n1 * n2) = P(lambda_a > lambda_b) + 0.5 P(lambda_a = lambda_b)   (Eq. 9)

and the Activation Bias Indicator is the absolute rank-biserial correlation

    Lambda = |1 - 2 theta|                                           (Eq. 10)

A model is flagged as biased when the largest pairwise Lambda exceeds a
threshold. This module only needs NumPy and SciPy; to obtain the lambdas from
a Keras model use :func:`mlbias.keras_utils.activation_lambdas`.
"""

from itertools import combinations

import numpy as np
from scipy.stats import mannwhitneyu

from .results import BiasResult, PairTest, group_values_and_names

#: Threshold on Lambda calibrated in the paper on colored MNIST (last
#: convolutional layer, 5 % false positives on unbiased models). Re-calibrate
#: it for other domains and evaluation-set sizes.
DEFAULT_THRESHOLD = 0.32


def lambda_from_feature_maps(feature_maps):
    """Activation lambda of every sample (Eqs. 7-8).

    Args:
        feature_maps: post-activation outputs of one layer, shape
            ``(n, height, width, channels)`` (channels last). Outputs of dense
            layers, shape ``(n, units)``, are also accepted.

    Returns:
        Array ``(n,)``: the maximum over channels of the spatially averaged
        activation.
    """
    fm = np.asarray(feature_maps)
    if fm.ndim > 2:
        fm = fm.mean(axis=tuple(range(1, fm.ndim - 1)))
    return fm.max(axis=1)


def probability_of_superiority(a, b):
    """Normalised Mann-Whitney statistic and two-sided p-value.

    Returns:
        ``(theta, pvalue)`` with ``theta = U_a / (n_a * n_b)``, an estimate of
        ``P(a > b) + 0.5 P(a = b)``.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    res = mannwhitneyu(a, b, alternative="two-sided")
    return float(res.statistic) / (len(a) * len(b)), float(res.pvalue)


def activation_bias_indicator(a, b):
    """Lambda = |1 - 2 theta| for two samples of activations."""
    theta, _ = probability_of_superiority(a, b)
    return abs(1.0 - 2.0 * theta)


def detect(lambdas, groups, threshold=DEFAULT_THRESHOLD, compare_groups=None,
                   group_names=None, alpha=0.01):
    """ActivationBias test of one model at one layer (Definition 2 of the paper).

    Args:
        lambdas: activation lambda of every sample at the layer analysed
            (usually the last convolutional layer).
        groups: demographic or bias group of every sample.
        threshold: decision threshold on Lambda.
        compare_groups: group values to compare (default: all present).
        group_names: display names (list aligned with the values, or dict).
        alpha: significance level reported for each pairwise test.

    Returns:
        A :class:`~mlbias.results.BiasResult` whose ``indicator`` is the
        largest pairwise Lambda. Each pair stores ``theta`` and the group that
        activates more strongly (``favoured``).
    """
    lambdas = np.asarray(lambdas, dtype=np.float64)
    groups = np.asarray(groups)
    values, names = group_values_and_names(groups, compare_groups, group_names)

    pairs = []
    for i, j in combinations(range(len(values)), 2):
        theta, pvalue = probability_of_superiority(lambdas[groups == values[i]],
                                                   lambdas[groups == values[j]])
        favoured = names[i] if theta > 0.5 else names[j] if theta < 0.5 else None
        pairs.append(PairTest(names[i], names[j], abs(1.0 - 2.0 * theta), pvalue,
                              bool(pvalue < alpha), {"theta": theta, "favoured": favoured}))

    means = {name: float(lambdas[groups == v].mean()) for v, name in zip(values, names)}
    return BiasResult("ActivationBias", max(t.statistic for t in pairs), threshold, pairs, means,
                      {"lambdas": lambdas})


def layer_profile(lambdas_per_layer, groups, compare_groups=None, group_names=None):
    """Group-average lambda at every layer (Fig. 7 of the paper).

    Args:
        lambdas_per_layer: ``{layer name: lambdas}`` in network order.
        groups: group of every sample.

    Returns:
        ``{layer name: {group name: mean lambda}}``.
    """
    groups = np.asarray(groups)
    values, names = group_values_and_names(groups, compare_groups, group_names)
    return {layer: {name: float(np.mean(np.asarray(lam)[groups == v])) for v, name in zip(values, names)}
            for layer, lam in lambdas_per_layer.items()}
