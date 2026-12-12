import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from mlbias import activationbias


def test_lambda_from_feature_maps():
    fm = np.random.default_rng(0).random((5, 3, 3, 8))
    np.testing.assert_allclose(activationbias.lambda_from_feature_maps(fm),
                               np.max(np.mean(fm, axis=(1, 2)), axis=1))
    dense = np.random.default_rng(1).random((5, 8))
    np.testing.assert_allclose(activationbias.lambda_from_feature_maps(dense), dense.max(axis=1))


def test_probability_of_superiority_matches_definition():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 6, size=40).astype(float)   # ties included
    b = rng.integers(0, 6, size=30).astype(float)
    theta, _ = activationbias.probability_of_superiority(a, b)
    brute = np.mean(a[:, None] > b[None, :]) + 0.5 * np.mean(a[:, None] == b[None, :])
    assert theta == pytest.approx(brute)


def test_indicator_as_in_the_experiments():
    rng = np.random.default_rng(3)
    a, b = rng.normal(1.0, 0.3, 500), rng.normal(1.1, 0.3, 500)
    expected = abs(1 - 2 * mannwhitneyu(a, b).statistic / (500 * 500))
    assert activationbias.activation_bias_indicator(a, b) == pytest.approx(expected)


def test_detect_flags_the_favoured_group():
    rng = np.random.default_rng(4)
    lambdas = np.concatenate([rng.normal(2.0, 0.3, 300), rng.normal(1.0, 0.3, 300),
                              rng.normal(1.0, 0.3, 300)])
    groups = np.repeat([0, 1, 2], 300)
    result = activationbias.detect(lambdas, groups, threshold=0.32, group_names=["Red", "Green", "Blue"])
    assert result.biased
    assert result.pairs[0].extra["favoured"] == "Red"
    assert 0.0 <= result.indicator <= 1.0


def test_identical_distributions_are_not_flagged():
    lambdas = np.tile(np.linspace(0, 1, 200), 3)
    groups = np.repeat([0, 1, 2], 200)
    result = activationbias.detect(lambdas, groups)
    assert result.indicator == pytest.approx(0.0)
    assert not result.biased


def test_layer_profile():
    groups = np.array([0, 0, 1, 1])
    profile = activationbias.layer_profile({"conv1": np.array([1.0, 3.0, 5.0, 7.0])}, groups,
                                           group_names=["A", "B"])
    assert profile == {"conv1": {"A": 2.0, "B": 6.0}}
