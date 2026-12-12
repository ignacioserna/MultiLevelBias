import numpy as np
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import pairwise_distances

from mlbias import spacebias


def reference_p(embeddings, labels, k):
    """Loop implementation used in the experiments (full distance matrix)."""
    d = pairwise_distances(embeddings, embeddings)
    out = []
    for i, row in enumerate(d):
        s = np.argsort(row)
        s = s[s != i][:k]
        same = labels[s] == labels[i]
        out.append(np.exp(-row[s[same]]).sum() / np.exp(-row[s]).sum())
    return np.asarray(out)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, size=400)
    emb = rng.normal(size=(400, 8)) * 0.5
    emb[:, 0] += labels
    groups = rng.integers(0, 3, size=400)
    return emb, labels, groups


def test_matches_reference_loop(data):
    emb, labels, _ = data
    for k in (2, 10, 50):
        np.testing.assert_allclose(spacebias.clustering_probabilities(emb, labels, k, chunk_size=64),
                                   reference_p(emb, labels, k), rtol=1e-10, atol=1e-12)


def test_several_neighborhoods_at_once(data):
    emb, labels, _ = data
    many = spacebias.clustering_probabilities(emb, labels, [2, 10, 50])
    for k in (2, 10, 50):
        np.testing.assert_allclose(many[k], spacebias.clustering_probabilities(emb, labels, k))


def test_sample_is_not_its_own_neighbor():
    emb = np.array([[0.0], [0.0], [10.0], [10.1]])
    dist, idx = spacebias.nearest_neighbors(emb, 1)
    assert list(idx[:, 0]) == [1, 0, 3, 2]
    assert dist[0, 0] == 0.0


def test_no_underflow_with_large_distances():
    emb = np.array([[0.0], [1000.0], [2000.0], [3000.0]])
    p = spacebias.clustering_probabilities(emb, np.array([0, 0, 1, 1]), 1)
    assert np.all(np.isfinite(p))


def test_pairwise_ks_and_detect(data):
    emb, labels, groups = data
    p = spacebias.clustering_probabilities(emb, labels, 25)
    pairs = spacebias.pairwise_ks(p, groups, group_names=["A", "B", "C"])
    assert [(t.group_a, t.group_b) for t in pairs] == [("A", "B"), ("A", "C"), ("B", "C")]
    assert pairs[0].statistic == pytest.approx(ks_2samp(p[groups == 0], p[groups == 1]).statistic)

    result = spacebias.detect(emb, labels, groups, n_neighbors=25, threshold=0.5)
    assert result.indicator == pytest.approx(max(t.statistic for t in pairs))
    assert not result.biased


def test_detects_a_group_with_worse_latent_structure():
    rng = np.random.default_rng(1)
    n = 600
    labels = rng.integers(0, 2, size=n)
    groups = np.repeat([0, 1, 2], n // 3)
    emb = rng.normal(size=(n, 4))
    emb[groups == 0, 0] += 4 * labels[groups == 0]   # group 0 well separated by class
    emb[groups != 0, 0] += 0.3 * labels[groups != 0]  # the others intermingled
    result = spacebias.detect(emb, labels, groups, n_neighbors=10)
    assert result.biased
    assert max(result.group_means, key=result.group_means.get) == "0"


def test_ks_critical_value():
    assert spacebias.ks_critical_value(6000, 6000, 0.01) == pytest.approx(0.02972, abs=1e-5)
