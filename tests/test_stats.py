"""The statistics on made-up data."""
import numpy as np

from src.stats import bootstrap, bootstrap_ratio, holm, sign_flip


def test_sign_flip():
    """Finds a real difference, rarely finds one that isn't there, and gives known exact values."""
    rng = np.random.default_rng(0)
    assert sign_flip(rng.normal(3, 3, 30)) < 0.01
    false_alarms = np.mean([sign_flip(rng.normal(0, 3, 30), flips=1000) < 0.05 for _ in range(400)])
    assert 0.02 < false_alarms < 0.09
    assert abs(sign_flip([1, 1, 1, 1]) - 2 / 16) < 0.01


def test_bootstrap():
    """The interval holds the mean and has about the expected width."""
    v = np.random.default_rng(1).normal(2, 3, 30)
    low, high = bootstrap(v)
    assert low < v.mean() < high
    assert abs((high - low) - 2 * 1.96 * v.std() / 30 ** 0.5) < 0.3
    inner = bootstrap(v, 0.90)
    assert low < inner[0] and inner[1] < high
    assert np.allclose(bootstrap_ratio(v / 2, v), 0.5)


def test_holm():
    """A worked example."""
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
