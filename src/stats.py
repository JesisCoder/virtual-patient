"""Statistics over patients. The unit is always the patient, never the clip."""
import numpy as np

from config import FLIPS, RESAMPLES, STATS_SEED


def sign_flip(differences, flips=FLIPS, seed=STATS_SEED):
    """Two-sided paired sign-flip test on one difference per patient (n,) -> p value."""
    d = np.asarray(differences, float)
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, (flips, len(d)), dtype=np.int8) * 2 - 1
    as_large = np.abs(signs @ d) >= abs(d.sum()) - 1e-9
    return float((1 + as_large.sum()) / (flips + 1))       # the observed order counts as one flip


def resample(n, resamples=RESAMPLES, seed=STATS_SEED):
    """Patient numbers for a bootstrap -> (resamples, n)."""
    return np.random.default_rng(seed).integers(0, n, (resamples, n))


def interval(draws, level=0.95):
    """Percentile interval of bootstrap draws -> [low, high]."""
    return np.quantile(draws, [(1 - level) / 2, (1 + level) / 2]).tolist()


def bootstrap(values, level=0.95):
    """Bootstrap interval of the mean over patients (n,) -> [low, high]."""
    v = np.asarray(values, float)
    return interval(v[resample(len(v))].mean(1), level)


def bootstrap_ratio(top, bottom, level=0.95):
    """Bootstrap interval of mean(top) / mean(bottom), resampling patients in pairs."""
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    i = resample(len(top))
    return interval(top[i].mean(1) / bottom[i].mean(1), level)


def holm(p_values):
    """Holm's correction -> adjusted p values in the original order."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out.tolist()
