"""Tests: a fresh readout is fitted, then percent correct is counted."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import COHERENCES, FIT_CLIPS, FIT_COHERENCE, PLACES, TASKS, TEST_CLIPS
from src.model import features, s1_response
from src.stimuli import make_clips


def make_test(net, seed, place, task, n_fit=FIT_CLIPS, n_test=TEST_CLIPS):
    """s1 responses and labels for one test. The same clips are used for every kind of training."""
    rng = np.random.default_rng([seed, PLACES[place][0], PLACES[place][1], TASKS.index(task)])
    fit, y_fit = make_clips(n_fit, place, task, FIT_COHERENCE, rng)
    test, y_test = make_clips(n_test, place, task, np.repeat(COHERENCES, n_test // 4), rng)
    return s1_response(net, fit, place), y_fit, s1_response(net, test, place), y_test


def new_readout():
    """Strongly regularised logistic regression. scikit-learn 1.10 renamed C to alpha, where alpha = 1 / C."""
    strength = {"alpha": 100} if "alpha" in LogisticRegression().get_params() else {"C": 0.01}
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, **strength))


def clip_features(net, test, seed, place, mask, noise, gain=None):
    """Features of the fitting clips (n_fit, 288) and the test clips (n_test, 288)."""
    gen = torch.Generator().manual_seed(seed * 1000 + 7)   # the same noise for every kind of training
    with torch.no_grad():
        return tuple(torch.cat([features(net, h[i:i + 50], place, mask, noise, gen, gain)
                                for i in range(0, len(h), 50)]).numpy() for h in (test[0], test[2]))


def percent_correct(readout, f_test, y_test):
    """Percent correct at each of the 4 coherences."""
    right = readout.predict(f_test) == y_test
    return (100 * right.reshape(4, -1).mean(1)).tolist()


def score(net, test, seed, place, mask, noise, gain=None):
    """Fit a fresh readout, then return percent correct at each of the 4 coherences."""
    f_fit, f_test = clip_features(net, test, seed, place, mask, noise, gain)
    return percent_correct(new_readout().fit(f_fit, test[1]), f_test, test[3])


def before_and_after(net, healthy_test, trained_test, seed, mask, noise):
    """The healthy side's readout used at the trained place (before), and a new readout fitted there (after)."""
    h_fit, h_test = clip_features(net, healthy_test, seed, "healthy", mask, noise)
    t_fit, t_test = clip_features(net, trained_test, seed, "trained", mask, noise)
    old = new_readout().fit(h_fit, healthy_test[1])
    new = new_readout().fit(t_fit, trained_test[1])
    return {"before": percent_correct(old, t_test, trained_test[3]),
            "after": percent_correct(new, t_test, trained_test[3]),
            "healthy": percent_correct(old, h_test, healthy_test[3])}
