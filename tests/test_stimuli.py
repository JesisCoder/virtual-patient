"""The moving dots."""
import numpy as np
import pytest

from config import PLACES, TASKS
from src.stimuli import make_clips


def label_gap(task, measure):
    """Difference between the labels in one number per clip -> (gap, its standard error, share of the mean)."""
    clips, y = make_clips(1000, "trained", task, 1.0, np.random.default_rng(11))
    values = measure(clips).mean((1, 2, 3), dtype=float)
    a, b = values[y == 0], values[y == 1]
    return abs(a.mean() - b.mean()), np.sqrt(a.var() / len(a) + b.var() / len(b)), abs(a.mean() / b.mean() - 1)


@pytest.mark.parametrize("task", TASKS)
def test_fair_brightness(task):
    """Both labels have the same average brightness."""
    gap, error, _ = label_gap(task, np.asarray)
    assert gap < 4 * error


@pytest.mark.parametrize("task", ("lr", "ud", "rot", pytest.param("flow", marks=pytest.mark.xfail(
    strict=True, reason="known problem: contracting clips have more lit pixels, see DEVIATIONS.md"))))
def test_fair_lit_area(task):
    """Both labels have the same number of lit pixels, so counting them cannot give the answer."""
    gap, error, share = label_gap(task, np.abs)
    assert gap < 4 * error and share < 0.02


@pytest.mark.parametrize("task", TASKS)
def test_directions(task):
    """One dot per clip: from the first to the last frame it moves the way the label says."""
    clips, y = make_clips(800, "trained", task, 1.0, np.random.default_rng(12), dots=1)
    cx, cy = PLACES["trained"]
    checked = 0
    for clip, label in zip(clips, y):
        spots = [np.argwhere(frame) for frame in clip]
        if any(len(s) != 4 for s in spots):               # partly outside the circle at some moment
            continue
        path = np.array([s.mean(0)[::-1] for s in spots]) - 0.5 - (cx, cy)     # (8, 2) as x, y from the centre
        move = path[-1] - path[0]
        if np.abs(np.diff(path, axis=0)).max() > 4 or np.hypot(*path[0]) < 4:  # wrapped, or angle unclear
            continue
        x, z = path[0] / np.hypot(*path[0])
        expected = {"lr": (1, 0), "ud": (0, 1), "flow": (x, z), "rot": (-z, x)}[task]
        along = np.dot(move, expected) * (1 if label == 0 else -1)
        assert along > 0.9 * np.hypot(*move) and 12 < np.hypot(*move) < 16
        checked += 1
    assert checked > 100


def test_repeat():
    """The same seed gives the same clips."""
    one, two = (make_clips(5, "healthy", "flow", 0.3, np.random.default_rng(1)) for _ in range(2))
    assert np.array_equal(one[0], two[0]) and np.array_equal(one[1], two[1])
