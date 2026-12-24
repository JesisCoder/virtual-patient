"""The moving dots."""
import numpy as np
import pytest

from config import PLACES, RADIUS, SPEED, TASKS
from src.clues import guessers, lit_patches, old_clips, percent, shuffled_scores
from src.model import load_net
from src.stimuli import draw, make_clips, move_dots


@pytest.mark.parametrize("task", TASKS)
def test_fair_brightness(task):
    """Both labels have the same average brightness and the same number of lit pixels."""
    clips, y = make_clips(1000, "trained", task, 1.0, np.random.default_rng(11))
    for values in (clips.mean((1, 2, 3), dtype=float), np.abs(clips).mean((1, 2, 3), dtype=float)):
        a, b = values[y == 0], values[y == 1]
        assert abs(a.mean() - b.mean()) < 4 * np.sqrt(a.var() / len(a) + b.var() / len(b))
    assert abs(a.mean() / b.mean() - 1) < 0.02


@pytest.mark.parametrize("task", TASKS)
def test_directions(task):
    """At 100% coherence every dot follows its label in every step, except in the step where it restarts."""
    path, restarts, y = move_dots(500, task, 1.0, np.random.default_rng(12))
    assert ((path ** 2).sum(-1) < RADIUS ** 2).all()       # every dot is visible in every frame
    start, move = path[:, :-1], np.diff(path, axis=1)      # (500, 7, 40, 2)
    middle = start + move / 2                              # judged half-way through the step
    x, z = middle[..., 0], middle[..., 1]
    right_way = {"lr": move[..., 0], "ud": move[..., 1], "flow": move[..., 0] * x + move[..., 1] * z,
                 "rot": move[..., 1] * x - move[..., 0] * z}[task] * np.where(y == 0, 1, -1)[:, None, None]
    assert (right_way[~restarts] > 0).all()
    length = np.hypot(move[..., 0], move[..., 1])[~restarts]
    assert (length < SPEED + 1e-6).all() and (length > 0.9 * SPEED).mean() > 0.97
    first, last = np.hypot(*np.moveaxis(start, -1, 0)), np.hypot(*np.moveaxis(path[:, 1:], -1, 0))
    if task == "rot":                                      # pure turning: no dot moves in or out
        assert np.allclose(first, last) and not restarts.any()
    else:                                                  # a dot restarts only when its next step leaves the circle
        assert 0 < restarts.mean() < 0.3
        edge = np.where((y == 0)[:, None, None, None], start, path[:, 1:])
        r = np.hypot(edge[..., 0], edge[..., 1])[restarts]
        assert (r >= RADIUS - SPEED - 1e-6).all()


@pytest.mark.parametrize("task", TASKS)
def test_drawing(task):
    """The lit pixels are exactly the whole 2 x 2 squares of the dots."""
    path, _, _ = move_dots(20, task, 0.6, np.random.default_rng(13))
    clips = draw(path, "trained", np.ones((20, 40)))
    cx, cy = PLACES["trained"]
    for n in range(20):
        for t in range(8):
            corners = np.round(path[n, t] - 0.5 + (cx, cy)).astype(int)
            squares = {(px + dx, py + dy) for px, py in corners.tolist() for dx in (0, 1) for dy in (0, 1)}
            assert {(px, py) for py, px in np.argwhere(clips[n, t]).tolist()} == squares


@pytest.mark.parametrize("task", TASKS)
def test_settled(task):
    """The spread of the dots no longer changes between the first and the last frame of label 0."""
    path, _, y = move_dots(4000, task, 1.0, np.random.default_rng(14))
    path = path[y == 0]
    for values in (path[..., 0], path[..., 1], (path ** 2).sum(-1)):
        change = values[:, -1].mean(1) - values[:, 0].mean(1)                          # one number per clip
        assert abs(change.mean()) < 4 * change.std() / len(change) ** 0.5 + 1e-9


@pytest.mark.parametrize("task", TASKS)
def test_static_pictures(task):
    """At 100% coherence, lit counts, the first frame, the last frame and the average picture score 45 to 55%."""
    rng = np.random.default_rng(15)
    (fit, y_fit), (test, y_test) = (lit_patches(make_clips, n, task, 1.0, rng) for n in (2000, 2000))
    clues = {"count": lambda x: x.sum((2, 3)), "first": lambda x: x[:, 0].reshape(len(x), -1),
             "last": lambda x: x[:, -1].reshape(len(x), -1), "average": lambda x: x.mean(1).reshape(len(x), -1)}
    for name, clue in clues.items():
        for kind, guess in guessers().items():
            if kind == "linear" or name == "count":        # trees on whole pictures are part of src/clues.py
                guess.fit(clue(fit).astype(np.float32), y_fit)
                assert 45 <= 100 * guess.score(clue(test).astype(np.float32), y_test) <= 55, (name, kind)


@pytest.mark.parametrize("task", TASKS)
def test_shuffled_frames(task):
    """At 100% coherence the healthy network reads normal clips, but not clips with shuffled frames."""
    scores = shuffled_scores(load_net(), task, 7100)
    assert scores["normal"] > 80
    assert 45 <= scores["shuffled, old readout"] <= 55 and 45 <= scores["shuffled, new readout"] <= 55


def test_clues():
    """The clue test stays near 50% on these dots and finds the fault of the old ones."""
    new = percent(make_clips, "flow", 1.0, 7000, 1000, 1000)
    old = percent(old_clips, "flow", 1.0, 7000, 1000, 1000)
    assert max(abs(v - 50) for v in new.values()) < 7.5
    assert old["lit pixels, all frames (linear)"] > 90


def test_repeat():
    """The same seed gives the same clips."""
    one, two = (make_clips(5, "healthy", "flow", 0.3, np.random.default_rng(1)) for _ in range(2))
    assert np.array_equal(one[0], two[0]) and np.array_equal(one[1], two[1])
