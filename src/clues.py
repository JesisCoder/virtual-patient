"""Can the label be guessed without seeing motion? Writes results/clues.json.

Each clue is fitted on one set of clips and scored on another. The first dots of this project, which failed, are
the positive control: the same test must find their fault.
"""
import json
from multiprocessing import Pool

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import COHERENCES, DOTS, FRAMES, PLACES, RADIUS, RESULTS, SETTLE, SIZE, SPEED, TASKS
from src.evaluate import new_readout
from src.model import features, load_net, s1_response
from src.stimuli import draw, make_clips

N_FIT, N_TEST = 4000, 4000
LIMIT = 3.5                                                # points from 50, more than 4 standard errors
HALF = 20                                                  # half the side of the examined square, in pixels
YY, XX = np.mgrid[-HALF:HALF, -HALF:HALF]
INSIDE = XX ** 2 + YY ** 2 < (RADIUS + 2) ** 2
CENTRE = XX ** 2 + YY ** 2 < RADIUS ** 2 / 2               # half of the area
REGIONS = {"centre": CENTRE, "edge": INSIDE & ~CENTRE, "left": INSIDE & (XX < 0), "right": INSIDE & (XX > 0),
           "top": INSIDE & (YY < 0), "bottom": INSIDE & (YY > 0)}


def old_clips(n, place, task, coherence, rng):
    """The discarded dots: straight paths, and dots that leave come back on the other side."""
    y = rng.integers(0, 2, n)
    pos = rng.uniform(-RADIUS, RADIUS, (n, DOTS, 2))
    around = np.arctan2(pos[..., 1], pos[..., 0])
    base = {"lr": 0 * around, "ud": 0 * around + np.pi / 2, "flow": around, "rot": around + np.pi / 2}[task]
    signal = rng.random((n, DOTS)) < coherence
    angle = np.where(signal, base + np.pi * y[:, None], rng.uniform(0, 2 * np.pi, (n, DOTS)))
    step = SPEED * np.stack([np.cos(angle), np.sin(angle)], -1)
    path = np.stack([(pos + step * t + RADIUS) % (2 * RADIUS) - RADIUS for t in range(FRAMES)], 1)
    clips = draw(path + 0.5, place, rng.choice([-1.0, 1.0], (n, DOTS)))
    cx, cy = PLACES[place]
    rows, cols = np.mgrid[:SIZE, :SIZE]
    return clips * ((cols - cx) ** 2 + (rows - cy) ** 2 < RADIUS ** 2), y


def lit_patches(maker, n, task, coherence, rng):
    """Lit pixels around the trained place (n, 8, 40, 40) as 0 or 1, and labels. Made in parts to save memory."""
    cx, cy = PLACES["trained"]
    parts = [maker(500, "trained", task, coherence, rng) for _ in range(n // 500)]
    lit = [x[:, :, cy - HALF:cy + HALF, cx - HALF:cx + HALF] != 0 for x, _ in parts]
    return np.concatenate(lit), np.concatenate([y for _, y in parts])


def clue_tables(lit):
    """Lit pixels (n, 8, 40, 40) -> {clue: (table (n, columns), kind of guesser)}."""
    count = lit.sum((2, 3)).astype(float)                                              # (n, 8)
    density = np.stack([lit[:, :, r].mean(2) for r in REGIONS.values()], 2)            # (n, 8, 6)
    blocks = lit.reshape(len(lit), FRAMES, 10, 4, 10, 4).mean((3, 5)).reshape(len(lit), FRAMES, 100)
    tables = {"lit pixels, all frames": np.hstack([count, np.diff(count)]),
              "average picture": blocks.mean(1), "density, average of frames": density.mean(1), "density, last minus first": density[:, -1] - density[:, 0]}
    for t in range(FRAMES):
        tables[f"picture, frame {t + 1}"] = blocks[:, t]
        tables[f"density, frame {t + 1}"] = density[:, t]
    for i, name in enumerate(REGIONS):
        tables[f"density, {name} only"] = density[:, :, i].mean(1, keepdims=True)
    return tables


def guessers():
    """A straight-line guesser and one that can also use curved and combined clues."""
    return {"linear": make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
            "trees": HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=8, random_state=0)}


def percent(maker, task, coherence, seed, n_fit=N_FIT, n_test=N_TEST):
    """Percent correct of every guesser on every clue, on clips not used for fitting."""
    rng = np.random.default_rng([seed, TASKS.index(task), round(100 * coherence)])
    fit, y_fit = lit_patches(maker, n_fit, task, coherence, rng)
    test, y_test = lit_patches(maker, n_test, task, coherence, rng)
    fit, test = clue_tables(fit), clue_tables(test)
    return {f"{clue} ({name})": round(100 * float((g.fit(fit[clue], y_fit).predict(test[clue]) == y_test).mean()), 2)
            for clue in fit for name, g in guessers().items()}


def shuffled_scores(net, task, seed, n_fit=600, n_test=2000):
    """Healthy network without noise at 100% coherence -> percent correct on normal and on frame-shuffled clips.

    "old readout" was fitted on normal clips, "new readout" on shuffled ones.
    """
    rng = np.random.default_rng([seed, TASKS.index(task)])
    whole = torch.ones(28, 28)
    data = {}
    for shuffled in (False, True):
        sets = []
        for n in (n_fit, n_test):
            parts = []
            for _ in range(n // 200):
                clips, y = make_clips(200, "healthy", task, 1.0, rng)
                if shuffled:
                    clips = np.stack([clip[rng.permutation(FRAMES)] for clip in clips])
                h = s1_response(net, clips, "healthy")
                parts.append((features(net, h, "healthy", whole, 0.0, torch.Generator()).numpy(), y))
            sets.append(tuple(np.concatenate(p) for p in zip(*parts)))
        data[shuffled] = sets
    readout = {s: new_readout().fit(*data[s][0]) for s in data}
    score = lambda fitted, shown: round(100 * float(readout[fitted].score(*data[shown][1])), 2)
    return {"normal": score(False, False), "shuffled, old readout": score(False, True),
            "shuffled, new readout": score(True, True)}


def one_cell(cell):
    """One task at one coherence, for the new or the old dots."""
    kind, task, coherence = cell
    if kind == "new_dots":
        return percent(make_clips, task, coherence, 5000)
    return percent(old_clips, task, coherence, 5000, 1000, 1000)


def summary(scores):
    """Largest distance from 50 and where it is."""
    worst = max(scores, key=lambda k: abs(scores[k] - 50))
    return {"tests": len(scores), "average": round(float(np.mean(list(scores.values()))), 2),
            "worst": scores[worst], "worst_clue": worst}


def save(out):
    """Write the results so far."""
    (RESULTS / "clues.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out = {"limit": LIMIT, "n_fit": N_FIT, "n_test": N_TEST, "settling_steps": SETTLE, "new_dots": {}, "old_dots": {}}
    cells = [("new_dots", t, k) for t in TASKS for k in COHERENCES] + [("old_dots", "flow", k) for k in COHERENCES]
    with Pool(2) as pool:
        for (kind, task, coherence), scores in zip(cells, pool.imap(one_cell, cells)):
            key = f"{task} {round(100 * coherence)}%"
            out[kind][key] = scores
            print(kind, key, summary(scores), flush=True)
    save(out)
    torch.set_num_threads(4)
    net = load_net()
    out["shuffled_frames"] = {task: shuffled_scores(net, task, 5000) for task in TASKS}
    print("shuffled frames", out["shuffled_frames"])
    every = {f"{k}: {c}": v for k, d in out["new_dots"].items() for c, v in d.items()}
    out["summary"] = summary(every)
    out["passed"] = bool(all(abs(v - 50) < LIMIT for v in every.values()) and all(
        45 <= v <= 55 for d in out["shuffled_frames"].values() for k, v in d.items() if k != "normal"))
    save(out)
    print("ALL", out["summary"], "passed:", out["passed"])
