"""Pilot estimates: the coherence for check E and the number of patients. Writes results/pilot/summary.json.

Only the spread of flow minus dots is used. Its average is never computed or printed here.
"""
import json

import numpy as np

import config as c
from src.run import read_rows

FOLDER = c.RESULTS / "pilot"


def matched_coherence(lr, flow):
    """Dots coherence that is about as hard as flow at 60%, from two mean curves -> (coherence, rule used)."""
    grid = np.array(c.HARDNESS_COHERENCES)
    lr, flow = np.asarray(lr, float), np.asarray(flow, float)
    target = flow[np.flatnonzero(grid == c.TRAIN_COHERENCE)[0]]
    if target <= c.CEILING:
        return float(grid[np.abs(lr - target).argmin()]), "same percent correct"
    level = [float(np.interp(75, np.maximum.accumulate(v), grid)) for v in (lr, flow)]     # coherence for 75% correct
    matched = c.TRAIN_COHERENCE * level[0] / level[1]
    return float(np.clip(round(20 * matched) / 20, 0.05, 1)), "same ratio of 75% thresholds"


def power(n, spread, difference, trials=2000, flips=1000, seed=0):
    """Share of made-up studies with n patients in which the sign-flip test gives p < 0.05."""
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, (flips, n)) * 2.0 - 1
    data = rng.normal(difference, spread, (trials, n))
    p = (1 + (np.abs(data @ signs.T) >= np.abs(data.sum(1))[:, None]).sum(1)) / (flips + 1)
    return float((p < c.ALPHA).mean())


def patients_needed(spread):
    """Smallest multiple of 10, and at least 30, that reaches the target power."""
    n = c.FEWEST_PATIENTS
    while power(n, spread, c.TARGET_DIFFERENCE) < c.TARGET_POWER and n < 500:
        n += 10
    return n


def spread_only():
    """Standard deviation over pilot patients of flow minus dots, averaged over the unpractised tasks."""
    rows = [r for r in read_rows(FOLDER / "pilot.jsonl") if r["seed"] in c.PILOT_PATIENTS]
    assert len(rows) == len(c.PILOT_PATIENTS), "some pilot patients are missing"
    d = [np.mean([np.mean(r["trained"][t]["flow"]) - np.mean(r["trained"][t]["dots"]) for t in c.UNPRACTISED]) for r in rows]
    return float(np.std(d, ddof=1))


if __name__ == "__main__":
    rows = [r["hardness"] for r in read_rows(FOLDER / "hardness.jsonl") if r["seed"] in c.PILOT_PATIENTS]
    assert len(rows) == len(c.PILOT_PATIENTS), "some pilot patients are missing"
    curves = {t: np.mean([r[t] for r in rows], 0).round(2).tolist() for t in c.PRACTISED.values()}
    coherence, rule = matched_coherence(curves["lr"], curves["flow"])
    out = {"patients": list(c.PILOT_PATIENTS), "coherences": c.HARDNESS_COHERENCES, "healthy_curves": curves,
           "check_e_coherence": coherence, "check_e_rule": rule}
    if (FOLDER / "pilot.jsonl").exists():
        sd = spread_only()
        n = patients_needed(sd)
        out |= {"spread": round(sd, 2), "patients_needed": n,
                "power": {str(k): {str(d): power(k, sd, d) for d in (1.5, 2.5)} for k in sorted({30, n})}}
    (FOLDER / "summary.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out))
