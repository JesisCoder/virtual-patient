"""All experiments. One line per patient goes to results/<stage>.jsonl, and finished patients are skipped.

  python -m src.run --stage main --patients 200-229
  python -m src.run --stage all --quick
"""
import argparse
import json
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

import config as c
from src.evaluate import before_and_after, clip_features, make_test, new_readout, score
from src.model import load_net, s1_response, start_patient
from src.stimuli import make_clips
from src.train import train_all

FULL = {"n_train": c.TRAIN_CLIPS, "n_fit": c.FIT_CLIPS, "n_test": c.TEST_CLIPS, "passes": c.PASSES}
QUICK = {"n_train": 60, "n_fit": 40, "n_test": 80, "passes": 1}
STAGES = ("damage", "main", "spread", *c.CHECKS)
EXTRA = ("far", "pilot", "hardness")                       # gate 5 and the two pilots, never part of "all"


def score_copies(net, seed, place, task, mask, noise, gains, sizes):
    """Every copy on one test -> {copy: four scores}. The clips exist only inside this function."""
    test = make_test(net, seed, place, task, sizes["n_fit"], sizes["n_test"])
    return {copy: score(net, test, seed, place, mask, noise, gain) for copy, gain in gains.items()}


def window_gains(gains, mask):
    """Average gain at living and dead places inside the 9 x 9 readout window of the trained place."""
    cx, cy = (v // 4 for v in c.PLACES["trained"])
    rows, cols = slice(cy - 4, cy + 5), slice(cx - 4, cx + 5)
    alive = mask[rows, cols] == 1
    out = {}
    for copy, gain in gains.items():
        if gain is not None and gain.shape[-1] > 1:
            g = gain[0, :, 0, rows, cols].mean(0)          # (9, 9), averaged over the 64 channels
            out[copy] = {"alive": g[alive].mean().item() if alive.any() else None, "dead": g[~alive].mean().item()}
    return out


def run_damage(net, seed, sizes):
    """Before, after and healthy scores on `lr` for each share of spared places."""
    patients = {spared: start_patient(net, seed, spared) for spared in c.DAMAGE_LEVELS}
    sides = []
    for place in ("healthy", "trained"):                   # one test in memory at a time
        test = make_test(net, seed, place, "lr", sizes["n_fit"], sizes["n_test"])
        sides.append({})
        for spared, (mask, noise) in patients.items():
            f_fit, f_test = clip_features(net, test, seed, place, mask, noise)
            sides[-1][spared] = (f_fit, test[1], f_test, test[3])
        del test
    return {"levels": {str(spared): before_and_after(sides[0][spared], sides[1][spared]) for spared in patients}}


def run_main(net, seed, sizes):
    """All copies on all tasks at the trained place, and `none` at the healthy place."""
    mask, noise = start_patient(net, seed)
    gains = train_all(net, seed, mask, noise, c.COPIES, sizes["passes"], n=sizes["n_train"])
    trained = {t: score_copies(net, seed, "trained", t, mask, noise, gains, sizes) for t in c.TASKS}
    healthy = {t: score_copies(net, seed, "healthy", t, mask, noise, {"none": None}, sizes) for t in c.TASKS}
    return {"trained": trained, "healthy": healthy, "window_gains": window_gains(gains, mask)}


def run_places(net, seed, sizes, places, copies):
    """Copies tested on the task they practised, at several places -> {place: {task: {copy: scores}}}."""
    mask, noise = start_patient(net, seed)
    gains = train_all(net, seed, mask, noise, copies, sizes["passes"], n=sizes["n_train"])
    out = {}
    for place in places:
        out[place] = {}
        for name, task in c.PRACTISED.items():
            chosen = {k: g for k, g in gains.items() if k == "none" or k.startswith(name)}
            out[place][task] = score_copies(net, seed, place, task, mask, noise, chosen, sizes)
    return out


def run_check(net, seed, sizes, spared=c.SPARED, noise_level=c.NOISE, patchy=False, passes=None,
              dots_coherence=c.TRAIN_COHERENCE):
    """The main comparison with one setting changed."""
    mask, noise = start_patient(net, seed, spared, noise_level, patchy)
    passes = sizes["passes"] * (passes // c.PASSES if passes else 1)       # keeps --quick quick
    gains = train_all(net, seed, mask, noise, ("none", "dots", "flow"), passes, dots_coherence, sizes["n_train"])
    return {"trained": {t: score_copies(net, seed, "trained", t, mask, noise, gains, sizes) for t in c.UNPRACTISED}}


def run_hardness(net, seed, sizes):
    """Pilot: percent correct of the healthy side on `lr` and `flow` at many coherences."""
    mask, noise = start_patient(net, seed)
    out = {}
    for task in c.PRACTISED.values():
        rng = np.random.default_rng([seed, 4, c.TASKS.index(task)])
        fit, y_fit = make_clips(sizes["n_fit"], "healthy", task, c.FIT_COHERENCE, rng)
        n = sizes["n_test"] // 4                           # clips per coherence
        test, y = make_clips(n * len(c.HARDNESS_COHERENCES), "healthy", task, np.repeat(c.HARDNESS_COHERENCES, n), rng)
        pack = (s1_response(net, fit, "healthy"), y_fit, s1_response(net, test, "healthy"), y)
        f_fit, f_test = clip_features(net, pack, seed, "healthy", mask, noise)
        right = new_readout().fit(f_fit, y_fit).predict(f_test) == y
        out[task] = (100 * right.reshape(-1, n).mean(1)).tolist()
    return {"hardness": out}


def run_patient(net, stage, seed, sizes):
    """One patient in one stage -> one dictionary."""
    if stage == "damage":
        row = run_damage(net, seed, sizes)
    elif stage == "main":
        row = run_main(net, seed, sizes)
    elif stage == "spread":
        row = run_places(net, seed, sizes, c.SPREAD_PLACES, ("none", "dots", "flow", "dots_shared", "flow_shared"))
    elif stage == "far":
        row = run_places(net, seed, sizes, ("far",), ("none", "dots", "flow"))
    elif stage == "hardness":
        row = run_hardness(net, seed, sizes)
    else:                                                  # "pilot" is the main comparison with nothing changed
        row = run_check(net, seed, sizes, **c.CHECKS.get(stage, {}))
    return {"seed": seed, "stage": stage, **row}


def read_rows(path):
    """Finished patients in a file. A last line cut off by a crash is removed from the file."""
    if not Path(path).exists():
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = []
    for number, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines) - 1:
                raise
            Path(path).write_text("".join(x + "\n" for x in lines[:-1]), encoding="utf-8")
    return rows


def run_stage(net, stage, seeds, folder, sizes):
    """Run one stage and add one line per new patient."""
    path = Path(folder) / f"{stage}.jsonl"
    done = {row["seed"] for row in read_rows(path)}
    for count, seed in enumerate(seeds, 1):
        if seed not in done:
            row = run_patient(net, stage, seed, sizes)
            with open(path, "a", encoding="utf-8", newline="\n") as file:
                file.write(json.dumps(row) + "\n")
                file.flush()
                os.fsync(file.fileno())
        print(f"{stage}: patient {seed} {'already done' if seed in done else 'done'} ({count}/{len(seeds)})", flush=True)


def seed_list(text):
    """'200-229' or '200' -> list of seeds."""
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("all", *EXTRA, *STAGES))
    ap.add_argument("--patients", default="100-104", type=seed_list)
    ap.add_argument("--out", default=str(c.RESULTS))
    ap.add_argument("--threads", type=int, default=c.THREADS)
    ap.add_argument("--quick", action="store_true", help="2 patients and few clips, in a temporary folder")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.set_num_threads(a.threads)
    if a.quick:
        a.patients, a.out = a.patients[:2], tempfile.mkdtemp(prefix="virtual-patient-")
        print("quick results go to", a.out)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    net = load_net()
    for stage in STAGES if a.stage == "all" else (a.stage,):
        run_stage(net, stage, a.patients, a.out, QUICK if a.quick else FULL)
