"""The five gates on the debug patients. Writes results/debug/gates.json."""
import json

import numpy as np

import config as c
from src.run import read_rows

FOLDER = c.RESULTS / "debug"


def load(stage):
    """All debug patients of one stage."""
    rows = [r for r in read_rows(FOLDER / f"{stage}.jsonl") if r["seed"] in c.DEBUG_PATIENTS]
    assert len(rows) == len(c.DEBUG_PATIENTS), f"debug patients are missing in {stage}"
    return rows


if __name__ == "__main__":
    damage, main, far = load("damage"), load("main"), load("far")
    for stage in ("spread", *c.CHECKS):
        load(stage)
    after = [round(float(np.mean([r["levels"][str(s)]["after"] for r in damage])), 1) for s in c.DAMAGE_LEVELS]
    cell = lambda place, task, copy: round(float(np.mean([r[place][task][copy] for r in main])), 1)
    practised = {t: {k: cell("trained", t, k) for k in ("none", f"sham_{n}", n)} for n, t in c.PRACTISED.items()}
    healthy = {t: cell("healthy", t, "none") for t in c.TASKS}
    gates = {"1 nothing spared is guessing": 45 <= after[0] <= 55,
             "2 more spared is better": bool((np.diff(after) > 0).all()),
             "3 practice beats sham": all(practised[t][n] > practised[t][f"sham_{n}"] for n, t in c.PRACTISED.items()),
             "4 healthy side above 80": min(healthy.values()) > 80,
             "5 far place unchanged": all(r["far"][t][n] == r["far"][t]["none"] for r in far for n, t in c.PRACTISED.items())}
    out = {"gates": gates, "after": after, "practised": practised, "healthy": healthy}
    (FOLDER / "gates.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out))
