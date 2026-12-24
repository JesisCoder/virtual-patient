"""Applies the rules in PLAN.md to the final patients and writes results/conclusion.json."""
import json

import numpy as np

import config as c
from src.run import STAGES, read_rows
from src.stats import bootstrap, bootstrap_ratio, holm, sign_flip

ROW_TEXT = {
    1: "In this model there is a consistent difference, but it is too small to matter by my limit.",
    2: "In this model the answer depends on the settings.",
    3: "In this model, {winner} training carries over better to unpractised motion tasks.",
    4: "Found with the main settings, but not confirmed by enough checks.",
    5: "In this model the two trainings are practically equal for unpractised tasks.",
    6: "The data do not settle the question."}
NO_CARRY = "Neither training was shown to carry over, so the comparison says little."


def load(stage, folder=c.RESULTS):
    """Rows of all final patients, in order. Stops if any patient is missing or doubled."""
    rows = {}
    for row in read_rows(folder / f"{stage}.jsonl"):
        if row["seed"] in c.FINAL_PATIENTS:
            assert row["seed"] not in rows, f"patient {row['seed']} is twice in {stage}"
            rows[row["seed"]] = row
    missing = [s for s in c.FINAL_PATIENTS if s not in rows]
    assert not missing, f"{stage} lacks patients {missing}"
    return [rows[s] for s in c.FINAL_PATIENTS]


def scores(rows, place, copy, tasks):
    """One number per patient: the mean over coherences and over the given tasks."""
    return np.array([np.mean([np.mean(r[place][t][copy]) for t in tasks]) for r in rows])


def describe(differences):
    """Mean difference with its 95% interval."""
    return {"mean": float(np.mean(differences)), "ci95": bootstrap(differences)}


def excludes_zero(ci):
    """True if the whole interval is on one side of zero."""
    return ci[0] > 0 or ci[1] < 0


def verdict(main, limit, checks, secondary):
    """The first fitting row of the conclusion table. All inputs are the dictionaries saved in the result file."""
    significant = main["p"] < c.ALPHA
    inside = -limit < main["ci90"][0] and main["ci90"][1] < limit
    clear = {k: v for k, v in checks.items() if excludes_zero(v["ci95"])}
    supports = [k for k, v in clear.items() if np.sign(v["mean"]) == np.sign(main["mean"])]
    contradicts = [k for k in clear if k not in supports]
    if significant and inside:
        row, named = 1, []
    elif significant and contradicts:
        row, named = 2, contradicts
    elif significant:
        row, named = (3 if len(supports) >= c.CHECKS_NEEDED else 4), []
    elif inside:
        row, named = 5, list(clear)
    else:
        row, named = 6, []
    text = ROW_TEXT[row].format(winner="flow" if main["mean"] > 0 else "dots")
    if named:
        text += (" The settings are: " if row == 2 else " Checks whose interval excludes zero: ") + \
            "; ".join(c.CHECK_NAMES[k] for k in named) + "."
    beats = [secondary[k]["p_holm"] < c.ALPHA and secondary[k]["mean"] > 0 for k in ("dots_vs_sham", "flow_vs_sham")]
    if not any(beats):
        text += " " + NO_CARRY
    return {"row": row, "text": text, "supports": supports, "contradicts": contradicts, "beats_sham": beats}


def spread_curves(rows):
    """Gain at each distance and the share left, for each trained copy. Descriptive only."""
    out = {}
    for name, task in c.PRACTISED.items():
        for copy in (name, f"{name}_shared"):
            gain = {p: scores(rows, p, copy, [task]) - scores(rows, p, "none", [task]) for p in c.SPREAD_PLACES}
            out[copy] = {str(px): {"degrees": px / c.PIXELS_PER_DEGREE, "gain": describe(gain[p]),
                                   "share": float(gain[p].mean() / gain["trained"].mean()),
                                   "share_ci95": bootstrap_ratio(gain[p], gain["trained"])}
                         for p, px in c.SPREAD_PLACES.items()}
    return out


def conclude(data):
    """data: {stage: rows of the final patients} -> everything reported in the README."""
    rows, u = data["main"], c.UNPRACTISED
    minus = lambda a, b, tasks, r=rows: scores(r, "trained", a, tasks) - scores(r, "trained", b, tasks)
    d = minus("flow", "dots", u)
    main = {**describe(d), "ci90": bootstrap(d, 0.90), "p": sign_flip(d), "sd": float(d.std(ddof=1)),
            "patients_flow_ahead": int((d > 0).sum()), "patients": len(d)}
    room = float(np.mean(scores(rows, "healthy", "none", u) - scores(rows, "trained", "none", u)))
    pairs = {"dots_vs_sham": minus("dots", "sham_dots", u), "flow_vs_sham": minus("flow", "sham_flow", u),
             "flow_vs_dots_ud": minus("flow", "dots", ["ud"]), "flow_vs_dots_rot": minus("flow", "dots", ["rot"])}
    raw = [sign_flip(x) for x in pairs.values()]
    secondary = {k: {**describe(x), "p": p, "p_holm": q} for (k, x), p, q in zip(pairs.items(), raw, holm(raw))}
    checks = {k: describe(minus("flow", "dots", u, data[k])) for k in c.CHECKS}
    limit = c.EQUAL_SHARE * room
    damage = {str(s): {k: describe([np.mean(r["levels"][str(s)][k]) for r in data["damage"]])
                       for k in ("before", "after", "healthy")} for s in c.DAMAGE_LEVELS}
    table = {t: {k: describe(scores(rows, "trained", k, [t])) for k in c.COPIES}
             | {"healthy": describe(scores(rows, "healthy", "none", [t]))} for t in c.TASKS}
    unpractised = {k: describe(scores(rows, "trained", k, u)) for k in c.COPIES}
    gains = {k: {w: float(np.mean([r["window_gains"][k][w] for r in rows if r["window_gains"][k][w] is not None]))
                 for w in ("alive", "dead")} for k in ("sham_dots", "sham_flow", "dots", "flow")}
    return {"conclusion": verdict(main, limit, checks, secondary), "main": main, "room": room, "limit": limit,
            "secondary": secondary, "checks": checks, "unpractised": unpractised, "tasks": table, "damage": damage,
            "window_gains": gains, "spread": spread_curves(data["spread"])}


if __name__ == "__main__":
    result = conclude({stage: load(stage) for stage in STAGES})
    (c.RESULTS / "conclusion.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("conclusion", "main", "limit", "secondary", "checks")}, indent=1))
