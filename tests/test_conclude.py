"""The conclusion rules on made-up results, one for each row of the table."""
import numpy as np
import pytest

import config as c
from src.conclude import NO_CARRY, conclude
from src.pilot import matched_coherence, patients_needed, power


def made_up(lead, noise, check_leads, sham_gap=6.0, room=30.0):
    """All stages for the final patients, with a chosen lead of flow over dots in points."""
    rng = np.random.default_rng(3)
    four = lambda mean: (mean + rng.normal(0, noise) * np.ones(4)).tolist()
    data = {k: [] for k in ("main", "damage", "spread", *c.CHECKS)}
    for seed in c.FINAL_PATIENTS:
        copies = lambda gap: {"none": four(60), "sham_dots": four(62), "sham_flow": four(62), "dots": four(62 + sham_gap),
                              "flow": four(62 + sham_gap + gap), "dots_shared": four(65), "flow_shared": four(65)}
        data["main"].append({"seed": seed, "trained": {t: copies(lead) for t in c.TASKS},
                             "healthy": {t: {"none": four(60 + room)} for t in c.TASKS},
                             "window_gains": {k: {"alive": 1.1, "dead": 0.9} for k in ("sham_dots", "sham_flow", "dots", "flow")}})
        data["damage"].append({"seed": seed, "levels": {str(s): {k: four(60) for k in ("before", "after", "healthy")}
                                                        for s in c.DAMAGE_LEVELS}})
        data["spread"].append({"seed": seed, **{p: {t: copies(0) for t in ("lr", "flow")} for p in c.SPREAD_PLACES}})
        for check, gap in zip(c.CHECKS, check_leads):
            data[check].append({"seed": seed, "trained": {t: copies(gap) for t in c.UNPRACTISED}})
    return data


@pytest.mark.parametrize("row, text, case", [
    (1, "too small to matter", dict(lead=1.0, noise=0.5, check_leads=[1] * 5)),
    (2, "depends on the settings. The settings are: B: noise at 3.", dict(lead=8, noise=1, check_leads=[8, -8, 8, 8, 8])),
    (3, "flow training carries over better", dict(lead=8, noise=1, check_leads=[8, 8, 8, 8, 0])),
    (3, "dots training carries over better", dict(lead=-8, noise=1, check_leads=[-8] * 5, sham_gap=12)),
    (4, "not confirmed by enough checks", dict(lead=8, noise=1, check_leads=[8, 8, 8, 0, 0])),
    (5, "practically equal for unpractised tasks. Checks whose interval excludes zero: A: 30% spared.",
     dict(lead=0, noise=1, check_leads=[8, 0, 0, 0, 0])),
    (6, "do not settle", dict(lead=0, noise=20, check_leads=[0] * 5))])
def test_rows(row, text, case):
    """Each made-up study reaches the row it was built for."""
    if row in (4, 5):                                      # zero leads: remove chance differences exactly
        data = made_up(**case)
        for check, gap in zip(c.CHECKS, case["check_leads"]):
            if gap == 0:
                for i, r in enumerate(data[check]):
                    for t in c.UNPRACTISED:
                        r["trained"][t]["flow"] = [v + (-1) ** i for v in r["trained"][t]["dots"]]
        if row == 5:
            for i, r in enumerate(data["main"]):
                for t in c.UNPRACTISED:
                    r["trained"][t]["flow"] = [v + (-1) ** i for v in r["trained"][t]["dots"]]
    else:
        data = made_up(**case)
    result = conclude(data)["conclusion"]
    assert result["row"] == row and text in result["text"]
    assert (NO_CARRY in result["text"]) == (not any(result["beats_sham"]))


def test_no_carry():
    """If neither training beats its sham, the extra sentence appears."""
    data = made_up(0, 1, [0] * 5)
    for i, r in enumerate(data["main"]):
        for t in c.UNPRACTISED:
            for name in ("dots", "flow"):
                r["trained"][t][name] = [v + (-1) ** i for v in r["trained"][t][f"sham_{name}"]]
    assert NO_CARRY in conclude(data)["conclusion"]["text"]


def test_pilot_rules():
    """The matching rule, and a power value that can be checked by hand."""
    curve = np.array([50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 99.0])
    assert matched_coherence(curve, curve) == (0.6, "same percent correct")
    easy = np.array([75, 80, 85, 90, 95, 98, 99, 99, 99, 99, 99.0])
    assert matched_coherence(curve, easy) == (1.0, "same ratio of 75% thresholds")
    assert abs(power(30, 3.1, 1.5) - 0.74) < 0.05
    assert patients_needed(1.0) == 30
