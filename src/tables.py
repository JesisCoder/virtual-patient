"""The result tables of the README, built from results/conclusion.json. `tests/test_readme.py` compares them."""
import json

import config as c

TASKS = {"lr": "left/right", "flow": "expanding/contracting", "ud": "up/down", "rot": "rotation"}
SECONDARY = {"dots_vs_sham": "dots minus its sham, both unpractised tasks", "flow_vs_sham": "flow minus its sham, both unpractised tasks",
             "flow_vs_dots_ud": "flow minus dots, up/down only", "flow_vs_dots_rot": "flow minus dots, rotation only"}


def load_result():
    """The saved conclusion."""
    return json.loads((c.RESULTS / "conclusion.json").read_text(encoding="utf-8"))


def change(stat):
    """Mean difference and its 95% interval as two table cells."""
    return f"{stat['mean']:+.2f} | {stat['ci95'][0]:+.2f} to {stat['ci95'][1]:+.2f}"


def p_text(p):
    """A p value in words that fit 100,000 random flips."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def task_table(result):
    """Percent correct for every task and the main copies."""
    copies = ("none", "sham_dots", "sham_flow", "dots", "flow", "healthy")
    lines = ["| Task | No training | Sham dots | Sham flow | Dots | Flow | Healthy side |", "| --- " * 7 + "|"]
    return lines + [f"| {name} | " + " | ".join(f"{result['tasks'][t][k]['mean']:.1f}" for k in copies) + " |"
                    for t, name in TASKS.items()]


def check_table(result):
    """Flow minus dots under the main settings and each check."""
    word = lambda k: "supports" if k in result["conclusion"]["supports"] else \
        "contradicts" if k in result["conclusion"]["contradicts"] else "unclear"
    lines = ["| Settings | Flow minus dots | 95% interval | Main result |", "| --- " * 4 + "|",
             f"| Main | {change(result['main'])} | |"]
    return lines + [f"| {c.CHECK_NAMES[k]} | {change(result['checks'][k])} | {word(k)} |" for k in c.CHECKS]


def secondary_table(result):
    """The four secondary tests."""
    lines = ["| Secondary test | Difference | 95% interval | p after Holm |", "| --- " * 4 + "|"]
    return lines + [f"| {name} | {change(result['secondary'][k])} | {p_text(result['secondary'][k]['p_holm'])} |"
                    for k, name in SECONDARY.items()]


if __name__ == "__main__":
    for table in (task_table, check_table, secondary_table):
        print("\n".join(table(load_result())) + "\n")
