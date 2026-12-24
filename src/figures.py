"""Every figure, drawn from results/ only."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as c
from src.conclude import load, scores
from src.stimuli import make_clips, patch_frames, save_all_gifs, save_gif

BLUE, ORANGE, INK, GREY, AQUA = "#257de0", "#f47230", "#191919", "#666666", "#00b894"
COLOUR = {"none": GREY, "sham_dots": "#84b9f3", "sham_flow": "#f7b48f", "dots": BLUE, "flow": ORANGE,
          "dots_shared": BLUE, "flow_shared": ORANGE, "healthy": INK}
NAME = {"none": "no training", "sham_dots": "sham\ndots", "sham_flow": "sham\nflow", "dots": "dots\ntraining",
        "flow": "flow\ntraining", "dots_shared": "dots,\nshared", "flow_shared": "flow,\nshared", "healthy": "healthy\nside"}
TASK_NAME = {"lr": "Left or right", "ud": "Up or down", "flow": "Expanding or contracting",
             "rot": "Clockwise or anticlockwise"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "text.color": INK,
                     "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 100, "savefig.dpi": 160})


def spots(ax, x, values, colour, width=0.1):
    """One small dot per patient, spread sideways in a fixed pattern."""
    side = np.linspace(-width, width, len(values))[np.random.default_rng(0).permutation(len(values))]
    ax.scatter(x + side, values, s=11, color=colour, alpha=0.4, linewidths=0, zorder=2)


def average(ax, x, stat, colour, size=8):
    """Mean with its 95% interval."""
    low, high = stat["ci95"]
    ax.plot([x, x], [low, high], color=INK, lw=2, zorder=4)
    ax.plot(x, stat["mean"], "o", ms=size, color=colour, mec="white", mew=1.5, zorder=5)


def guessing(ax, x=0.995):
    """Mark 50% as guessing."""
    ax.axhline(50, color="#999999", lw=1, ls=":", zorder=1)
    ax.text(x, 50.4, "guessing", transform=ax.get_yaxis_transform(), ha="right", va="bottom", color=GREY, fontsize=9)


def finish(fig, name):
    """Save one figure."""
    fig.savefig(c.FIGURES / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def damage_figure(result):
    """Figure 1: percent correct against the share of spared places."""
    rows = load("damage")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.array([100 * s for s in c.DAMAGE_LEVELS])
    styles = {"healthy": (INK, "healthy side", -0.7), "after": (BLUE, "after: new readout\nfitted at the damaged place", 0),
              "before": (ORANGE, "before: healthy side's readout\nused at the damaged place", 0.7)}
    for key, (colour, label, shift) in styles.items():
        stats = [result["damage"][str(s)][key] for s in c.DAMAGE_LEVELS]
        ax.plot(x + shift, [s["mean"] for s in stats], color=colour, lw=2, zorder=3)
        for place, level, stat in zip(x + shift, c.DAMAGE_LEVELS, stats):
            spots(ax, place, [np.mean(r["levels"][str(level)][key]) for r in rows], colour, 0.25)
            average(ax, place, stat, colour)
        ax.text(x[-1] + 2, stats[-1]["mean"], label, va="center", fontsize=9)
    guessing(ax, 0.985)
    ax.set(xlabel="Share of V1-like places spared (%)", ylabel="Percent correct, left or right", xticks=x, xlim=(-2, 52),
           title="Damage and recovery with a new readout, no training of the gains")
    finish(fig, "figure1_damage")


def main_figure(result):
    """Figure 2: average score on the two unpractised tasks, with lines joining the same patient."""
    rows, copies = load("main"), ("none", "sham_dots", "sham_flow", "dots", "flow")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    values = np.array([scores(rows, "trained", k, c.UNPRACTISED) for k in copies])           # (5, patients)
    ax.plot(np.arange(5), values, color="#cccccc", lw=0.7, alpha=0.7, zorder=1)
    for i, copy in enumerate(copies):
        ax.scatter(np.full(values.shape[1], i), values[i], s=13, color=COLOUR[copy], alpha=0.6, linewidths=0, zorder=2)
        average(ax, i + 0.14, result["unpractised"][copy], COLOUR[copy], 9)
        ax.text(i + 0.23, result["unpractised"][copy]["mean"], f"{result['unpractised'][copy]['mean']:.1f}", va="center")
    m = result["main"]
    guessing(ax)
    ax.set_xticks(range(5), [NAME[k] for k in copies])
    ax.set(xlim=(-0.3, 4.65), ylabel="Percent correct, average of the two tasks",
           title=f"Motion tasks that nobody practised (up/down and rotation)\nflow minus dots: {m['mean']:+.2f} points, "
                 f"95% interval {m['ci95'][0]:+.2f} to {m['ci95'][1]:+.2f}, {m['patients']} virtual patients")
    finish(fig, "figure2_main")


def task_figure(result):
    """Figure 3: every task by every copy."""
    rows, copies = load("main"), (*c.COPIES, "healthy")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    note = {"lr": "practised by dots", "flow": "practised by flow", "ud": "never practised", "rot": "never practised"}
    for ax, task in zip(axes.flat, ("lr", "flow", "ud", "rot")):
        for i, copy in enumerate(copies):
            place, key = ("healthy", "none") if copy == "healthy" else ("trained", copy)
            spots(ax, i, scores(rows, place, key, [task]), COLOUR[copy], 0.18)
            average(ax, i, result["tasks"][task][copy], COLOUR[copy])
        guessing(ax)
        ax.set_xticks(range(len(copies)), [NAME[k].replace("no training", "no\ntraining") for k in copies], fontsize=8)
        ax.set_title(f"{TASK_NAME[task]} ({note[task]})")
    for ax in axes[:, 0]:
        ax.set_ylabel("Percent correct")
    finish(fig, "figure3_tasks")


def spread_figure(result):
    """Figure 4: gain, and share of the gain left, against distance."""
    rows = load("spread")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True, sharey="row", layout="constrained")
    for column, (name, task) in enumerate(c.PRACTISED.items()):
        top, bottom = axes[:, column]
        for copy, line, shift in ((name, "-", -0.1), (f"{name}_shared", "--", 0.1)):
            colour = COLOUR[name] if line == "-" else AQUA
            label = "local gains" if line == "-" else "shared gains"
            curve = result["spread"][copy].values()
            x = np.array([v["degrees"] for v in curve]) + shift
            top.plot(x, [v["gain"]["mean"] for v in curve], line, color=colour, lw=2, label=label)
            bottom.plot(x, [100 * v["share"] for v in curve], line, color=colour, lw=2, label=label)
            for place, spot, v in zip(x, c.SPREAD_PLACES, curve):
                spots(top, place, scores(rows, spot, copy, [task]) - scores(rows, spot, "none", [task]), colour, 0.08)
                average(top, place, v["gain"], colour, 7)
                average(bottom, place, {"mean": 100 * v["share"], "ci95": [100 * s for s in v["share_ci95"]]}, colour, 7)
        for ax in (top, bottom):
            ax.axhline(0, color="#999999", lw=1, ls=":")
        if name == "flow":
            bottom.plot([1, 2], [64.5, 64.5], color=INK, lw=5, solid_capstyle="butt", zorder=6, label="patients, Awada 2022: 64.5%")
        top.set_title(f"{name.capitalize()} training, tested on {TASK_NAME[task].lower()}")
        top.legend(frameon=False, fontsize=9)
        bottom.legend(frameon=False, fontsize=9)
        bottom.set_xlabel("Distance from the trained place (degrees)")
    axes[0, 0].set_ylabel("Gain over no training (points)")
    axes[1, 0].set_ylabel("Share of the gain left (%)")
    finish(fig, "figure4_spread")


def check_figure(result):
    """Figure 5: flow minus dots with the main settings and under each check."""
    names = ["main", *c.CHECKS]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axvspan(-result["limit"], result["limit"], color="#efefef", zorder=0)
    ax.axvline(0, color="#999999", lw=1, ls=":")
    for i, name in enumerate(names):
        rows, stat = load(name), result["main"] if name == "main" else result["checks"][name]
        d = scores(rows, "trained", "flow", c.UNPRACTISED) - scores(rows, "trained", "dots", c.UNPRACTISED)
        side = np.linspace(-0.16, 0.16, len(d))[np.random.default_rng(0).permutation(len(d))]
        ax.scatter(d, i + side, s=11, color=BLUE, alpha=0.4, linewidths=0)
        ax.plot(stat["ci95"], [i, i], color=INK, lw=2, zorder=4)
        ax.plot(stat["mean"], i, "o", ms=9, color=BLUE, mec="white", mew=1.5, zorder=5)
    ax.set_yticks(range(len(names)), ["Main settings", *(c.CHECK_NAMES[k] for k in c.CHECKS)])
    ax.invert_yaxis()
    ax.set(xlabel="Flow minus dots on the unpractised tasks (points)\n← dots training better      flow training better →",
           title="The main comparison and the five checks\nGrey band: too small to matter by my limit")
    finish(fig, "figure5_checks")


def readme_gif():
    """All four tasks side by side at 100% coherence, one label after the other."""
    strips = []
    for task in c.TASKS:
        clips, y = make_clips(40, "trained", task, 1.0, np.random.default_rng(0))
        two = [patch_frames(clips[np.flatnonzero(y == k)[0]]) for k in (0, 1)]
        strips.append(np.pad(np.concatenate(two), ((0, 0), (4, 4), (4, 4)), constant_values=255))
    save_gif(np.concatenate(strips, 2), c.FIGURES / "four_tasks.gif")


if __name__ == "__main__":
    result = json.loads((c.RESULTS / "conclusion.json").read_text(encoding="utf-8"))
    save_all_gifs()
    readme_gif()
    for draw_one in (damage_figure, main_figure, task_figure, spread_figure, check_figure):
        draw_one(result)
