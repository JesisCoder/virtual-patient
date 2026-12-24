"""Every result in the README must match results/."""
import config as c
from src.tables import check_table, load_result, secondary_table, task_table

README = (c.ROOT / "README.md").read_text(encoding="utf-8")


def test_tables():
    r = load_result()
    for table in (task_table, check_table, secondary_table):
        assert "\n".join(table(r)) in README


def test_sentences():
    r = load_result()
    m, u, spread, two = r["main"], r["unpractised"], r["spread"], r["secondary"]
    share = lambda copy, px: f"{100 * spread[copy][px]['share']:.0f}%"
    assert r["conclusion"]["row"] == 1 and m["mean"] < 0 and all(r["conclusion"]["beats_sham"])
    assert len(r["conclusion"]["supports"]) == 2 and not r["conclusion"]["contradicts"]
    assert r["checks"]["check_noise"]["ci95"][0] < -r["limit"]
    for text in (
            f"scored {u['none']['mean']:.1f}% without training, {u['dots']['mean']:.1f}% after dots training and "
            f"{u['flow']['mean']:.1f}% after flow training",
            f"healthy side is {r['room']:.1f} points above",
            f"Flow minus dots is {m['mean']:.2f} points (95% interval {m['ci95'][0]:.2f} to {m['ci95'][1]:.2f}, p = {m['p']:.3f})",
            f"ahead in {m['patients_flow_ahead']} of {m['patients']} patients",
            f"room for recovery, which is {r['limit']:.2f} points",
            f"better on up/down by {two['flow_vs_dots_ud']['mean']:.2f} points",
            f"better on rotation by {-two['flow_vs_dots_rot']['mean']:.2f} points",
            f"kept {share('flow', '4')} of its gain at 1.1 degrees and {share('flow', '8')} at 2.2 degrees",
            f"Dots training kept {share('dots', '4')} and {share('dots', '8')}"):
        assert text in README, text
