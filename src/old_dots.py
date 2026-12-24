"""Records the two faults of the discarded dots in results/old_dots.json. Not used by any experiment."""
import json

import numpy as np

from config import FRAMES, RADIUS, RESULTS, SPEED, TASKS
from src.clues import old_clips


def right_way(task, n=20000):
    """Percent of visible dots in each frame whose motion agrees with label 0 where they are now, at 100% coherence."""
    heading = lambda x, y: {"lr": (1 + 0 * x, 0 * x), "ud": (0 * x, 1 + 0 * x), "flow": (x, y), "rot": (-y, x)}[task]
    x, y = np.random.default_rng(1).uniform(-RADIUS, RADIUS, (2, n))
    u, v = heading(x, y)
    u, v = SPEED * u / np.hypot(u, v), SPEED * v / np.hypot(u, v)
    out = []
    for t in range(FRAMES):
        a, b = ((p + s * t + RADIUS) % (2 * RADIUS) - RADIUS for p, s in ((x, u), (y, v)))
        p, q = heading(a, b)
        out.append(round(100 * float((u * p + v * q > 0)[a ** 2 + b ** 2 < RADIUS ** 2].mean())))
    return out


def lit_ratio(task, n=1000):
    """Lit pixels of label 1 divided by lit pixels of label 0, at 100% coherence."""
    clips, y = old_clips(n, "trained", task, 1.0, np.random.default_rng(2))
    lit = np.abs(clips).mean((1, 2, 3))
    return round(float(lit[y == 1].mean() / lit[y == 0].mean()), 2)


if __name__ == "__main__":
    out = {t: {"right_way_percent_by_frame": right_way(t), "lit_pixels_label1_over_label0": lit_ratio(t)} for t in TASKS}
    (RESULTS / "old_dots.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(out)
