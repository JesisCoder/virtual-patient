"""The four kinds of moving dots.

Label 0 / label 1, as seen on the screen (y grows downwards):
  lr: right / left    ud: down / up    flow: expanding / contracting    rot: clockwise / anticlockwise
"""
import numpy as np
from PIL import Image

from config import DOTS, FIGURES, FRAMES, PLACES, RADIUS, SIZE, SPEED, TASKS

YY, XX = np.mgrid[:SIZE, :SIZE]


def make_clips(n, place, task, coherence, rng, dots=DOTS, speed=SPEED):
    """Moving dots -> clips (n, 8, 112, 112) with values -1, 0, 1, and labels (n,)."""
    y = rng.integers(0, 2, n)
    pos = rng.uniform(-RADIUS, RADIUS, (n, dots, 2))
    flip = np.where(y == 0, 0, np.pi)[:, None]            # label 1 is the opposite motion
    around = np.arctan2(pos[..., 1], pos[..., 0])         # each dot's angle from the centre
    base = {"lr": 0 * around, "ud": 0 * around + np.pi / 2, "flow": around, "rot": around + np.pi / 2}[task]
    coherence = np.broadcast_to(np.asarray(coherence, float), (n,))[:, None]
    signal = rng.random((n, dots)) < coherence
    angle = np.where(signal, base + flip, rng.uniform(0, 2 * np.pi, (n, dots)))
    step = speed * np.stack([np.cos(angle), np.sin(angle)], -1)
    colour = rng.choice([-1.0, 1.0], (n, dots)).ravel()
    cx, cy = PLACES[place]
    clips = np.zeros((n, FRAMES, SIZE, SIZE), np.float32)
    which = np.repeat(np.arange(n), dots)
    for t in range(FRAMES):
        q = (pos + step * t + RADIUS) % (2 * RADIUS) - RADIUS           # dots that leave come back on the other side
        ix, iy = (np.round(q[..., k] + c).astype(int).ravel() for k, c in ((0, cx), (1, cy)))
        for dx in (0, 1):
            for dy in (0, 1):
                clips[which, t, iy + dy, ix + dx] = colour
    return clips * ((XX - cx) ** 2 + (YY - cy) ** 2 < RADIUS ** 2), y


def patch_frames(clip, place="trained", zoom=5):
    """One clip (8, 112, 112) -> 8 grey pictures of the circle, enlarged."""
    cx, cy = PLACES[place]
    r = RADIUS + 2
    cut = clip[:, cy - r:cy + r, cx - r:cx + r]
    grey = np.uint8(np.round(127.5 + 127.5 * cut))
    return grey.repeat(zoom, 1).repeat(zoom, 2)


def save_gif(frames, path):
    """Frames (t, height, width) -> looping GIF."""
    pictures = [Image.fromarray(f) for f in frames]
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=120, loop=0)


def save_all_gifs(folder=FIGURES):
    """One GIF per task at 100% and at 30% coherence, label 0."""
    for task in TASKS:
        for coherence in (1.0, 0.3):
            clips, y = make_clips(20, "trained", task, coherence, np.random.default_rng(0))
            clip = clips[np.flatnonzero(y == 0)[0]]
            save_gif(patch_frames(clip), folder / f"dots_{task}_{round(100 * coherence)}.gif")


if __name__ == "__main__":
    save_all_gifs()
