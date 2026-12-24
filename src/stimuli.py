"""The four kinds of moving dots.

Label 0 / label 1, as seen on the screen (y grows downwards):
  lr: right / left    ud: down / up    flow: expanding / contracting    rot: clockwise / anticlockwise

A label 1 clip is a label 0 clip played backwards, so single frames cannot give the label away.
"""
import numpy as np
from PIL import Image

from config import DOTS, FIGURES, FRAMES, PLACES, RADIUS, SETTLE, SIZE, SPEED, TASKS

YY, XX = np.mgrid[:SIZE, :SIZE]


def in_circle(rng, shape):
    """Random places spread evenly inside the circle -> (*shape, 2)."""
    r, angle = RADIUS * np.sqrt(rng.random(shape)), rng.uniform(0, 2 * np.pi, shape)
    return np.stack([r * np.cos(angle), r * np.sin(angle)], -1)


def follow(task, pos, speed):
    """Next position of dots that follow label 0 of a task from where they are now."""
    x, y = pos[..., 0], pos[..., 1]
    r = np.hypot(x, y) + 1e-9
    if task == "lr":
        return np.stack([x + speed, y], -1)
    if task == "ud":
        return np.stack([x, y + speed], -1)
    if task == "flow":
        return np.stack([x + speed * x / r, y + speed * y / r], -1)
    turn = np.minimum(speed / r, np.pi / 2)               # along a circle, so there is no drift outwards
    return np.stack([x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn)], -1)


def move_dots(n, task, coherence, rng, dots=DOTS, speed=SPEED):
    """Dot positions from the centre (n, 8, dots, 2), restarts between frames (n, 7, dots), and labels (n,)."""
    y = rng.integers(0, 2, n)
    pos = in_circle(rng, (n, dots))
    coherence = np.broadcast_to(np.asarray(coherence, float), (n,))[:, None]
    signal = (rng.random((n, dots)) < coherence)[..., None]
    angle = rng.uniform(0, 2 * np.pi, (n, dots))          # the other dots keep one random direction
    drift = speed * np.stack([np.cos(angle), np.sin(angle)], -1)
    path, restarts = [], []
    for t in range(SETTLE + FRAMES):                      # the first SETTLE frames are not recorded
        if t >= SETTLE:
            path.append(pos)
        pos = np.where(signal, follow(task, pos, speed), pos + drift)
        gone = (pos ** 2).sum(-1) >= RADIUS ** 2
        pos = np.where(gone[..., None], in_circle(rng, (n, dots)), pos)    # dots that leave restart anywhere
        if t >= SETTLE:
            restarts.append(gone)
    path, restarts = np.stack(path, 1), np.stack(restarts[:-1], 1)
    path[y == 1], restarts[y == 1] = path[y == 1][:, ::-1], restarts[y == 1][:, ::-1]      # label 1 plays backwards
    return path, restarts, y


def draw(path, place, colour):
    """Dot positions (n, 8, dots, 2) and colours (n, dots) -> clips (n, 8, 112, 112) with values -1, 0, 1."""
    n, frames, dots, _ = path.shape
    cx, cy = PLACES[place]
    clips = np.zeros((n, frames, SIZE, SIZE), np.float32)
    which = np.repeat(np.arange(n), dots)
    for t in range(frames):
        ix, iy = (np.round(path[:, t, :, k] + c).astype(int).ravel() for k, c in ((0, cx), (1, cy)))
        for dx in (0, 1):
            for dy in (0, 1):
                clips[which, t, iy + dy, ix + dx] = colour.ravel()
    clips *= (XX - cx) ** 2 + (YY - cy) ** 2 < RADIUS ** 2
    return clips


def make_clips(n, place, task, coherence, rng, dots=DOTS, speed=SPEED):
    """Moving dots -> clips (n, 8, 112, 112) with values -1, 0, 1, and labels (n,)."""
    path, _, y = move_dots(n, task, coherence, rng, dots, speed)
    return draw(path, place, rng.choice([-1.0, 1.0], (n, dots))), y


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
