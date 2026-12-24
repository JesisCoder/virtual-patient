"""The four kinds of moving dots.

Label 0 / label 1, as seen on the screen (y grows downwards):
  lr: right / left    ud: down / up    flow: expanding / contracting    rot: clockwise / anticlockwise

A label 1 clip is a label 0 clip played backwards, so single frames cannot give the label away.
"""
import numpy as np
from PIL import Image

from config import DOTS, FIGURES, FRAMES, PLACES, RADIUS, SETTLE, SIZE, SPEED, TASKS


def in_circle(rng, shape):
    """Random places spread evenly inside the circle -> (*shape, 2)."""
    r, angle = RADIUS * np.sqrt(rng.random(shape)), rng.uniform(0, 2 * np.pi, shape)
    return np.stack([r * np.cos(angle), r * np.sin(angle)], -1)


def turn_or_line(task, pos, signal, angle, times, speed):
    """Straight or turning dots at the given times -> places (n, times, dots, 2) and whether the next step re-enters.

    A straight dot that leaves the circle comes back at the other end of its own line. A turning dot never leaves.
    """
    x, y = pos[..., 0], pos[..., 1]
    if task in ("lr", "ud"):
        angle = np.where(signal, 0 if task == "lr" else np.pi / 2, angle)
    c, s = np.cos(angle), np.sin(angle)
    along, off = x * c + y * s, y * c - x * s             # place along the line, and distance of the line from the centre
    half = np.sqrt(RADIUS ** 2 - off ** 2)                # half the length of the line inside the circle
    r = np.hypot(x, y) + 1e-9
    turn = np.minimum(speed / r, np.pi / 2)               # 2 pixels along a true circle, so no drift in or out
    path, leaves = [], []
    for t in times:
        a = (along + speed * t + half) % (2 * half) - half
        place, out = np.stack([a * c - off * s, a * s + off * c], -1), a + speed >= half
        if task == "rot":
            g = np.arctan2(y, x) + turn * t
            place = np.where(signal[..., None], np.stack([r * np.cos(g), r * np.sin(g)], -1), place)
            out = out & ~signal
        path.append(place)
        leaves.append(out)
    return np.stack(path, 1), np.stack(leaves, 1)


def expand(n, dots, rng, speed):
    """Expanding dots. A dot that leaves restarts at a random place in the circle."""
    pos = in_circle(rng, (n, dots))
    r, way = np.hypot(pos[..., 0], pos[..., 1]), np.arctan2(pos[..., 1], pos[..., 0])
    path, leaves = [], []
    for t in range(SETTLE + FRAMES):
        if t >= SETTLE:
            path.append(np.stack([r * np.cos(way), r * np.sin(way)], -1))
            leaves.append(r + speed >= RADIUS)
        gone = r + speed >= RADIUS
        r = np.where(gone, RADIUS * np.sqrt(rng.random((n, dots))), r + speed)
        way = np.where(gone, rng.uniform(0, 2 * np.pi, (n, dots)), way)
    return np.stack(path, 1), np.stack(leaves, 1)


def move_dots(n, task, coherence, rng, dots=DOTS, speed=SPEED):
    """Dot positions from the centre (n, 8, dots, 2), restarts between frames (n, 7, dots), and labels (n,)."""
    y = rng.integers(0, 2, n)
    pos = in_circle(rng, (n, dots))
    coherence = np.broadcast_to(np.asarray(coherence, float), (n,))[:, None]
    signal = rng.random((n, dots)) < coherence
    angle = rng.uniform(0, 2 * np.pi, (n, dots))          # the other dots keep one random direction
    path, leaves = turn_or_line(task, pos, signal, angle, range(SETTLE, SETTLE + FRAMES), speed)
    if task == "flow":
        out_path, out_leaves = expand(n, dots, rng, speed)
        path = np.where(signal[:, None, :, None], out_path, path)
        leaves = np.where(signal[:, None], out_leaves, leaves)
    restarts = leaves[:, :-1]
    path[y == 1], restarts[y == 1] = path[y == 1][:, ::-1], restarts[y == 1][:, ::-1]      # label 1 plays backwards
    return path, restarts, y


def draw(path, place, colour):
    """Dot positions (n, 8, dots, 2) and colours (n, dots) -> clips (n, 8, 112, 112) with values -1, 0, 1.

    Each dot is a whole 2 x 2 square centred on its position. Nothing is cut at the edge of the circle.
    """
    n, frames, dots, _ = path.shape
    clips = np.zeros((n, frames, SIZE, SIZE), np.int8)      # small numbers save memory
    which = np.repeat(np.arange(n), dots)
    for t in range(frames):
        ix, iy = (np.round(path[:, t, :, k] - 0.5 + c).astype(int).ravel() for k, c in enumerate(PLACES[place]))
        for dx in (0, 1):
            for dy in (0, 1):
                clips[which, t, iy + dy, ix + dx] = colour.ravel()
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
