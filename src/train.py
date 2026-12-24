"""Practice: only the gains (and a temporary readout) learn."""
import numpy as np
import torch
import torch.nn.functional as F

from config import BATCH, GRID, PASSES, RATE_GAIN, RATE_READOUT, TASKS, TRAIN_CLIPS, TRAIN_COHERENCE
from src.model import features, s1_response
from src.stimuli import make_clips


def train_gains(net, h, y, mask, noise, seed, shared=False, sham=False, passes=PASSES):
    """Learn the gains at the trained place. Returns one full 28 x 28 map, or one gain per channel if shared."""
    gen = torch.Generator().manual_seed(seed * 1000 + 3)
    y = torch.from_numpy(y).float()
    if sham:
        y = y[torch.randperm(len(y), generator=gen)]
    gain = torch.ones((1, 64, 1, 1, 1) if shared else (1, 64, 1, GRID, GRID), requires_grad=True)
    w, b = torch.zeros(288, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([{"params": [gain], "lr": RATE_GAIN}, {"params": [w, b], "lr": RATE_READOUT}])
    for _ in range(passes):
        for i in torch.randperm(len(y), generator=gen).split(BATCH):
            f = features(net, h[i], "trained", mask, noise, gen, gain)      # new noise on every pass
            f = (f - f.mean(0)) / (f.std(0) + 1e-3)
            loss = F.binary_cross_entropy_with_logits(f @ w + b, y[i])
            opt.zero_grad(); loss.backward(); opt.step()
    return gain.detach()                                   # the temporary readout (w, b) is thrown away


def train_all(net, seed, mask, noise, kinds, passes=PASSES, dots_coherence=TRAIN_COHERENCE, n=TRAIN_CLIPS):
    """kinds: any of config.COPIES -> dict of gains. The copy `none` gets None, which means all gains are 1."""
    gains = {}
    for task, name in (("lr", "dots"), ("flow", "flow")):
        rng = np.random.default_rng([seed, 2, TASKS.index(task)])
        clips, y = make_clips(n, "trained", task, dots_coherence if task == "lr" else TRAIN_COHERENCE, rng)
        h = s1_response(net, clips, "trained")
        for kind in kinds:
            if name in kind:
                gains[kind] = train_gains(net, h, y, mask, noise, seed, "shared" in kind, "sham" in kind, passes)
    return {k: gains.get(k) for k in kinds}
