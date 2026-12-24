"""DorsalNet with damage, noise and gains.

Order of steps: clip -> s1 (frozen) -> damage -> noise -> gains (these learn) -> res0, res1, res2 (frozen) -> 288 numbers.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from config import GRID, NETWORK, NOISE, NOISE_CLIPS, PLACES, SPARED
from src.stimuli import make_clips


def load_net(root=NETWORK):
    """DorsalNet with its published weights, frozen."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from baselines.dorsalnet.dorsal_net import DorsalNet, extract_subnet_dict
    net = DorsalNet(False, 32)
    state = torch.load(f"{root}/baselines/dorsalnet/checkpoints/dorsalnet.pt", map_location="cpu")
    net.load_state_dict(extract_subnet_dict(state))
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def box(place, margin=3):
    """Cells of the s1 map that can affect the readout at this place. A margin of 3 is exact, 2 is not."""
    cx, cy = (c // 4 for c in PLACES[place])
    return max(cy - 4 - margin, 0), min(cy + 5 + margin, GRID), max(cx - 4 - margin, 0), min(cx + 5 + margin, GRID)


@torch.no_grad()
def s1_response(net, clips, place):
    """Same numbers as net.s1(full clip) inside box(place), but only the needed pixels are computed."""
    a, b, c, d = box(place)
    A, B, C, D = max(a - 2, 0), min(b + 2, GRID), max(c - 2, 0), min(d + 2, GRID)
    conv = net.s1.conv1
    weight = conv.weight.sum(1, keepdim=True)              # the three colour channels are identical
    out = torch.empty(len(clips), len(weight), clips.shape[1], b - a, d - c)      # filled in place to save memory
    for i in range(0, len(clips), 10):                      # small groups save memory
        x = torch.from_numpy(clips[i:i + 10, :, 4 * A:4 * B, 4 * C:4 * D].astype(np.float32))[:, None]
        x = F.conv3d(x, weight, stride=conv.stride, padding=conv.padding)
        x = net.s1.pool_layer(net.s1.relu(net.s1.bn1(x)))
        out[i:i + 10] = x[..., a - A:b - A, c - C:d - C]
    return out                                             # (n, 64, 8, cells, cells)


def make_mask(spared, gen, patchy=False):
    """28 x 28 map: 1 = alive, 0 = dead. Only the right half is damaged."""
    u = torch.rand(GRID, GRID // 2, generator=gen)
    if patchy:                                             # survivors sit together in islands
        u = torch.from_numpy(gaussian_filter(torch.randn(GRID, GRID // 2, generator=gen).numpy(), 1.5))
        u = u.flatten().argsort(descending=True).argsort().reshape(u.shape) / u.numel()
    mask = torch.ones(GRID, GRID)
    mask[:, GRID // 2:] = (u < spared).float()
    return mask


def features(net, h, place, mask, noise, gen, gain=None):
    """s1 response (n, 64, 8, cells, cells) -> damage -> noise -> gains -> later layers -> (n, 288)."""
    a, b, c, d = box(place)
    h = h * mask[a:b, c:d] + noise * torch.randn(h.shape, generator=gen)
    if gain is not None:
        h = h * (gain if gain.shape[-1] == 1 else gain[..., a:b, c:d])
    f = net.res2(net.res1(net.res0(h))).mean(2)            # average over the 8 frames
    cx, cy = (v // 4 for v in PLACES[place])
    f = f[:, :, cy - 4 - a:cy + 5 - a, cx - 4 - c:cx + 5 - c]
    return F.avg_pool2d(f, 3).flatten(1)                   # 32 channels x 3 x 3


def start_patient(net, seed, spared=SPARED, noise_level=NOISE, patchy=False):
    """One virtual patient = one damage map, one noise seed, one set of clips. Returns the map and the noise size."""
    mask = make_mask(spared, torch.Generator().manual_seed(seed), patchy)
    clean, _ = make_clips(NOISE_CLIPS, "healthy", "lr", 1.0, np.random.default_rng([seed, 1]))
    return mask, noise_level * s1_response(net, clean, "healthy").std()
