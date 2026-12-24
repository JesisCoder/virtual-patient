"""The network, the fast s1, the crop, the damage and the gains."""
import numpy as np
import pytest
import torch

import config as c
from src.evaluate import make_test, score
from src.model import box, features, load_net, make_mask, s1_response, start_patient
from src.stimuli import make_clips
from src.train import train_gains


@pytest.fixture(scope="module")
def net():
    """The frozen network."""
    torch.set_num_threads(2)
    return load_net()


def full_s1(net, clips):
    """The slow way: three equal colour channels through the whole s1 -> (n, 64, 8, 28, 28)."""
    x = torch.from_numpy(clips).float()[:, None].repeat(1, 3, 1, 1, 1)
    with torch.no_grad():
        return net.s1(x)


def test_network(net):
    """Size of the network and shape of s1."""
    assert sum(p.numel() for p in net.parameters()) == 55296
    assert net.s1(torch.zeros(2, 3, 8, 112, 112)).shape == (2, 64, 8, 28, 28)


@pytest.mark.parametrize("place", c.PLACES)
def test_fast_s1_and_crop(net, place):
    """The fast s1 equals the full one, and cropped features equal full-map features with noise off."""
    clips, _ = make_clips(6, place, "rot", 0.6, np.random.default_rng(5))
    full, fast = full_s1(net, clips), s1_response(net, clips, place)
    a, b, cc, d = box(place)
    assert (fast - full[..., a:b, cc:d]).abs().max() < 1e-4
    mask = make_mask(0.15, torch.Generator().manual_seed(1))
    cropped = features(net, fast, place, mask, 0.0, torch.Generator())
    with torch.no_grad():
        f = net.res2(net.res1(net.res0(full * mask))).mean(2)
    cx, cy = (v // 4 for v in c.PLACES[place])
    f = torch.nn.functional.avg_pool2d(f[:, :, cy - 4:cy + 5, cx - 4:cx + 5], 3).flatten(1)
    assert cropped.shape == (6, 288)
    assert (cropped - f).abs().max() < 1e-4


@pytest.mark.parametrize("patchy", (False, True))
def test_damage(patchy):
    """The healthy half is whole, and the right half has about the chosen share alive."""
    masks = torch.stack([make_mask(0.15, torch.Generator().manual_seed(s), patchy) for s in range(40)])
    assert (masks[:, :, :14] == 1).all()
    assert set(masks.unique().tolist()) == {0.0, 1.0}
    assert abs(masks[:, :, 14:].mean().item() - 0.15) < 0.01
    assert (abs(masks[:, :, 14:].mean((1, 2)) - 0.15) < 0.08).all()


def test_local_gains_and_repeat(net):
    """Gains far away stay exactly 1, the score there cannot change, and a repeat gives the same numbers."""
    mask, noise = start_patient(net, 900)
    clips, y = make_clips(60, "trained", "lr", 0.6, np.random.default_rng(3))
    h = s1_response(net, clips, "trained")
    gain, again = (train_gains(net, h, y, mask, noise, 900, passes=2) for _ in range(2))
    assert torch.equal(gain, again)
    a, b, cc, d = box("trained")
    outside = torch.ones(28, 28, dtype=bool)
    outside[a:b, cc:d] = False
    assert (gain[0, :, 0][:, outside] == 1).all()
    assert (gain[0, :, 0, a:b, cc:d] != 1).any()
    test, repeat = (make_test(net, 900, "far", "lr", 40, 80) for _ in range(2))
    assert all(np.array_equal(x, z) for x, z in zip(test, repeat))
    assert score(net, test, 900, "far", mask, noise, gain) == score(net, test, 900, "far", mask, noise)
