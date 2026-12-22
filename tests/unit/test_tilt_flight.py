import numpy as np
import pytest
import torch
from scripts import tilt_flight as tf
from scripts.axis_flight import OFFSETS
from scripts.sequence_flight import sample, PRIOR


def test_train_only_macro_calibration():
    upright = torch.eye(3)
    tilted = torch.tensor([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    v = torch.zeros(100, 3)
    v[-1, 0] = 0.2
    a = tilted.repeat(100, 1, 1)
    a[-1] = upright
    x = tf.calibrate([(v, a), (v[:1], upright[None])])
    torch.testing.assert_close(x, torch.tensor([0.5, 0, 0.5]).sqrt())
    with pytest.raises(ValueError):
        tf.calibrate([(v + 1, a)])


def test_px4_is_causal_and_masks_stale_values():
    t = np.array([1_000_000, 1_150_000], np.int64)
    q = np.array([[1.0, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]])
    grid = np.array([[999999, 1_000_000, 1_100_000, 1_100_001, 1_150_000]])
    vec, ok = tf.px4_normal(t, q, grid)
    assert ok.tolist() == [[False, True, True, False, True]]
    assert not vec[~ok].any()
    torch.testing.assert_close(vec[0, 1], torch.tensor([0.0, 1.0, 0.0]))
    torch.testing.assert_close(vec[0, -1], torch.tensor([0.0, 0.0, 1.0]))
    with pytest.raises(ValueError):
        tf.px4_normal(t[::-1], q, grid)


def test_tilt_alignment_and_future_mutation():
    v = torch.randn(700, 3)
    r = torch.eye(3).repeat(len(v), 1, 1)
    x, valid, y = tf.regular(v, r, torch.tensor([0.0, 0.0, 1.0]), 200)
    h, _, future = sample(v, torch.tensor([200, 400]), step=10)
    assert torch.equal(h[:, PRIOR], x[:, [i + 41 for i in OFFSETS]])
    assert torch.equal(future, y) and valid.all()
    r[201:] *= -1
    v[201:] *= -1
    later, _, _ = tf.regular(v, r, torch.tensor([0.0, 0.0, 1.0]), 200)
    assert torch.equal(later[0], x[0])
    assert not torch.equal(later[1], x[1])


def test_control_and_mask_are_blind_to_orientation():
    h = torch.randn(5, 42, 3)
    mask = torch.ones(5, 42, dtype=torch.bool)
    prior = torch.randn(5, 4, 7)
    alt = h.clone()
    alt[:, :21] *= -1
    control = tf.TiltReadout(False).eval()
    tilt = tf.TiltReadout(True).eval()
    assert torch.equal(control(h, mask, prior)[0], control(alt, mask, prior)[0])
    assert not torch.equal(tilt(h, mask, prior)[0], tilt(alt, mask, prior)[0])
    mask[:, :21] = False
    assert torch.equal(tilt(h, mask, prior)[0], tilt(alt, mask, prior)[0])
    assert torch.isfinite(tilt(h, mask, prior)[0]).all()
