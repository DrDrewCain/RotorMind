import torch
import pytest
from scripts.inertial_stream import body_axis, windows
from scripts.body_attitude import orientation


def test_sensor_offset_and_horizontal_projection():
    up = torch.tensor([0.0, 0.0, 1.0])
    yaw = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    changed = body_axis(torch.stack([torch.eye(3), yaw]), up, 0)
    torch.testing.assert_close(changed, torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]))
    with pytest.raises(ValueError):
        body_axis(yaw[None], up, 2)


def test_orientation_causal_and_unavailable_when_vertical():
    x = torch.zeros(401, 15)
    x[:, 0] = 1.0
    x[:, 12] = 1.0
    x[201:, 12:] = torch.nan
    w = windows(x, torch.zeros(len(x), 2), 200)
    assert w.sensor.shape == (1, 20, 15)
    assert w.sensor.isfinite().all()
    a = orientation(w)
    assert a.shape == (1, 7, 60)
    assert a.isfinite().all() and (a[:, 1, :10] > 0).all()
    x[:201, 12:] = torch.tensor([0.0, 1.0, 0.0])
    b = orientation(windows(x, torch.zeros(len(x), 2), 200))
    assert b.isfinite().all() and b.count_nonzero() == 0


def test_attitude_requires_both_modes_and_matching_control():
    from scripts.body_attitude import passes

    s = dict(
        correct=91,
        accuracy=0.91,
        macroRecall=0.93,
        climbs=10,
        climbsCorrect=9,
        changed=dict(n=20, correct=18),
    )
    candidate = dict(fixed=s, adaptive=s)
    baseline = dict(fixed=s, dynamic=s)
    assert passes(candidate, candidate, baseline)
    assert not passes(candidate, dict(candidate, adaptive=dict(s, correct=92)), baseline)
    assert not passes(candidate, candidate, dict(baseline, fixed=dict(s, correct=92)))
    assert not passes(dict(candidate, adaptive=dict(s, climbsCorrect=8)), candidate, baseline)
