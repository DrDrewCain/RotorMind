from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.climb_transfer import assess, combine, online, pairs
from scripts.dronepropa import check_overlap, corpus, measured
from scripts.flight_jepa import MotionJEPA
from scripts.world_adapter import fingerprint


def test_latest_measurement_and_velocity_at_a_missing_tick():
    t = np.delete(np.arange(3500), 300) / 1000
    a = np.c_[t, t, 2 * t, 3 * t]
    b, m = measured(a)
    assert m["missing_ms"] == 1 and m["max_delay_us"] == 1000
    torch.testing.assert_close(b[0], torch.tensor([0.299, 0.897, -0.598, 1.0, 3.0, -2.0]))
    a[t > 0.3, 1:] += 20
    c, _ = measured(a)
    torch.testing.assert_close(b[0], c[0])


@pytest.mark.parametrize("shift", [0.2, -0.001])
def test_bad_measurement_timing(shift: float):
    t = np.arange(3000) / 1000
    t[800:] += shift
    with pytest.raises(ValueError):
        measured(np.c_[t, t, t, t])


def test_shared_motion_within_shifted_files_is_rejected(tmp_path: Path):
    a = torch.rand(400, 6)
    check_overlap([a], [torch.rand(420, 6)])
    with pytest.raises(ValueError, match="Shared motion"):
        check_overlap([a], [a[50:]])
    with pytest.raises(ValueError):
        corpus(tmp_path)


def test_pairs_do_not_cross_files_or_use_later_observations():
    a = torch.randn(105, 6)
    b = a.clone()
    b[41:] += 5
    u, x = pairs(a, 20)
    v, y = pairs(b, 20)
    torch.testing.assert_close(u[:2], v[:2])
    assert not torch.equal(x[1], y[1])
    joined = combine([a, b], 20)
    torch.testing.assert_close(joined[0], torch.cat([u, v]))
    torch.testing.assert_close(joined[1], torch.cat([x, y]))


def test_delayed_outcomes_and_no_write_to_base():
    model = MotionJEPA().eval()
    before = fingerprint(model)
    x = torch.zeros(4, 5, 3)
    y = torch.tensor([0, 0, 0, 0])
    a = torch.stack(list(online(model, x, y)))
    y[1] = 3
    b = torch.stack(list(online(model, x, y)))
    torch.testing.assert_close(a[:2], b[:2])
    assert not torch.equal(a[2], b[2])
    torch.testing.assert_close(b, torch.stack(list(online(model, x, y))))
    assert fingerprint(model) == before


def test_false_climbs_and_insufficient_support():
    row = dict(file="a", now=0, jepa=1, control=0, control_online=1, fixed=3, adaptive=3)
    d = assess([dict(**row, actual=k) for k in (1, 0, 3, 3, 3)])
    assert not d["metrics_passed"] and not d["enough_support"]
    assert d["adaptive"]["false_climbs"] == 2
    assert d["adaptive"]["climbsCorrect"] == 3
