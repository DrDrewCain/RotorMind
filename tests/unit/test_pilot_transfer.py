"""Verify causal velocity and directional features without an external download."""

from io import BytesIO

import numpy as np
import pytest
import torch

from scripts.flight_jepa import MotionJEPA
from scripts.pilot_transfer import describe, positions, relative, unseen


def reference(data: np.ndarray) -> bytes:
    output = BytesIO()
    np.savetxt(output, data, header="timestamp tx ty tz qx qy qz qw")
    return output.getvalue()


def test_velocity_is_trailing_and_converts_from_z_up():
    t = np.arange(1600, dtype=np.float64) * 0.002
    samples = np.c_[t, t, 2 * t, 3 * t, np.zeros((len(t), 3)), np.ones(len(t))]
    track = positions(reference(samples))
    assert track.shape == (3, 9)
    torch.testing.assert_close(track[:, 3:6], torch.tensor([[1.0, 3.0, -2.0]]).expand(3, 3))
    samples[651:, 1:4] += 1e4
    assert torch.equal(positions(reference(samples))[:2], track[:2])
    with pytest.raises(ValueError, match="500 Hz"):
        positions(reference(np.delete(samples, 42, 0)))


def test_incomplete_bank_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="16 distinct"):
        unseen(tmp_path, set())


def test_directions_exchange_exactly_when_horizontal_axes_swap():
    v = torch.randn(20, 6, 3)
    swapped = relative(v[:, :, [2, 1, 0]])
    torch.testing.assert_close(swapped, relative(v)[:, [0, 5, 6, 3, 4, 1, 2]])
    torch.testing.assert_close(
        relative(v * torch.tensor([-1.0, 1.0, 1.0])), relative(v)[:, [0, 2, 1, 3, 4, 5, 6]]
    )


def test_shared_scorer_cannot_see_later_poses():
    rows = torch.randn(12, 9)
    net = MotionJEPA().eval()
    rows[4, 3:6] = 0
    before = describe(net, rows)
    rows[4:] = 10
    after = describe(net, rows)
    assert before[-1][2] != after[-1][2]
    for i in range(3):
        torch.testing.assert_close(before[i][:3], after[i][:3])
