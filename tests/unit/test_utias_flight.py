import numpy as np
import pytest
import torch
from scripts.utias_flight import sample


def test_uses_most_recent_position_and_discards_late_data() -> None:
    t = np.arange(0, 3_000_000_000, 10_000_000, dtype=np.int64)
    xyz = np.outer(t / 1e9, [1, 2, 3])
    reference, _ = sample(t, xyz)
    polluted = np.insert(xyz, 10, [100, 100, 100], axis=0)
    data, stats = sample(np.insert(t, 10, t[7]), polluted)
    assert stats["late"] == 1
    torch.testing.assert_close(data[0], reference[0])
    torch.testing.assert_close(data[0][0], torch.tensor([0.15, 0.45, -0.3, 1, 3, -2]))
    xyz[t > 1_500_000_000] = 20
    altered, _ = sample(t, xyz)
    torch.testing.assert_close(data[0][:28], altered[0][:28])


def test_gap_breaks_history() -> None:
    t = np.arange(0, 3_000_000_000, 10_000_000, dtype=np.int64)
    t = np.r_[t, t + 4_000_000_000, t[:50] + 8_000_000_000]
    xyz = np.ones((len(t), 3))
    tracks, stats = sample(t, xyz)
    assert len(tracks) == stats["gaps"] == 2
    assert stats["too_short"] == 50
    with pytest.raises(ValueError):
        sample(t, xyz[:-1])
