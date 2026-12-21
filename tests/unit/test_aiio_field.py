import numpy as np
import pytest
from scripts.aiio_field import latest, members


def test_all_recordings_held_out_by_whole_flight() -> None:
    splits = members()
    assert len(splits) == 22
    assert sum(role == "train" for _, role in splits.values()) == 9
    assert all("seq_4" not in path for path, (_, role) in splits.items() if role == "train")
    assert len({key for key, _ in splits.values()}) == 22


def test_use_freshest_timestamp_already_received_without_interpolation() -> None:
    # Second sample arrives late and will already be stale. Third stamped ahead of receipt.
    log = np.array([10, 45, 25, 50], dtype=np.int64)
    sensor = np.array([9, 15, 30, 50], dtype=np.int64)
    grid = np.array([9, 10, 24, 25, 30, 45, 50, 130], dtype=np.int64)
    idx, ok = latest(log, sensor, grid, 75)
    assert ok.tolist() == [False, True, True, True, True, True, True, False]
    assert idx[ok].tolist() == [0, 0, 0, 2, 2, 3]
    for j, t in enumerate(grid):
        if ok[j]:
            assert max(log[idx[j]], sensor[idx[j]]) <= t
    past = (log <= 30) & (sensor <= 30)
    prev, mask = latest(log[past], sensor[past], grid[:5], 75)
    assert np.array_equal(sensor[past][prev[mask]], sensor[idx[:5][ok[:5]]])
    with pytest.raises(ValueError):
        latest(log, sensor, grid[::-1], 75)


def test_boundaries_restart_the_prediction_clock_and_never_bridge_gaps() -> None:
    from scripts.inertial_stream import segments

    ok = np.r_[np.ones(401, bool), False, np.ones(400, bool), False, np.ones(621, bool)]
    assert list(segments(ok)) == [(0, 401), (803, 1424)]


def test_signal_windows_are_causal_and_motor_values_are_supervision_only() -> None:
    import torch
    from scripts.inertial_stream import windows

    x = torch.randn(801, 12)
    rpm = torch.ones(801, 2)
    a = windows(x, rpm, 200)
    assert a.sensor.shape == (3, 20, 12)
    assert torch.equal(a.series[0, 20], x[200, :6])
    assert torch.equal(a.series[0, -1], a.series[1, 20])
    x[201:] = 0
    rpm[:] = 0
    b = windows(x, rpm, 200)
    assert torch.equal(a.sensor[0], b.sensor[0])
    assert torch.equal(a.series[0, :21], b.series[0, :21])
    assert not torch.equal(a.rpm, b.rpm)
