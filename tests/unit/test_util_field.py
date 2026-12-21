import numpy as np
import pytest

from scripts.util_field import parse, segments


def test_missing_pose_fields_cannot_shift_columns() -> None:
    header = b"," * 19 + b"t_pose,pose_x,pose_y,pose_z,pose_qx,pose_qy,pose_qz,pose_qw\n"
    rows = header + b"," * 19 + b"0,1,2,3,0,0,0,1\n" + b"," * 26 + b"\n"
    assert parse(rows).tolist() == [[0, 1, 2, 3, 0, 0, 0, 1]]
    with pytest.raises(ValueError):
        parse(rows + b"," * 19 + b"1,2,3,,0,0,0,1\n")


def test_segments_do_not_interpolate_or_cross_gaps() -> None:
    t = np.arange(0, 3, 0.007)
    a = np.zeros((len(t), 8))
    a[:, 0] = t
    a[:, 1] = 2 * t
    a[:, 3] = 3 * t
    a[:, -1] = 1
    b = a.copy()
    b[:, 0] += 5
    chunks, counts = segments(np.vstack([a, a[-1], b]))
    assert len(chunks) == 2
    assert counts["dropped"] == 1 and counts["gaps"] == 1
    assert np.allclose(chunks[0].numpy(), [2, 3, 0, 0, 1, 0])
    # A sample just after the first derivative tick cannot change it.
    a[t > 0.15, 1] += 50
    assert np.allclose(segments(a)[0][0][0].numpy(), [2, 3, 0, 0, 1, 0])


def test_cluster_intervals_keep_segments_together() -> None:
    from scripts.util_trial import intervals

    rows = [dict(file="flight/0", fixed=1, adaptive=2, actual=1)] * 10
    with pytest.raises(ValueError):
        intervals(rows + [dict(rows[0], file="flight/1")])
    ci = intervals(rows + [dict(rows[0], file="other/0")])
    assert ci == dict(fixed=[1.0, 1.0], adaptive=[0.0, 0.0])


def test_trajectory_overlap_ignores_stationary_windows_and_thrust() -> None:
    import torch
    from scripts.util_field import motion_keys
    from scripts.dynamics_trial import Bank

    x = torch.zeros(2, 41, 6)
    x[1, -1, 1] = 1.0
    bank = Bank(x, torch.empty(0), ["a", "b"])
    keys = motion_keys(bank)
    assert len(keys) == 1
    x[:, :, 3:] = torch.randn(2, 41, 3)
    assert motion_keys(bank) == keys
    x[1, -1, 1] = 0.98
    assert not keys.intersection(motion_keys(bank))
