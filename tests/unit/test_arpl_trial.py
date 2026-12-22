import numpy as np
import pytest
import torch
from scripts.arpl_trial import sample_pose, session_name, unique_paths


def test_uniform_grid_one_sided_velocity_and_orientation():
    t = np.arange(425) / 100
    pos = np.stack((t, 2 * t, 3 * t), axis=1)
    q = np.tile([1.0, 0, 0, 0], (len(t), 1))
    h, mask, y = sample_pose(t, pos, q)
    assert len(h) == 3 and mask.all()
    torch.testing.assert_close(h[0, 0], torch.tensor([0.0, 1.0, 0.0]))
    torch.testing.assert_close(h[0, -1], torch.tensor([1.0, 3.0, -2.0]))
    pos[111:] *= -1
    q[111:] = [0.0, 1, 0, 0]
    a, _, b = sample_pose(t, pos, q)
    assert torch.equal(h[0], a[0]) and not torch.equal(y[0], b[0])
    assert torch.equal(y[:-1, -1], h[1:, -1])


def test_short_and_invalid_pose_streams():
    t = np.arange(210) / 100
    pos = np.zeros((210, 3))
    q = np.tile([1.0, 0, 0, 0], (len(t), 1))
    assert sample_pose(t, pos, q) is None
    t[100] = t[99]
    with pytest.raises(ValueError):
        sample_pose(t, pos, q)


def test_deduplicate_renamed_trajectories_and_group_segments():
    a = "data/neurobem/train/merged_2021-02-03-17-14-47_seg_1.csv"
    b = a.replace("1.csv", "2.csv")
    c = "data/neurobem/test/ellipse.csv"
    assert unique_paths({c: "a", b: "b", a: "a"}) == [a, b]
    assert session_name(a).split("/")[0] == session_name(b).split("/")[0]
    with pytest.raises(ValueError):
        unique_paths({a: "a", "data/pi_tcn/valid/other.csv": "a"})
