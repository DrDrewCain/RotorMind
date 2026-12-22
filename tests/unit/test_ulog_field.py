import numpy as np
import pytest
import torch

from scripts.ulog_field import segments


def sample():
    t = np.arange(61, dtype=np.int64) * 100000
    a = dict(
        timestamp=t,
        vx=t * 1e-6,
        vy=t * 2e-6,
        vz=t * 3e-6,
        v_xy_valid=np.ones_like(t),
        v_z_valid=np.ones_like(t),
        vxy_reset_counter=t * 0,
        vz_reset_counter=t * 0,
    )
    q = {"timestamp": t, **{f"q[{i}]": t * 0 + int(i == 0) for i in range(4)}}
    land = dict(timestamp=t, landed=t * 0)
    return a, q, land


def test_grid_uses_last_published_sample_and_labels_are_delayed():
    a, q, land = sample()
    h, mask, y = segments(a, q, land)[0]
    assert h.shape == (5, 42, 3) and mask.all()
    assert h[0, -1].tolist() == [2.0, -3.0, -1.0]
    assert torch.equal(h[1:, -1], y[:-1, -1])
    a["vx"][11:] *= -2
    q["q[0]"][11:] = 0
    q["q[1]"][11:] = 1
    h2, _, y2 = segments(a, q, land)[0]
    assert torch.equal(h[0], h2[0]) and not torch.equal(y[0], y2[0])


def test_intervals_break_on_ground_invalidity_reset_and_loss_of_signal():
    for key in ("ground", "invalid", "reset", "gap"):
        a, q, land = sample()
        if key == "ground":
            land["landed"][30] = 1
        if key == "invalid":
            a["v_xy_valid"][30] = 0
        if key == "reset":
            a["vz_reset_counter"][30:] = 1
        if key == "gap":
            a["timestamp"][30:] += 300000
        assert len(segments(a, q, land)) == 2
    a, q, land = sample()
    land["landed"][:] = 1
    assert segments(a, q, land) == []
    a["timestamp"][2] = 0
    with pytest.raises(ValueError):
        segments(a, q, land)


def test_corrupt_orientation_invalidates_entire_log():
    from scripts.ulog_field import intact_attitude

    _, q, _ = sample()
    assert intact_attitude(q)
    q["q[3]"] = q["q[3]"].astype(float)
    for value in (1e35, np.nan, 1):
        q["q[3]"][20] = value
        assert not intact_attitude(q)
