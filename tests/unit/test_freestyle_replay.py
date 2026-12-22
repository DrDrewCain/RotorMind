"""Check clocks and leakage boundaries in route-free measurements."""

import numpy as np
import pytest
import torch

from scripts.freestyle_replay import in_order, quality, segments


def test_late_packet_does_not_rewrite_history() -> None:
    t = np.array([10, 20, 18, 20, 30, 31, 25], dtype=np.int64)
    assert t[in_order(t)].tolist() == [10, 20, 30, 31]
    assert np.array_equal(in_order(t)[:4], in_order(t[:4]))
    with pytest.raises(ValueError):
        quality(t, np.zeros((len(t), 3)))


def test_segments_keep_one_second_target_and_past_only_features() -> None:
    t = np.arange(1600, dtype=np.int64) * 5_000_000
    xyz = np.c_[t * 1e-9, t * 2e-9, t * -1e-9]
    (rows,) = segments(t, xyz, split_jumps=False)
    torch.testing.assert_close(rows[:, :3].diff(dim=0), rows[1:, 3:6])
    torch.testing.assert_close(rows[:, 3:6], rows[:, 6:])
    xyz[t > 2_360_000_000] += 100
    (later,) = segments(t, xyz, split_jumps=False)
    torch.testing.assert_close(rows[:3], later[:3])
    assert len(list(segments(t, xyz, split_jumps=True))) == 2
    assert quality(t, xyz)[1].sum() == 1
    t[800:] += 60_000_000
    assert len(list(segments(t, xyz, split_jumps=False))) == 2


def test_reject_invalid_motion() -> None:
    with pytest.raises(ValueError):
        list(segments(np.arange(5), np.full((5, 3), np.nan), split_jumps=True))
    with pytest.raises(ValueError):
        in_order(np.arange(3).astype(float))


def test_motion_readout_never_uses_the_target_interval() -> None:
    from scripts.flight_jepa import MotionJEPA
    from scripts.multirate_flight import inputs

    p, v = torch.randn(801, 3), torch.randn(801, 3)
    net = MotionJEPA().eval()
    x = inputs(net, p, v, torch.tensor([200, 400, 600]), 200)
    p[401:] += 20
    v[401:] *= -7
    y = inputs(net, p, v, torch.tensor([200, 400, 600]), 200)
    for a, b in zip(x, y, strict=True):
        torch.testing.assert_close(a[:2], b[:2])
    assert not torch.equal(x[0][-1], y[0][-1])
    with pytest.raises(ValueError):
        inputs(net, p, v, torch.tensor([150]), 200)


def test_calibration_updates_after_prediction_and_resets() -> None:
    from scripts.multirate_flight import calibration

    x = torch.zeros(3, 7)
    y = torch.tensor([3, 3, 3])
    assert list(calibration(x, y)) == [0, 3, 3]
    assert list(calibration(x, torch.tensor([3, 3, 0]))) == [0, 3, 3]
    assert list(calibration(x, torch.tensor([5, 5, 5]))) == [0, 5, 5]


def test_delivery_split_by_day_and_route() -> None:
    from scripts.delivery_flight import split

    assert split("2019-07-15", "R1") == "train"
    assert split("2019-07-24", "R1") == "dev"
    assert split("2019-04-07", "R2") == "novel"
    assert split("2019-08-05", "R1") == "repeat"
    assert split("2019-07-18", "A1") == "ground"
    assert split("2019-07-18", "H") == "hover"
    with pytest.raises(ValueError):
        split("2019-07-15", "R6")


def test_delivery_velocities_are_causal_and_reset_after_clock_gaps() -> None:
    from scripts.delivery_flight import segments

    t = np.arange(0.0, 10.0, 0.2)
    data = np.c_[t, t * 0.00001, t * 0.00002, 200 + t * 2]
    rows, dt = next(segments(data))
    torch.testing.assert_close(rows[:, 4], torch.full((len(rows),), 2.0))
    assert (rows[:, 3] > 0).all() and (rows[:, 5] < 0).all()
    assert len(dt) == len(rows) - 2
    assert (dt - 1).abs().max() < 1e-6
    data[t > 3.9, 1:] += 5
    altered, _ = next(segments(data))
    torch.testing.assert_close(rows[:4], altered[:4])
    data[25:, 0] += 1.0
    assert len(list(segments(data))) == 2
    with pytest.raises(ValueError):
        list(segments(data[::-1]))


def test_context_uses_past_32_seconds_only() -> None:
    from scripts.delivery_flight import history

    rows = torch.arange(450, dtype=torch.float32).reshape(50, 9)
    result = history(rows)
    assert result.shape[:2] == (48, 7)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(history(rows[:10]), result[:8])
    new = rows.clone()
    new[9:] *= -2
    torch.testing.assert_close(history(new)[:8], result[:8])
    new = rows.clone()
    new[:5] *= -2
    changed = history(new)
    torch.testing.assert_close(changed[36:], result[36:])
    assert not torch.equal(changed[35], result[35])


def test_feedback_is_delayed_and_router_resets_between_logs() -> None:
    from scripts.delivery_router import replay

    prior = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    a = [
        dict(
            file="flight",
            t=i,
            actual=0,
            now=3,
            prior=prior,
            jepa=2,
            fixed=0,
            probabilities=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        for i in range(2)
    ]
    b = [dict(e, fixed=1, probabilities=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) for e in a]
    events = list(replay(a, b))
    assert list(replay(a, b)) == events
    assert events[0]["after"] == events[1]["before"]
    a[0]["actual"] = b[0]["actual"] = 1
    modified = list(replay(a, b))
    assert modified[0]["adaptive"] == events[0]["adaptive"] == 0
    assert modified[0]["before"] == events[0]["before"]
    assert modified[1]["before"] != events[1]["before"]
    for key, value in (("file", "other"), ("t", 0), ("actual", 2), ("now", 0)):
        with pytest.raises(ValueError):
            list(replay(a, [b[0], dict(b[1], **{key: value})]))
    with pytest.raises(ValueError):
        list(replay(a, b[:1]))
    with pytest.raises(ValueError):
        list(replay([a[0], a[0]], [b[0], b[0]]))
