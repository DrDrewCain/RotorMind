import numpy as np
import pytest
import torch
from scripts import px4_trial as px


def test_sih_metadata_overrides_a_physical_controller_label():
    assert not px.eligible("sih-quadcopter-x", "PX4_FMU_V6X")
    assert not px.eligible("x500", "PX4_SITL")
    assert not px.eligible("unknown", "PX4_FMU_V6X")
    assert px.eligible("x500", "PX4_FMU_V6X")


def test_native_history_is_causal_even_at_irregular_rates():
    stamps = np.arange(30_000, 20_000_000, 99_000)
    anchors = np.arange(15_000_000, 19_000_000, 1_000_000)
    values = np.zeros((len(stamps), 3))
    values[stamps > anchors[0], 0] = 1
    v, ticks, lag = px.clock(stamps, values, anchors)
    assert v[ticks[0]].tolist() == [0, 0, 0]
    assert v[ticks[0] + 200].tolist() == [0, 0, -1]
    assert torch.equal(ticks[:-1] + 200, ticks[1:])
    assert lag == max((np.r_[anchors, anchors[-1]+1_000_000] - stamps[0]) % 99_000)
    values[stamps > anchors[0]] = 2
    assert torch.equal(px.clock(stamps, values, anchors)[0][:ticks[0]+1], v[:ticks[0]+1])


def test_reject_short_history_future_feedback_and_nonmonotonic_clock():
    stamps = np.arange(0, 20_000_000, 100_000)
    values = np.zeros((len(stamps), 3))
    for times in [[10_000_000], [18_000_000, 18_100_000], [21_000_000]]:
        with pytest.raises(ValueError):
            px.clock(stamps, values, np.array(times))
    with pytest.raises(ValueError):
        px.clock(stamps[::-1], values, np.array([15_000_000]))


def test_interleaved_training_keeps_equal_source_weight():
    batches = [torch.full((10, 2), 3.0), torch.full((5, 2), 6.0)]
    ids = px.indices([len(x) for x in batches], torch.Generator().manual_seed(1))
    selected = torch.cat(batches)[ids]
    assert (selected[:, 0] == 6).sum().item() == 64
    assert (selected[:, 0] == 3).sum().item() == 64


def test_native_clock_rejects_stale_feedback():
    times = np.r_[np.arange(0, 15_000_001, 100_000), np.int64(17_000_000)]
    with pytest.raises(ValueError, match="stale outcome"):
        px.clock(times, np.zeros((len(times), 3)), np.array([15_000_000]))


def test_replay_resets_bias_and_does_not_learn_from_future_targets():
    torch.manual_seed(31)
    x = torch.randn(8, 7, 9)
    net = px.Forecast(9).eval()
    ckpt = dict(model=net.state_dict(), hash=px.fingerprint(net), mean=torch.zeros(9), std=torch.ones(9))
    b = px.Example(x, torch.randn(8, 7), torch.zeros(8, dtype=torch.long), torch.arange(8) % 7)
    rows = px.score({"a": b, "b": b}, ckpt, None)
    assert [r["probabilities"] for r in rows[:8]] == [r["probabilities"] for r in rows[8:]]
    b.y[3:] = (b.y[3:] + 1) % 7
    changed = px.score({"a": b}, ckpt, None)
    assert [r["probabilities"] for r in rows[:4]] == [r["probabilities"] for r in changed[:4]]
    assert rows[4]["probabilities"] != changed[4]["probabilities"]
    assert [r["fixed"] for r in rows[:8]] == [r["fixed"] for r in changed]
    with pytest.raises(ValueError, match="Unmatched"):
        px.score({"a": b}, ckpt, {"a": rows[:8]})


def test_intermediate_px4_targets_use_only_observed_native_samples():
    from scripts.axis_extension import anchored
    stamps = np.arange(0, 22_000_000, 80_000)
    ticks = np.arange(15_000_000, 21_000_000, 1_000_000)
    v = np.zeros((len(stamps), 3))
    v[:, 1] = stamps / 1000000
    values, idx, _ = px.clock(stamps, v, ticks)
    x = anchored(values, idx)
    assert x.shape == (6, 5, 9, 3)
    for j, offset in enumerate((0, 250000, 500000, 750000, 1000000)):
        np.testing.assert_allclose(x[:, j, -1, 0], ((ticks + offset) // 80000) * 0.08)
    np.testing.assert_allclose(x[0, 0, 0, 0], 14)
    assert torch.equal(x[1:, 0], x[:-1, -1])
