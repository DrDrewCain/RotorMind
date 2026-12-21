import numpy as np
import torch
import pytest
from scripts.kios_field import nominal, clocks, independent_pass, convert


def test_nominal_sensor_frames_are_causal_and_aligned():
    z = torch.zeros(51, 12)
    z[:, 0] = torch.arange(51)
    w = nominal(z)
    assert w.series.shape == (4, 41, 6)
    assert w.series[0, :5, 0].tolist() == [0, 0, 1, 1, 2]
    assert torch.equal(w.series[1:, :21], w.series[:-1, 20:])
    assert w.series[:, 20, 0].tolist() == [10, 20, 30, 40]
    z[11:] = 999
    altered = nominal(z)
    assert torch.equal(w.series[0, :21], altered.series[0, :21])
    assert torch.equal(w.sensor[0], altered.sensor[0])
    assert w.series[0, -1, 0] != altered.series[0, -1, 0]


def test_clock_breaks_at_incomplete_seconds_and_gaps():
    t = np.repeat(
        np.array([4, 5, 6, 7, 8, 9, 10, 14, 15, 16]), [10, 10, 10, 7, 10, 10, 10, 10, 10, 10]
    )
    assert list(clocks(t)) == [(0, 30), (37, 67), (67, 97)]
    with pytest.raises(ValueError):
        list(clocks(t[::-1]))


def test_accel_in_world_and_rate_from_body():
    v = np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 2**-0.5, 2**-0.5, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0]])
    x = convert(v)
    torch.testing.assert_close(
        x,
        torch.tensor([[1.0, 3.0, -2.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 4.0, 6.0, -5.0]]),
        rtol=0,
        atol=1e-5,
    )
    v[0, 5] = 0.0
    with pytest.raises(ValueError):
        convert(v)


def test_population_and_class_guards_do_not_allow_easy_hovers():
    score = dict(
        n=5000,
        correct=4700,
        accuracy=0.94,
        macroRecall=0.93,
        changed=dict(n=400, correct=390),
        climbs=100,
        climbsCorrect=93,
        steady=dict(n=4600),
    )
    item = dict(
        fixed=score, adaptive=score, intervals=dict(fixed=[0.91, 0.95], adaptive=[0.92, 0.96])
    )
    results = dict(control=item, rotor=item, rollout=item)
    assert independent_pass(results, 20, 7)
    assert not independent_pass(results, 19, 7)
    assert not independent_pass(results, 20, 6)
    for values in (
        dict(climbs=0),
        dict(climbsCorrect=80),
        dict(changed=dict(n=400, correct=120)),
        dict(n=2900),
    ):
        bad = dict(item, adaptive=dict(score, **values))
        assert not independent_pass(dict(results, rollout=bad), 20, 7)


def test_restart_starts_new_segment_even_when_clock_goes_back():
    from scripts.kios_field import segments

    t = np.repeat([7, 8, 9, 1, 2, 3, 6, 7, 8], 10)
    assert list(segments(t)) == [(0, 30), (30, 60), (60, 90)]


def test_repeated_timestamps_are_never_assigned_to_either_segment():
    from scripts.kios_field import segments

    t = np.repeat([1, 2, 3, 4, 4, 5, 6, 7], 10)
    assert list(segments(t, {4})) == [(0, 30), (50, 80)]
    assert list(segments(np.repeat([1, 2, 3, 4, 5, 6, 7], 10), {4})) == [(0, 30), (40, 70)]


def test_small_norm_drift_allowed_but_nonphysical_rotations_fail():
    x = np.zeros((1, 13))
    x[:, 6] = 0.996
    assert convert(x)[0, 4].item() == 1.0
    x[:, 6] = 0.97
    with pytest.raises(ValueError):
        convert(x)


def test_one_segment_cannot_reuse_the_same_moving_window(tmp_path, monkeypatch):
    from scripts import kios_field

    # Four seconds of repeating motion produce two identical rolling forecasts.
    rows = np.zeros((40, 16))
    rows[:, 0] = 1
    rows[:, 1] = np.arange(40)
    rows[:, 2] = np.arange(40) // 10
    rows[:, 3] = np.arange(40) % 10
    rows[:, 9] = 1
    monkeypatch.setattr(kios_field, "read", lambda _: rows)
    with pytest.raises(ValueError, match="velocity window"):
        kios_field.load(tmp_path / "test.csv", 1, set())


def test_metadata_cannot_unlock_a_different_checkpoint(tmp_path):
    from scripts.kios_trial import load_models

    (tmp_path / "checkpoints.json").write_text("{}")
    with pytest.raises(ValueError, match="Unregistered trial"):
        load_models(tmp_path, tmp_path / "absent.pt")
