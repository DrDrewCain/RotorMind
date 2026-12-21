"""Checks for the held-out motion-capture replay."""

import numpy as np
import pytest
import torch

from scripts.miluv_field import align_streams, ordered, validate, family


def logs():
    t = np.arange(601) * 0.005
    x = np.zeros((len(t), 8))
    x[:, 0] = t
    x[:, 1] = 2 * t
    x[:, 3] = t
    x[:, 7] = 1
    a = np.zeros((len(t), 7))
    a[:, 0] = t
    a[:, 6] = 9.81
    return x, a


def test_trailing_velocity_and_no_access_to_later_measurements():
    x, a = logs()
    v, ok = align_streams(x, a)
    assert ok.all()
    torch.testing.assert_close(
        v[0], torch.tensor([2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    x[221:, 1] += 200
    a[221:, 1] += 1000
    torch.testing.assert_close(v[:201], align_streams(x, a)[0][:201])


def test_stale_pose_endpoint_and_lagged_endpoint_invalidate_windows():
    x, a = logs()
    _, ok = align_streams(np.delete(x, np.arange(101, 120), axis=0), a)
    assert ok[95] and not ok[96] and ok[100] and not ok[116] and ok[120]


def test_late_imu_is_discarded_instead_of_sorted():
    _, a = logs()
    a[:5, 0] = [0.0, 0.01, 0.003, 0.007, 0.01]
    t, b = ordered(a)
    assert t[:3].tolist() == [0, 10_000_000, 25_000_000] and len(b) == 598


def test_bad_inputs_fail_closed():
    x, a = logs()
    x[3, 7] = 0
    with pytest.raises(ValueError):
        align_streams(x, a)
    a[5, 3] = np.nan
    with pytest.raises(ValueError):
        ordered(a)
    with pytest.raises(ValueError):
        validate({}, set())


def test_family_does_not_depend_on_the_recording_site():
    assert family("cirObstacles_1_random3_0") == "random"
    assert family("default_1_remoteControlLowPace_0_v2") == "piloted"
    assert family("default_1_circular3D_0") == "structured"


def test_pass_requires_support_controls_confidence_and_all_groups():
    from scripts.miluv_field import SPEC
    from scripts.miluv_trial import passes
    import json
    import copy

    spec = json.loads(SPEC.read_bytes())
    minimum = spec["minimum"]
    sample = dict(
        correct=910,
        accuracy=0.91,
        macroRecall=0.90,
        changed=dict(n=100, correct=90),
        steady=dict(n=900),
        climbs=30,
        climbsCorrect=27,
    )
    arm = dict(
        fixed=sample,
        adaptive=copy.deepcopy(sample),
        intervals=dict(fixed=[0.90, 0.95], adaptive=[0.90, 0.95]),
    )
    results = {
        name: {k: copy.deepcopy(arm) for k in spec["models"]} for name in [*spec["groups"], "all"]
    }
    assert passes(spec, results, minimum)
    assert not passes(spec, results, {**minimum, "classes": 6})
    for path, k, v in [
        (("structured", "primary", "adaptive"), "accuracy", 0.89),
        (("all", "primary", "fixed"), "climbsCorrect", 26),
        (("all", "primary", "intervals"), "adaptive", [0.89, 0.95]),
        (("all", "rotor", "fixed"), "correct", 911),
        (("all", "primary", "adaptive", "changed"), "correct", 89),
    ]:
        changed = copy.deepcopy(results)
        item = changed
        for key in path:
            item = item[key]
        item[k] = v
        assert not passes(spec, changed, minimum)
