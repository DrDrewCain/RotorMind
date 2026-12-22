import numpy as np
import pytest
import torch

from scripts.optic_flight import rays, motion, exposure, flow_history, Optic


def test_ray_rotation_cancels_a_turn_in_place():
    p = np.array([[0.1, -0.15], [0.32, 0.21], [-0.13, 0.25]])
    yaw = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    a = rays(p, np.eye(3))
    b = rays(p @ yaw[:2, :2], yaw)
    np.testing.assert_allclose(a, b, atol=1e-7)
    np.testing.assert_allclose(motion(a, b, 0.25, np.ones(3))[:, 1:], 0, atol=1e-6)


def test_approaching_a_wall_is_positive_and_receding_negative():
    x = np.linspace(-1.4, 1.4, 24)
    f = np.stack([x, np.ones_like(x)], 1)
    a = rays(f / 3, np.eye(3))
    b = rays(f / 2.75, np.eye(3))
    v = np.array([0.0, 0.0, 1.0])
    close = motion(a, b, 0.25, v)
    away = motion(b, a, 0.25, -v)
    assert close.shape == (7, 10) and close[5, 0] > 0.9 and close[6, 0] == 0
    assert close[5, -1] > 0.1 and away[5, -1] < -0.1
    assert not motion(a[:0], b[:0], 0.25, v).any()
    with pytest.raises(ValueError):
        motion(a, b, 0, v)
    with pytest.raises(ValueError):
        motion(a, b * np.nan, 0.25, v)


def test_prior_pose_only_and_strict_camera_deadline():
    t = np.arange(300, dtype=np.int64) * 5000000
    assert exposure(t, 200, int(t[200]), int(t[194]) - 1) == 193
    for stamp in (int(t[194]) + 1, int(t[200]) + 1, int(t[177])):
        with pytest.raises(ValueError):
            exposure(t, 200, int(t[200]), stamp)
    with pytest.raises(ValueError):
        exposure(t, 200, int(t[199]), int(t[190]))


def test_visual_context_is_prefix_only_resets_per_flight_and_keeps_missing():
    x = torch.randn(6, 7, 16)
    x[2] = 0
    ids = ["a"] * 3 + ["b"] * 3
    z = flow_history(x, ids, 1)
    assert z.shape == (6, 7, 32)
    assert not z[0, :, 16:].any() and not z[3, :, 16:].any()
    assert not z[2, :, :16].any()
    torch.testing.assert_close(z[4, :, 16:], x[3])
    torch.testing.assert_close(flow_history(x[:4], ids[:4], 1), z[:4])
    with pytest.raises(ValueError):
        flow_history(x, ids, 2)
    with pytest.raises(ValueError):
        Optic("unknown")


def test_approach_velocity_uses_only_the_original_forecast_clock():
    from scripts.optic_frames import observed_velocity

    samples = torch.arange(201, dtype=torch.float32)[:, None].expand(-1, 3).clone()
    expected = samples[140:191:10].mean(0).numpy()
    samples[torch.arange(len(samples)) % 10 != 0] = torch.nan
    samples[191:] = torch.nan
    np.testing.assert_array_equal(observed_velocity(samples, 200, 137, 193), expected)
    with pytest.raises(ValueError):
        observed_velocity(samples, 200, 150, 201)


def test_ablation_removes_both_current_and_past_flow():
    from scripts.optic_flight import predictors

    visual = torch.randn(5, 7, 2, 16)
    before = visual.flatten(2).clone()
    logits = torch.randn(5, 4, 7)
    history = torch.randn(5, 740)
    visual[:, :, :, 6:] += 1
    for key in ("blind", "rotation"):
        torch.testing.assert_close(
            predictors(logits, history, before, key),
            predictors(logits, history, visual.flatten(2), key),
        )
    assert not torch.equal(
        predictors(logits, history, before, "flow"),
        predictors(logits, history, visual.flatten(2), "flow"),
    )


def test_rejects_changed_clock_and_false_camera_support():
    from scripts.optic_trial import checked

    observations = dict(
        ticks=torch.tensor([200, 400]), features=torch.zeros(2, 7, 16), counts=[0, 0]
    )
    assert checked(observations, 2, 1).shape == (2, 7, 16)
    with pytest.raises(ValueError):
        checked(observations, 2, 4)
    with pytest.raises(ValueError):
        checked(observations, 1, 1)
    observations["features"][0, 0, 7] = 2
    with pytest.raises(ValueError):
        checked(observations, 2, 1)


def test_zero_correction_matches_reference_then_uses_only_unmasked_inputs():
    torch.manual_seed(91)
    model = Optic("flow").eval()
    x = torch.randn(4, 740)
    inputs = torch.cat((x, torch.randn(4, 224)), 1)
    route = torch.zeros(4, dtype=torch.long)
    with torch.no_grad():
        previous = super(Optic, model).estimate(x, route)
        for a, b in zip(model.estimate(inputs, route), previous, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        model.correction[2].weight.normal_()
        a = model.estimate(inputs, route)[0]
        inputs[:, 740:] = 0
        b = model.estimate(inputs, route)[0]
        assert not torch.equal(a, b)


def test_vertical_motion_is_observable_on_a_wall_below_the_horizon():
    wall = np.column_stack((np.linspace(-0.35, 0.35, 30), np.full(30, -0.4)))
    before = rays(wall, np.eye(3))
    after = rays(wall - [0, 0.1], np.eye(3))
    v = np.array([0.0, 1.0, 0.0])
    old = motion(before, after, 0.25, v)
    assert old[3, 0] == 0 and old[4, 0] == 1
    new = motion(before, after, 0.25, v, transverse=True)
    assert new[3, 0] == new[4, 0] == 1 and new[3, 2] > 0 and new[4, 2] < 0
    assert new[5, 0] == new[6, 0] == 0
    np.testing.assert_allclose(new[0], old[0])
    stopped = motion(before, before, 0.25, v * 0, transverse=True)
    assert not stopped[:, 1:].any()


def test_transverse_study_rejects_a_mismatched_control_or_clock():
    from copy import deepcopy
    from scripts.optic_trial import compare_geometry

    def score(key):
        return dict(
            trace=key,
            fixed=dict(correct=9, changed=dict(correct=4)),
            adaptive=dict(correct=9, changed=dict(correct=4)),
        )

    def trial():
        return dict(
            progress=dict(
                scores={"euroc": {k: score(k) for k in ("baseline", "blind", "rotation", "flow")}}
            ),
            checks={"euroc": True},
        )

    previous = trial()
    new = deepcopy(previous)
    compare_geometry(new, previous)
    assert not new["checks"]["euroc"]
    new["progress"]["scores"]["euroc"]["blind"]["trace"] = "different"
    with pytest.raises(ValueError):
        compare_geometry(new, previous)
