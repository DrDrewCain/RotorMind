import numpy as np
import pytest
from scripts.periodic_flight import MotionProjection


def test_pending_forecasts_delayed_until_outcome_is_measured():
    m = MotionProjection()
    prior = np.ones(7) / 7
    track = np.random.default_rng(517).normal(size=(141, 3))
    for i in range(7):
        prediction = m.predict(track[i * 20 : i * 20 + 21], prior)
        if not i:
            np.testing.assert_array_equal(prediction, prior)
        assert m.updates == max(0, 20 * i - 19)
        assert np.isclose(prediction.sum(), 1)
        assert (prediction >= 0).all()
    with pytest.raises(ValueError):
        m.predict(track[:21], prior)


def test_static_observations_cannot_manufacture_predictability():
    m = MotionProjection()
    prior = np.arange(1, 8) / 28
    for _ in range(15):
        np.testing.assert_array_equal(m.predict(np.zeros((21, 3)), prior), prior)
    assert m.trust == 0


def test_projector_recovers_regular_motion_and_prior_is_not_a_label():
    m = MotionProjection()
    t = np.arange(1001) * 0.05
    v = np.column_stack([np.sin(t), np.cos(2 * t) * 0.7, np.zeros_like(t)])
    prior = np.ones(7) / 7
    for start in range(0, 961, 20):
        m.predict(v[start : start + 21], prior)
    assert m.trust > 0.6
    np.testing.assert_allclose(m.forecast, v[1000], atol=0.04)
    for bad in (np.zeros(7), np.full(7, np.nan), np.ones(6) / 6):
        with pytest.raises(ValueError):
            m.predict(v[980:], bad)


def test_previous_event_pose_grid_keeps_issue_clock_and_horizon():
    import torch
    from scripts.periodic_trial import sample, STEP

    values = np.zeros((130, 7))
    values[:, 3] = 1.0
    values[:, 0] = np.arange(130) ** 2 / 1000
    t = np.arange(len(values)) * STEP // 2
    _, v, w = sample(t, values)
    assert w is not None
    values[45:, 0] *= -1
    _, _, new = sample(t, values)
    assert new is not None
    torch.testing.assert_close(w[0][0], new[0][0])
    assert not torch.equal(w[2][0], new[2][0])
    torch.testing.assert_close(w[2][0, -1], v[40])
    t[70:] += STEP * 2
    with pytest.raises(ValueError):
        sample(t, values)
