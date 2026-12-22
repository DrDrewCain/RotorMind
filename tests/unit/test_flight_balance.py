import numpy as np
import pytest

from scripts.flight_balance import Readout, design


def frame(axis):
    history = np.zeros((21, 6))
    history[:, 4] = 1
    history[-1, 0] = axis
    return history


def test_feedback_only_applies_on_the_next_tick_and_separates_changes():
    learner = Readout()
    p = np.full((4, 7), 1 / 7)
    h = frame(1)
    assert learner.issue(0, h, p) == (0, 0)
    assert learner.mass.sum() == 0
    h[0] = h[-1]
    learner.issue(1, h, p)
    assert learner.mass.tolist() == [1, 0]
    h[-1, 0] = -1
    learner.issue(2, h, p)
    np.testing.assert_allclose(learner.mass, [0.995, 1])
    assert learner.scales()[0] > learner.scales()[1]
    with pytest.raises(ValueError):
        learner.issue(2, h, p)
    assert learner.issue(4, h, p) == (0, 0)
    assert not learner.mass.any()


def test_reject_missing_or_future_data_without_mutating_pending_state():
    learner = Readout()
    p = np.full((4, 7), 1 / 7)
    learner.issue(0, frame(1), p)
    for h, q in [(frame(1), p), (np.zeros((41, 6)), p), (frame(0), p * 2), (frame(0), p * np.nan)]:
        with pytest.raises(ValueError):
            learner.issue(1, h, q)
    assert learner.last == 0 and learner.mass.sum() == 0


def test_readout_matrix_solve_fits_known_constant_outcome():
    p = np.full((4, 7), 1 / 7)
    h = frame(0)
    h[:, 1] = 1
    r = Readout()
    r.issue(0, h, p)
    for i in range(1, 40):
        assert r.issue(i, h, p) == (3, 3)
    assert r.mass[1] == 0 and r.mass[0] > 30
    assert design(h, p).shape[0] == 7


def test_wall_clock_and_batch_have_identical_delayed_updates():
    import torch
    from scripts.balance_trial import predict
    from scripts.flight_dynamics import Dynamics
    from scripts.flight_observer import BalanceObserver
    from scripts.flight_rollout import Rollout
    from scripts.inertial_stream import Stream, Windows

    rng = torch.Generator().manual_seed(815)
    track = torch.randn(241, 6, generator=rng)
    h = track[20 * torch.arange(12)[:, None] + torch.arange(21)]
    s = torch.randn(12, 20, 12, generator=rng)
    net = Dynamics().eval()
    model = Rollout(supervise=True).eval()
    expected = predict(Stream(Windows(h, s, torch.empty(0)), ["a"] * 7 + ["b"] * 5), net, model)
    for arm in ("uniform", "balanced"):
        online = BalanceObserver(net, model, arm)
        for i in range(12):
            event = online.issue(i if i < 7 else i + 1, h[i], s[i])
            assert event["forecast"][-1] == int(expected[arm][2][i])
            assert event["fixed"] == expected[arm][0][i].tolist()
            assert event["updates"] == (i if i < 7 else i - 7)
            assert sum(event["mass"]) <= event["updates"]
