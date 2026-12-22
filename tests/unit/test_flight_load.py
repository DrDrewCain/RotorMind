import numpy as np
import pytest
import torch

from scripts.flight_load import Load, effort, targets, objective


def test_thrust_changes_use_disjoint_quarters_and_no_backfill():
    t = np.arange(-200000, 1000001, 50000, dtype=np.int64)
    u = np.repeat(np.array([-0.4, -0.5, -0.4, -0.3, -0.2]), 5)
    anchor = np.array([0], dtype=np.int64)
    result = effort(t, u, anchor)
    torch.testing.assert_close(result, torch.tensor([[2.0, 0.0, -2.0, -4.0]]))
    u[6] = np.nan
    assert torch.isnan(effort(t, u, anchor)[0, 0])
    assert torch.isfinite(effort(t, u, anchor)[0, 1:]).all()
    assert torch.isnan(effort(t[1:], u[1:], anchor)).all()
    assert torch.isnan(effort(t[:0], u[:0], anchor)).all()
    with pytest.raises(ValueError):
        effort(t[::-1], u[::-1], anchor)


def test_reference_is_gravity_compensated_and_respects_missing_attitude():
    h = torch.zeros(1, 41, 6)
    h[:, :, 4] = 1
    h[0, 21:, 1] = torch.arange(1, 21) * 0.05
    a = targets(h)
    assert torch.equal(a[0, :, :3], torch.zeros(4, 3))
    torch.testing.assert_close(a[0, :, 3], torch.ones(4))
    assert torch.isnan(a[..., 4]).all()
    h[0, 26, 4] = 0
    b = targets(h)
    assert torch.isnan(b[0, 1]).all()
    torch.testing.assert_close(b[0, [0, 2, 3], :4], a[0, [0, 2, 3], :4])


def test_classification_uses_only_measured_prefix_and_no_teacher_forcing():
    from scripts.dynamics_trial import Bank, Dynamics
    from scripts.direction_chain import observe

    torch.manual_seed(5)
    model = Load().eval()
    f = Dynamics().eval()
    b = Bank(torch.randn(5, 41, 6), torch.randn(5, 4, 25), ["x"] * 5)
    fixed = model(*observe(b, f))
    b.series[:, 21:] = torch.nan
    b.command[:] = torch.nan
    modified = model(*observe(b, f))
    for x, y in zip(fixed, modified, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert fixed[0].shape == (5, 4, 7)


def test_unavailable_effort_has_zero_gradient():
    y = torch.zeros(8, 4, 5)
    y[:4, :, 4] = float("nan")
    z = torch.ones_like(y, requires_grad=True)
    loss = objective(z, y, "load")
    assert loss > objective(z, y, "tilt") > objective(z, y, "baseline")
    loss.backward()
    assert z.grad is not None and z.grad.isfinite().all()
    assert not z.grad[:4, :, 4].any()
    assert (z.grad[4:, :, 4] > 0).all()
    assert objective(z, y.fill_(float("nan")), "load") == 0
    with pytest.raises(ValueError):
        objective(z, y, "unknown")


def test_recovery_compares_same_valid_quarters_in_original_units():
    from scripts.load_recovery import errors

    truth = torch.zeros(3, 4, 5)
    truth[0, :, 4] = -2
    truth[1, 0, 4] = 2
    truth[1, 1:, 4] = torch.nan
    truth[2, :, 4] = torch.nan
    forecast = torch.nan_to_num(truth).asinh()
    flights = ["a/0", "a/1", "b/0"]
    result = errors(truth, forecast, forecast, flights)
    m = result["thrust"]
    assert m["n"] == 5 and m["flights"] == 1
    assert m["repeat"] == pytest.approx(0.1)
    assert m["load"] == pytest.approx(0, abs=1e-6) and "tilt" not in m
    assert m["quarters"][0]["n"] == 2 and m["quarters"][-1]["n"] == 1
    assert result["inclination"]["n"] == 12
    assert "thrust" not in errors(truth[2:], forecast[2:], forecast[2:], flights[2:])
    forecast[0, 1, 4] = torch.nan
    with pytest.raises(ValueError):
        errors(truth, forecast, forecast, flights)


def test_telemetry_clock_matches_the_last_observation_not_the_forecast():
    from scripts.public_flight import track_windows

    t = np.arange(61, dtype=np.int64) * 50000
    samples = torch.arange(61)[:, None]
    anchors, windows = track_windows(t, samples)
    assert anchors.tolist() == [1000000, 2000000]
    assert windows[:, 20, 0].tolist() == [20, 40]
    assert windows[:, -1, 0].tolist() == [40, 60]
    with pytest.raises(ValueError):
        track_windows(t[1:], samples)
