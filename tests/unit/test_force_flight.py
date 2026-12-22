import pytest
import torch

from scripts.force_flight import Force, history, integrate, labels, objective
from scripts.flight_context import update
from scripts.direction_chain import observe
from scripts.dynamics_trial import Bank, Dynamics


def series():
    s = torch.zeros(2, 41, 6)
    s[:, :, 4] = 1
    s[:, :, 0] = torch.arange(41) * 0.05
    s[:, :, 1] = torch.arange(41) * 0.10
    return s


def test_force_decomposition_and_constant_acceleration():
    h = series()
    obs = history(h[:, :21])
    assert obs.shape == (2, 11)
    torch.testing.assert_close(obs[:, 7:10], torch.tensor([[1.0, 0.0, 0.0]]).expand(2, -1))
    y = labels(h, None)
    torch.testing.assert_close(y[:, :, 5:8], torch.zeros(2, 4, 3), atol=3e-6, rtol=0)
    z = torch.nan_to_num(y[:, :, :8]).asinh()
    v = integrate(obs, z, "carry")
    torch.testing.assert_close(v, h[:, 25::5, :3])
    torch.testing.assert_close(integrate(obs, z, "learned"), v)
    torch.testing.assert_close(integrate(obs, z, "axial")[:, :, 0], torch.ones(2, 4))


def test_side_change_and_velocity_recovery():
    h = series()
    h[:, 21:, 0] = 1
    y = labels(h, None)
    obs = history(h[:, :21])
    z = torch.nan_to_num(y[:, :, :8]).asinh()
    torch.testing.assert_close(integrate(obs, z, "learned"), h[:, 25::5, :3])
    assert objective(z, y, obs).item() < 1.0e-8
    assert objective(torch.ones_like(z), y, obs) > 0
    with pytest.raises(ValueError):
        integrate(obs, z, "wind")
    with pytest.raises(ValueError):
        history(h)


def test_missing_orientation_skips_integration_loss_without_nan_gradients():
    h = series()
    h[0, 4, 3:] = 0
    h[1, 27, 3:] = 0
    y = labels(h, None)
    assert y[0, :, 5:].isnan().all()
    assert y[1, 0, 5:].isfinite().all() and y[1, 1:, 8:].isnan().all()
    obs = history(h[:, :21])
    assert obs[:, 10].tolist() == [0.0, 1.0]
    z = torch.ones(2, 4, 8, requires_grad=True)
    objective(z, y, obs).backward()
    assert z.grad is not None and z.grad.isfinite().all()
    assert not z.grad[0, :, 5:].any()


def test_no_future_or_control_signal_and_feedback_is_per_flight():
    torch.manual_seed(9)
    s = series()
    b = Bank(s, torch.ones(2, 4, 25), ["one", "two"])
    encoder = Dynamics().eval()
    model = Force("learned").eval()

    def predict():
        x, r = observe(b, encoder)
        return model(torch.cat([x, history(b.series[:, :21])], 1), r)

    before = predict()
    s[:, 21:] = torch.nan
    b.command[:] = torch.nan
    for a, z in zip(before, predict(), strict=True):
        torch.testing.assert_close(a, z, rtol=0, atol=0)
    v, q, k = [x.unsqueeze(0) for x in before]
    past = torch.ones(1, 2, 4, dtype=torch.long)
    adapted = update(v, q, k, past, True, episodes=torch.tensor([[0, 1]]))
    torch.testing.assert_close(v, adapted)


@pytest.mark.parametrize("mode", ["axial", "carry", "learned"])
def test_zero_initialized_force_correction_matches_parent(mode):
    from scripts.flight_load import Load

    s = series()
    bank = Bank(s, torch.empty(0), ["one", "two"])
    parent = Load().eval()
    model = Force(mode).eval()
    model.load_state_dict({**model.state_dict(), **parent.state_dict()})
    x, route = observe(bank, Dynamics().eval())
    features = torch.cat([x, history(s[:, :21])], 1)
    for old, new in zip(parent(x, route), model(features, route), strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_refreshing_latent_keeps_observed_force_features_and_gradients():
    from scripts.context_trial import refresh_latent

    h = series()[:, :21]
    encoder = Dynamics()
    x, _ = observe(Bank(h, torch.empty(0), ["a", "b"]), encoder)
    original = torch.cat([x, history(h)], 1).detach().unsqueeze(0)
    masked = original.clone()
    masked[..., 110:174] = torch.nan
    out = refresh_latent(encoder, masked, h)
    torch.testing.assert_close(out, original)
    out.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.encoder.parameters())
    with pytest.raises(ValueError):
        refresh_latent(encoder, masked, series())


def test_encoder_screen_rejects_unmatched_training():
    from scripts.force_encoder import verify_pair

    ref = dict(draws="a", exposure="b", pxSeen=300, initial_lr=0.001, params=90000)
    verify_pair(ref.copy(), ref)
    for key in ref:
        with pytest.raises(ValueError):
            verify_pair({**ref, key: None}, ref)
