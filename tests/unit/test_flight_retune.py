from pathlib import Path

import pytest
import torch

from scripts.compass_flight import compass_inputs
from scripts.flight_dynamics import Dynamics
from scripts.flight_lift import SPATIAL, STATE, Lift
from scripts.flight_retune import Retuned, alignment


def sample():
    torch.manual_seed(946)
    dynamics = Dynamics().eval().requires_grad_(False)
    parent = Lift().eval()
    h = torch.randn(5, 21, 6)
    h[1::2, :, 0] += 4
    x, route = compass_inputs(h, dynamics)
    obs = torch.cat([x, torch.randn(5, SPATIAL + STATE - 740), h.flatten(1)], 1)
    return dynamics, parent, obs, route


def test_refresh_replaces_all_cached_latents_and_preserves_sparse_predictions():
    dynamics, parent, obs, route = sample()
    model = Retuned(parent, dynamics, "locked")
    assert set(route.tolist()) == {0, 1}
    expected = parent(obs[:, :-126], route)
    for i in range(4):
        obs[:, i * 185 + 110 : i * 185 + 174] = float("nan")
    torch.testing.assert_close(model(obs, route), expected, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        model(obs[:, :-1], route)
    with pytest.raises(ValueError):
        model(obs, 1 - route)
    with pytest.raises(ValueError):
        Retuned(parent, dynamics, "invalid")


@pytest.mark.parametrize("mode", ["locked", "direct", "joint"])
def test_encoder_receives_gradients_only_when_selected(mode: str):
    dyn, parent, x, route = sample()
    model = Retuned(parent, dyn, mode)
    loss = model(x, route)[0][:, -1, 3].mean()
    loss.backward()
    grads = {k.split(".")[0] for k, p in model.named_parameters() if p.grad is not None}
    assert grads == ({"lift"} if mode == "locked" else {"lift", "motion"})
    assert all(p.grad is None for p in dyn.parameters())
    if mode != "locked":
        assert any(
            p.grad is not None and p.grad.abs().max() > 0 for p in model.motion.encoder.parameters()
        )


def test_future_only_supervises_training_and_teacher_stays_fixed():
    dyn, parent, x, route = sample()
    model = Retuned(parent, dyn, "joint")
    h = x[:, -126:].reshape(-1, 21, 6)
    future = torch.randn_like(h).requires_grad_(True)
    before = model(x, route)
    alignment(model.motion, dyn, h, future).backward()
    assert future.grad is None
    assert any(p.grad is not None for p in model.motion.encoder.parameters())
    assert all(p.grad is None for p in dyn.parameters())
    torch.testing.assert_close(model(x, route), before)


def test_only_issued_motion_enters_training_inputs():
    from scripts.dynamics_trial import Bank
    from scripts.retune_trial import prepare

    series = torch.randn(4, 41, 6)
    b = Bank(series, torch.randn(4, 4, 25), list("abcd"))
    dyn = Dynamics()
    a = prepare(b, 20, dyn)
    changed = series.clone()
    changed[:, 21:] *= -1
    other = prepare(Bank(changed, -b.command, b.flights), 20, dyn)
    assert torch.equal(a.inputs, other.inputs)
    assert not torch.equal(a.later, other.later)
    assert not torch.equal(a.outcome, other.outcome)


def test_rollout_diagnostic_separates_measurements_from_supervision():
    from scripts.retune_audit import measure

    dyn = Dynamics().eval()
    history = torch.randn(6, 21, 6)
    future = torch.randn(6, 20, 6)
    snapshots = []
    hook = dyn.step.register_forward_pre_hook(lambda net, args: snapshots.append(args[0].clone()))
    a = measure(dyn, dyn, torch.cat((history, future), 1))
    b = measure(dyn, dyn, torch.cat((history, -future), 1))
    hook.remove()
    assert len(snapshots) == 8
    torch.testing.assert_close(snapshots[:4], snapshots[4:])
    assert set(a) == {"250", "500", "750", "1000"}
    assert a["1000"]["n"] == 6
    assert a["1000"]["vector_rmse"] != b["1000"]["vector_rmse"]


def test_diagnostics_reject_different_decoder():
    from scripts.retune_audit import diagnostics

    with pytest.raises(ValueError, match="identical"):
        diagnostics({"direct": Dynamics()}, Dynamics(), {"flight": torch.rand(5, 41, 6)})


def test_padded_future_attitude_is_never_reported_as_measured():
    from scripts.retune_audit import measure

    dyn = Dynamics().eval()
    x = torch.randn(4, 41, 6)
    x[:, 21:, 3:] = 0
    for measurement in measure(dyn, dyn, x).values():
        assert measurement["n"] == 4
        assert measurement["latent_n"] == 0
        assert measurement["latent_loss"] is None


def test_optimizer_cannot_silently_leave_the_encoder_out(tmp_path: Path):
    from scripts.revision_trial import optimize

    dyn, parent, _, _ = sample()
    net = Retuned(parent, dyn, "joint")
    with pytest.raises(ValueError, match="trainable layers"):
        optimize(
            tmp_path,
            "joint",
            net,
            [],
            7155,
            "reader.pt",
            lambda *_: (torch.empty(0), torch.empty(0)),
            optimizer=torch.optim.AdamW(net.lift.parameters()),
        )
