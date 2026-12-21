import pytest
import torch

from scripts.flight_entry import Entry, classes, arrivals, readout, loss, observations
from scripts.flight_lift import Lift
from scripts.flight_brake import CONTEXT
from scripts.compass_flight import turn, turn_ids


def test_arrival_handles_early_transient_reentry_and_no_visit():
    v = torch.zeros(1, 21, 3)
    v[0, 1, 0] = 1
    v[0, 13, 1] = 0.25
    v[0, 20, 0] = 2
    y, labels = arrivals(v)
    assert labels.tolist() == [[5, 0, 4, 2, 4, 4, 4]]
    assert y.item() == 1
    with pytest.raises(ValueError):
        arrivals(v[:, :20])


def test_marginal_excludes_never_and_uses_known_class_at_issue():
    z = torch.zeros(2, 7, 10)
    now = torch.tensor([0, 3])
    expected = torch.full((2, 7), 0.4)
    expected[torch.arange(2), now] = 0.5
    torch.testing.assert_close(readout(z, now).exp(), expected)
    z[:, :, 4] = 1000
    assert torch.isfinite(readout(z, now)).all()
    assert readout(z, now).argmax(1).tolist() == [0, 3]


def test_entry_supervision_only_changes_gradients_and_preserves_heading_symmetry():
    h = torch.randn(4, 21, 6)
    p = torch.randn(4, 4, 7)
    x = observations(h, p)
    idx = turn_ids(1)
    rotated = turn(h.reshape(-1, 3), 1).reshape_as(h)
    rev = observations(rotated, p[:, :, idx.argsort()])
    torch.testing.assert_close(x, rev[:, idx])
    with pytest.raises(ValueError):
        observations(torch.cat((h, h[:, 1:]), 1), p)
    terminal, first = arrivals(h[:, :, :3])
    raw = torch.randn(4, 7, 10, requires_grad=True)
    now = classes(h.flip(1))
    gradients = []
    for mode in ("terminal", "arrival", "presence"):
        pred, obj = loss(raw, now, terminal, first, mode)
        torch.testing.assert_close(pred, readout(raw, now))
        grad = torch.autograd.grad(obj, raw)[0]
        assert grad.isfinite().all()
        gradients.append(grad)
    assert not torch.equal(gradients[0], gradients[1])
    assert not torch.equal(gradients[1], gradients[2])


def test_entry_uses_only_measured_history_and_keeps_parent_frozen():
    net = Entry(Lift())
    assert all(p.requires_grad == name.startswith("entry.") for name, p in net.named_parameters())
    x = torch.randn(3, CONTEXT + 126)
    ids = torch.tensor([0, 1, 0])
    logits = net(x, ids)[0]
    assert logits.shape == (3, 4, 7) and logits.isfinite().all()
    torch.testing.assert_close(logits[0], net(x[:1], ids[:1])[0][0], atol=2e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        net(torch.cat([x, x], 1), ids)


def test_entry_never_consumes_future_samples_commands_or_recording_names():
    from scripts.dynamics_trial import Bank, Dynamics
    from scripts.entry_trial import prepare

    torch.manual_seed(220)
    data = torch.randn(3, 41, 6)
    changed = data.clone()
    changed[:, 21:, :3] = torch.tensor([0.0, 4.0, 0.0])
    data[:, 21:, :3] = torch.tensor([0.0, -3.0, 0.0])
    base = Lift().eval()
    encoder = Dynamics().eval()
    a = prepare(Bank(data, torch.ones(3, 4, 25), ["a", "b", "c"]), 20, encoder, base)
    b = prepare(Bank(changed, torch.empty(0), ["1", "2", "3"]), 20, encoder, base)
    torch.testing.assert_close(a.inputs, b.inputs, atol=0, rtol=0)
    assert not a.inputs.requires_grad
    assert torch.equal(a.logits, b.logits)
    assert (a.outcome == 4).all() and (b.outcome == 3).all()
    assert not torch.equal(a.later, b.later)
