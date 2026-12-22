import numpy as np
import torch
from scripts.flight_dynamics import Dynamics, observed_actions, probe, velocity_metrics


def test_route_free_does_not_see_realized_commands_or_later_targets():
    torch.manual_seed(8311)
    net = Dynamics().eval()
    h = torch.randn(5, 21, 6)
    u = torch.randn(5, 4, 25)
    a = net(h)
    b = net.conditional(h, u)
    u[:, 2:] *= -5
    assert torch.equal(net(h), a)
    assert torch.equal(net.conditional(h, u)[:, :2], b[:, :2])
    assert not torch.equal(net.conditional(h, u)[:, 2:], b[:, 2:])
    assert torch.equal(a, net.conditional(h, torch.zeros_like(u)))


def test_actuation_clock_mask_has_no_forward_fills_across_gaps():
    t = np.array([0, 52000, 99000, 1100000], dtype=np.int64)
    x = np.arange(12).reshape(-1, 3).astype("float32")
    u = observed_actions(t, x, np.array([0]))
    assert u.shape == (1, 20, 4)
    assert u[0, 0, -1] == 0
    assert u[0, 1, -1] == 1 and u[0, 1, 0] == 6
    assert not u[0, 3:].any()


def test_probe_train_only_and_skill_vs_persistence():
    torch.manual_seed(1)
    x = torch.randn(100, 3)
    pred = probe(x, x * 2, x[:10])
    torch.testing.assert_close(pred, 2 * x[:10], atol=0.02, rtol=0.01)
    assert velocity_metrics(x, x + 1, x)["skill"] == 0.0
    assert velocity_metrics(x, x + 1, x + 1)["skill"] == 1.0
    assert velocity_metrics(x, x, x)["skill"] is None


def test_online_does_not_read_unconfirmed_targets_and_resets():
    from scripts.flight_dynamics import online

    v = torch.ones(4, 3)
    y = torch.ones(4, 4, 3)
    p = torch.zeros_like(y)
    flights = ["a", "a", "a", "b"]
    first = online(v, y, p, flights)
    torch.testing.assert_close(first[:, 0, 0], torch.tensor([0, 0.1, 0.19, 0]))
    y[2:] *= 100
    assert torch.equal(first, online(v, y, p, flights))
