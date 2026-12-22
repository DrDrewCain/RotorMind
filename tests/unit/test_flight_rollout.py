from __future__ import annotations
import pytest
import torch
from scripts.flight_dynamics import Dynamics, inputs
from scripts.flight_rollout import Rollout, future_targets
from scripts.inertial_stream import Windows
from scripts.instrument_motion import encode


def test_future_state_supervision_is_detached_and_not_an_input():
    g = torch.Generator().manual_seed(8038)
    h = torch.randn(7, 41, 6, generator=g)
    sensor = torch.randn(7, 20, 12, generator=g)
    net = Dynamics().eval()
    actual = future_targets(h, net)
    assert not actual.requires_grad
    for i in range(4):
        offset = 5 * (i + 1)
        torch.testing.assert_close(actual[:, i], net.encoder(inputs(h[:, offset : offset + 21])))
    with pytest.raises(ValueError):
        future_targets(h[:, :21], net)
    model = Rollout(supervise=True).eval()
    a = encode(Windows(h, sensor, torch.empty(0)), net)
    b = encode(Windows(h[:, :21], sensor, torch.empty(0)), net)
    p, z = model.forecast(a)
    assert z.shape == (len(h), 4, 64)
    torch.testing.assert_close(p.logits, model(b).logits)
    p.logits.sum().backward()
    assert all(t.grad is not None and t.grad.isfinite().all() for t in model.step.parameters())
    assert all(t.grad is None for t in net.parameters())
    control = Rollout(supervise=False).eval()
    control.load_state_dict(model.state_dict())
    torch.testing.assert_close(control(b).logits, p.logits)
    rpm = torch.zeros(len(h), 5, 2)
    loss_args = (a, h[:, 20::5, :3], rpm, True, None)
    assert model.training_loss(*loss_args, target=actual) > control.training_loss(
        *loss_args, target=actual
    )
    with pytest.raises(ValueError):
        model.training_loss(*loss_args, target=None)
