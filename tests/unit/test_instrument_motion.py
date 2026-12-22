import torch
from scripts.instrument_motion import encode, Forecast, loss, ARM
from scripts.inertial_stream import Windows
from scripts.flight_dynamics import Dynamics


def test_encoder_never_sees_future_or_rpm_and_control_has_no_imu() -> None:
    w = Windows(torch.randn(8, 41, 6), torch.randn(8, 20, 12), torch.randn(8, 5, 2))
    net = Dynamics().eval()
    first = encode(w, net)
    w.series[:, 21:] = torch.nan
    w.rpm[:] = torch.nan
    again = encode(w, net)
    for x, y in zip(first, again, strict=True):
        torch.testing.assert_close(x, y)
    control = Forecast(ARM[0]).eval()
    measured = Forecast(ARM[1]).eval()
    w.sensor[:] = 0
    plain = encode(w, net)
    assert torch.equal(control(first).logits, control(plain).logits)
    assert not torch.equal(measured(first).logits, measured(plain).logits)


def test_rpm_loss_is_training_only_with_fresh_esc_data() -> None:
    x = Windows(torch.randn(8, 41, 6), torch.randn(8, 20, 12), torch.zeros(8, 5, 2))
    z = encode(x, Dynamics().eval())
    net = Forecast(ARM[2]).eval()
    v = x.series[:, 20::5, :3]
    p = net(z)
    no_motor = loss(p, v, x.rpm, False)
    assert torch.equal(no_motor, loss(p, v, x.rpm, True))
    x.rpm[:, :, 1] = 1
    live = loss(p, v, x.rpm, True)
    assert live > no_motor
    live.backward()
    assert net.effort.weight.grad is not None and net.effort.weight.grad.abs().sum() > 0


def test_independent_gate_honors_intervals_support_regression_and_subgroups() -> None:
    from scripts.instrument_trial import passes

    m = dict(
        n=1200,
        correct=1120,
        accuracy=1120 / 1200,
        macroRecall=0.93,
        climbs=20,
        climbsCorrect=18,
        changed=dict(correct=91, n=100),
    )
    mode = ("adaptive", "fixed")
    scores = {arm: {key: m.copy() for key in mode} for arm in ARM}
    ci = dict(fixed=[0.91, 0.96], adaptive=[0.90, 0.96])
    meta = dict(
        flights=13, intervals=ci, support=[100, 200, 300, 20, 80, 200, 300], persistence=700
    )
    assert passes(scores, meta, True, [0.90, 0.95, 0.94, 0.93])
    assert not passes(scores, meta, True, [0.89, 0.95, 0.94, 0.93])
    assert not passes(scores, meta, True, [])
    assert not passes(scores, dict(meta, flights=9), True, [0.96] * 4)
    assert not passes(scores, dict(meta, intervals=dict(ci, fixed=[0.899, 0.94])), True, [0.96] * 4)
    assert not passes(scores, dict(meta, support=[0] * 7), True, [0.96] * 4)
    scores["motion"]["adaptive"]["correct"] = 1121
    assert not passes(scores, meta, True, [0.96] * 4)
