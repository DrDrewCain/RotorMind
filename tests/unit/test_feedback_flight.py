import pytest
import torch
from scripts.axis_flight import AxisForecast, windows
from scripts.feedback_flight import FeedbackReadout, build, completed, gather, merge
from scripts.train_flight import directions


def test_first_available_error_is_from_past_measurement_only():
    y = torch.arange(10) % 7
    z = torch.randn(10, 4, 7)
    err = completed(z, y)
    assert not err[:4].any()
    torch.testing.assert_close(
        err[4, :, 0], torch.nn.functional.one_hot(y[4], 7) - z[0, -1].softmax(0)
    )
    z[2:] += torch.randn_like(z[2:])
    y[6:] = 0
    assert torch.equal(completed(z, y)[:6], err[:6])


def test_clock_replay_and_no_future_or_cross_session_input():
    torch.manual_seed(6)
    v = torch.randn(210, 3)
    net = AxisForecast().eval()
    w = windows(torch.cat([v, v], dim=1), 1, 0)[::5]
    seq = build(w, net)
    assert torch.equal(seq.target, w[:, 1:, -1])
    assert torch.equal(seq.velocity, w[:, 0, -1])
    new = v.clone()
    new[61:] *= -1
    other = build(windows(torch.cat([new, new], dim=1), 1, 0)[::5], net)
    assert torch.equal(seq.features[:9], other.features[:9])
    assert not torch.equal(seq.target[8], other.target[8])
    model = FeedbackReadout(True).eval()
    a = model(seq.features[None], seq.prior[None], seq.velocity[None])[0]
    b = model(other.features[None], other.prior[None], other.velocity[None])[0]
    torch.testing.assert_close(a[:, :9], b[:, :9])
    packed = merge([seq, other])
    batch, mask = gather(packed, torch.tensor([0, len(seq.velocity) - 2, len(seq.velocity)]), 6)
    assert mask.sum(1).tolist() == [6, 2, 6]
    assert torch.equal(batch.features[2], other.features[:6])
    assert torch.equal(batch.features[1, 2:], seq.features[-1:].expand(4, -1, -1))


def test_control_is_blind_to_errors_and_swap_axes():
    v = torch.randn(143, 3)
    prior = AxisForecast().eval()

    def forecast(v):
        return build(windows(torch.cat([v, v], dim=1), 1, 0)[::5], prior)

    a = forecast(v)
    x = forecast(v[:, [2, 1, 0]])
    perm = [0, 5, 6, 3, 4, 1, 2]
    torch.testing.assert_close(x.features, a.features[:, perm], atol=2e-5, rtol=1e-5)
    net = FeedbackReadout(False).eval()

    def scores():
        return net(a.features[None], a.prior[None], a.velocity[None])[0]

    z = scores()
    a.features[:, :, -3:] += 100
    assert torch.equal(scores(), z)
    with pytest.raises(ValueError):
        completed(a.prior, directions(a.velocity)[:-1])


def test_paired_resampling_keeps_segments_and_aligned_decisions():
    from scripts.feedback_trial import paired

    events = [dict(file=f, t=0, now=2, actual=1, adaptive=0) for f in ["a/0", "a/1", "b"]]
    wins = [dict(e, adaptive=1) for e in events]
    assert paired(events, wins) == dict(delta=1.0, interval=[1.0, 1.0], sessions=2)
    assert paired(events[:1], wins[:1])["interval"] == []
    with pytest.raises(ValueError):
        paired(events, list(reversed(wins)))
