import pytest
import torch

from scripts.flight_dynamics import Dynamics
from scripts.flight_innovation import Filter, corrected, dense, features, replay, training_rows
from scripts.flight_update import FEATURES
from scripts.inertial_stream import Stream, Windows


def stream() -> Stream:
    series = torch.arange(61 * 6).float().view(61, 6) * 0.005
    records = torch.stack([series[0:21], series[20:41], series[40:61], series[:21]])
    sensor = torch.randn(4, 20, 12)
    return Stream(Windows(records, sensor, torch.empty(0)), ["a", "a", "a", "b"])


def test_dense_ticks_retain_every_anchor_and_reset_on_gaps() -> None:
    g = stream()
    w, anchors, ranges = dense(g)
    assert anchors.tolist() == [0, 4, 8, 9] and ranges == [(0, 9), (9, 10)]
    assert torch.equal(w.series[anchors], g.data.series)
    assert torch.equal(w.sensor[anchors], g.data.sensor)
    assert torch.equal(w.series[1, :16], g.data.series[0, 5:])
    assert torch.equal(w.sensor[1, :15], g.data.sensor[0, 5:])
    g.data.series[1, 6:] = 999
    g.data.sensor[1, 5:] = 888
    g.data.series[2, 0] = 999
    updated, _, _ = dense(g)
    assert torch.equal(w.series[1], updated.series[1])
    assert torch.equal(w.sensor[1], updated.sensor[1])
    g.data.series[1, 0] = 77
    with pytest.raises(ValueError):
        dense(g)


def test_clips_only_use_uninterrupted_quarter_second_training_pairs() -> None:
    idx = training_rows(["a"] * 31 + ["b"] * 40, 6)
    assert len(idx) == 21 and torch.equal(idx.diff(dim=1), torch.full_like(idx[:, 1:], 5))
    assert ((idx[:, 0] >= 31) | (idx[:, -1] < 31)).all()
    with pytest.raises(ValueError):
        training_rows(["a"] * 20, 6)


def test_delay_and_weight_decay_follow_exactly_one_completed_forecast_per_tick() -> None:
    torch.manual_seed(7)
    logits = torch.randn(2, 11, 7)
    keys = torch.randn(2, 11, 7, FEATURES) * 0.1
    targets = torch.randint(7, (2, 11))
    prediction = corrected(logits, keys, targets)
    assert torch.equal(prediction[:, :4], logits[:, :4])
    w = torch.zeros(2, FEATURES)
    for i in range(4, 11):
        delta = torch.nn.functional.one_hot(targets[:, i], 7) - logits[:, i - 4].softmax(-1)
        w = 0.94**0.25 * w + 0.55 / 4 * (keys[:, i - 4] * delta[:, :, None]).sum(1)
        expect = logits[:, i] + (keys[:, i] * w[:, None]).sum(-1).clamp(-2, 2)
        torch.testing.assert_close(prediction[:, i], expect)
    targets[:, 7:] = (targets[:, 7:] + 1) % 7
    assert torch.equal(prediction[:, :7], corrected(logits, keys, targets)[:, :7])


def test_filter_responds_to_innovations_and_cannot_read_future_or_other_aircraft() -> None:
    torch.manual_seed(8)
    net = Dynamics().eval()
    g = stream()
    w, anchors, ranges = dense(g)
    x = features(w, net)
    learned = Filter(True).eval()
    control = Filter(False).eval()
    control.load_state_dict(learned.state_dict())
    a, b = replay(learned, x, ranges)
    assert not torch.allclose(a[1:9], replay(control, x, ranges)[0][1:9])
    assert torch.equal(a[:4, -1], b[:4])
    assert torch.equal(a[9, -1], b[9])
    for i in (4, 9):
        short, _, r = (
            dense(Stream(Windows(*(z[-1:] for z in g.data)), ["b"]))
            if i == 9
            else dense(Stream(Windows(*(z[:2] for z in g.data)), ["a", "a"]))
        )
        p, q = replay(learned, features(short, net), r)
        torch.testing.assert_close(a[i], p[-1], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(b[i], q[-1], atol=1e-6, rtol=1e-5)


def test_sequential_filter_matches_batch_and_rejects_out_of_order_without_mutation() -> None:
    from scripts.innovation_observer import Observer

    torch.manual_seed(25)
    net = Dynamics().eval()
    model = Filter(True).eval()
    w, _, ranges = dense(stream())
    fixed, online = replay(model, features(w, net), ranges)
    obs = Observer(net, model)
    for i in range(9):
        event = obs.issue(i, w.series[i], w.sensor[i])
        assert event["forecast"] == int(online[i].argmax())
        assert event["fixed"] == fixed[i].argmax(1).tolist()
        assert event["updates"] == max(0, i - 3)
        assert event["feedback"] == (i - 4 if i >= 4 else None)
        with pytest.raises(ValueError):
            obs.issue(i, w.series[i], w.sensor[i])
        with pytest.raises(ValueError):
            obs.issue(i + 1, w.series[i] + 1, w.sensor[i])
    after = obs.issue(11, w.series[9], w.sensor[9])
    first = Observer(net, model).issue(11, w.series[9], w.sensor[9])
    assert after == first and after["updates"] == 0


def test_long_replay_keeps_delayed_corrections_across_kernel_blocks() -> None:
    torch.manual_seed(33)
    n = 275
    keys = torch.randn(1, n, 7, FEATURES) * 0.13
    logits = torch.randn(1, n, 7)
    labels = torch.randint(7, (1, n))
    scores = corrected(logits, keys, labels)
    w = torch.zeros(FEATURES)
    for i in range(4, n):
        delta = torch.nn.functional.one_hot(labels[0, i], 7) - logits[0, i - 4].softmax(-1)
        w = 0.94**0.25 * w + 0.55 / 4 * (delta @ keys[0, i - 4])
        expected = logits[0, i] + (keys[0, i] @ w).clamp(-2, 2)
        torch.testing.assert_close(expected, scores[0, i])
