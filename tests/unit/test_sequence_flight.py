import numpy as np
import pytest
import torch

from scripts import sequence_flight as sf
from scripts.axis_flight import windows
from scripts.px4_trial import clock
from scripts.axis_extension import anchored
from scripts.swarm_field import samples


def test_input_stops_at_issue_time_in_both_clocks():
    track = torch.randn(300, 6)
    for delay in (0, 1):
        past, valid, target = sf.regular(track[:, 3:], 20, delay)
        reference = windows(track, 20, delay)
        assert torch.equal(past[:, sf.PRIOR], reference[:, 0])
        assert torch.equal(target, reference[:, 1:, -1])
        assert valid[0].sum() == 21 and valid[-1].all()
        changed = track.clone()
        changed[21:] *= -1
        a, _, b = sf.regular(changed[:, 3:], 20, delay)
        assert torch.equal(past[0], a[0])
        assert not torch.equal(b[0], target[0])


def test_px4_most_recent_measurement_alignment():
    t = np.arange(0, 25_000_000, 94000)
    v = np.random.default_rng(77).normal(size=(len(t), 3))
    stream, issue, _ = clock(t, v, np.arange(12_000_000, 23_000_000, 1_000_000))
    past, valid, target = sf.sample(stream, issue, step=10)
    before = anchored(stream, issue)
    assert torch.equal(past[:, sf.PRIOR], before[:, 0])
    assert torch.equal(target, before[:, 1:, -1]) and valid.all()


def test_irregular_field_stream_uses_original_time_and_observations():
    t = np.arange(400, dtype=np.int64) * 100_000_000
    t[4::3] += 11_000_000
    xyz = np.random.default_rng(42).normal(size=(len(t), 3))
    history, valid, y = sf.irregular(t, xyz)
    ref, _ = samples(t, xyz)
    assert torch.equal(history[:, sf.PRIOR], ref[:, 0])
    assert torch.equal(y, ref[:, 1:, -1])
    assert valid[0].sum() == 21
    with pytest.raises(ValueError):
        sf.irregular(t[::-1], xyz)


def test_masked_order_and_short_history_control():
    v = torch.randn(3, len(sf.OFFSETS), 3)
    valid = torch.ones_like(v[:, :, 0], dtype=torch.bool)
    valid[0, :10] = False
    copy = v.clone()
    copy[:, :10] *= -1
    assert torch.equal(sf.features(v, valid, False), sf.features(copy, valid, False))
    original, changed = sf.features(v, valid, True), sf.features(copy, valid, True)
    assert torch.equal(original[0], changed[0])
    assert not torch.equal(original[1], changed[1])


def test_original_flight_labels_cannot_enter_online_predictions_early():
    g = torch.Generator().manual_seed(8)
    logits = torch.randn(6, 7, generator=g)
    context = torch.randn(6, 7, 32, generator=g)
    y = torch.arange(6)
    for lag in (1, 2):
        a, updates = sf.adapt(logits, context, y, lag)
        later = y.clone()
        later[2:] += 1
        b, _ = sf.adapt(logits, context, later, lag)
        assert torch.equal(a[: 2 + lag], b[: 2 + lag])
        assert not torch.equal(a[2 + lag], b[2 + lag])
        assert torch.equal(a, sf.adapt(logits, context, y, lag)[0])
        assert updates == len(y) - lag
    with pytest.raises(ValueError):
        sf.adapt(logits, context, y, 0)


def test_equal_capacity_and_training_only_on_active_expert():
    torch.manual_seed(2)
    prior = sf.AxisForecast().eval().requires_grad_(False)
    b = sf.prepare([sf.regular(torch.zeros(100, 3), 1, 0)], prior)
    models = [sf.SequenceReadout(long) for long in (False, True)]
    assert len({sum(t.numel() for t in model.parameters()) for model in models}) == 1
    sf.objective(models[0], b).backward()
    assert all(t.grad is None for t in models[0].experts[1].parameters())
    assert all(t.grad is None for t in prior.parameters())
    assert any(t.grad.norm() > 0 for t in models[0].experts[0].parameters())


def test_fitting_does_not_update_prior_or_use_development_for_gradients():
    torch.manual_seed(4)
    prior = sf.AxisForecast().eval().requires_grad_(False)
    a = sf.prepare([sf.regular(torch.randn(112, 3), 1, 0)], prior)
    b = sf.prepare([sf.regular(torch.randn(109, 3), 1, 0)], prior)
    x, _ = sf.fit([a], [a], "long", epochs=1, batches=2)
    y, _ = sf.fit([a], [b], "long", epochs=1, batches=2)
    for old, new in zip(x.parameters(), y.parameters(), strict=True):
        assert torch.equal(old, new)


def test_ordered_replay_checks_reference_and_delays_feedback():
    from scripts.sequence_trial import replay
    from scripts.temporal_flight import decisions
    from scripts.train_flight import directions

    torch.manual_seed(34)
    prior = sf.AxisForecast().eval()
    b = sf.prepare([sf.regular(torch.randn(190, 3), 20, 0)], prior)
    h, _, target, logits = b
    model = sf.SequenceReadout(True).eval()
    start = [p.detach().clone() for p in model.parameters()]
    original = logits[:, -1]
    labels = (h, h, directions(h[:, -1]), directions(target[:, -1]), original.argmax(1))
    reference = decisions("flight", [original, original], labels, lag=2)
    rows = replay("flight", b, model, 2, reference)
    assert [r["feedback"] for r in rows] == [None, None, *range(len(rows) - 2)]
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), start, strict=True))
    reference[-1]["t"] += 1
    with pytest.raises(ValueError, match="clock"):
        replay("flight", b, model, 2, reference)
