import pytest
import torch
from src.world.jepa import frozen_copy

from scripts import axis_flight as af


def test_future_changes_targets_without_changing_current_input():
    # 1 s after issue, which is 50 ms after the latest measurement.
    track = torch.zeros(100, 6)
    a = af.windows(track, 20, 1)
    track[21:, 4] = 0.4
    track[40, 3] = 0.7
    b = af.windows(track, 20, 1)
    torch.testing.assert_close(a[0, 0], b[0, 0])
    assert b[0, -1, -1].tolist() == pytest.approx([0, 0.4, 0])
    assert af.windows(track, 20, 0)[0, -1, -1].tolist() == pytest.approx([0.7, 0.4, 0])
    assert b[0, 1:, -1, 1].tolist() == pytest.approx([0.4] * 4)
    assert torch.equal(b, af.windows(track, 1, 1)[::20])


def test_right_angle_permutation_changes_only_horizontal_class_order():
    torch.manual_seed(11)
    batch = torch.randn(8, 9, 3)
    batch[0] *= 0.01
    net = af.AxisForecast().eval()
    for steps in (1, 4):
        logits = net(batch, steps)
        assert logits.shape == (8, steps, 7)
        turned = batch[..., [2, 1, 0]].clone()
        turned[..., 2] *= -1
        torch.testing.assert_close(net(turned, steps), logits[..., [0, 5, 6, 3, 4, 2, 1]])


def test_inactive_expert_and_target_encoder_do_not_train():
    net = af.AxisForecast().train()
    teacher = frozen_copy(net.encoder)
    examples = torch.randn(12, 5, 9, 3)
    examples[:, 0] = 0
    loss = af.loss(net, teacher, examples, 4)
    assert loss.isfinite()
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in net.experts[1].parameters())
    for part in (net.encoder, net.predictor, net.experts[0]):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in part.parameters())


def test_bad_clock_and_invalid_reading_fail_closed():
    track = torch.zeros(100, 6)
    for args in [(0, 0), (1, -1), (20, 2)]:
        with pytest.raises(ValueError):
            af.windows(track, *args)
    track[0, 4] = torch.nan
    with pytest.raises(ValueError):
        af.windows(track, 20, 0)


def test_updates_change_learned_weights_with_fixed_data():
    # Only exercise optimization on a small fixture. Benchmark scores use real logs.
    torch.manual_seed(af.SEED)
    untrained = af.AxisForecast()
    x = torch.randn(15, 5, 9, 3)
    x[:5, 0, -1] = 0.0
    x[:5, -1, -1] = 0.0
    x[5:10, -1, -1] = -x[5:10, 0, -1]
    net, selected = af.fit([x] * 5, x, 4, epochs=1, batches=2)
    assert selected == 1
    assert not net.training and all(not p.requires_grad for p in net.parameters())
    for old, new in zip(untrained.parameters(), net.parameters(), strict=True):
        assert not torch.equal(old, new)


def test_replay_rejects_target_or_time_drift():
    m = af.AxisForecast().eval()
    track = torch.zeros(95, 6)
    track[40, 4] = 0.8
    refs = [dict(t=i, now=n, actual=a, file="A", jepa=0) for i, (n, a) in
            enumerate([(0, 3), (3, 0), (0, 0)])]
    rows = af.replay("A", track, 0, [m, m], refs)
    assert [v["actual"] for v in rows] == [3, 0, 0]
    refs[0]["actual"] = 1
    with pytest.raises(ValueError):
        af.replay("A", track, 0, [m, m], refs)


def test_balancing_resamples_within_each_source_only():
    stable = torch.zeros(12, 5, 9, 3)
    turns = stable.clone()
    turns[-1, -1, -1, 2] = 1
    with pytest.raises(ValueError, match="No changes"):
        af.transitions(stable)
    idx = af.transitions(turns)
    assert idx.tolist() == [11]
    g = torch.Generator().manual_seed(21)
    sample = af.draw(turns, g, idx)
    assert sample.size(0) == 32 and sample[16:, -1, -1, 2].sum() == 16
    assert sample[:16, -1, -1, 2].sum() < 16


def test_second_development_set_does_not_enter_gradients():
    torch.manual_seed(433)
    x = torch.randn(21, 5, 9, 3)
    a, _ = af.fit([x], x, 4, epochs=1, batches=2, additional=x[:7], emphasize=True)
    b, _ = af.fit([x], x, 4, epochs=1, batches=2, additional=x[7:], emphasize=True)
    assert af.fingerprint(a) == af.fingerprint(b)
