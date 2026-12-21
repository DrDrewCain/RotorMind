import numpy as np
import pytest
import torch
from scripts.sequence_flight import sweep_indices
from scripts.turn_flight import TurnReadout, expanded_window, conditional


def test_sweeps_cover_each_row_before_repeating():
    a = sweep_indices(7, 4, 5, torch.Generator().manual_seed(5))
    assert torch.equal(a, sweep_indices(7, 4, 5, torch.Generator().manual_seed(5)))
    assert a.shape == (4, 5)
    for i in (0, 7):
        assert a.flatten()[i : i + 7].sort().values.tolist() == list(range(7))
    with pytest.raises(ValueError):
        sweep_indices(0, 2, 2, torch.Generator())


def test_expansion_causal_and_preserves_original_clocks():
    t = np.arange(0, 92_000_001, 50_000, dtype=np.int64)
    v = np.stack([t, t * 2, t * 3], 1) / 1e6
    q = np.tile([1.0, 0, 0, 0], (len(t), 1))
    issue = np.array([60_000_000, 61_000_000], np.int64)
    (h, mask, y), idx, dropped = expanded_window(t, v, t, q, issue)
    assert not dropped and len(h) == 891 and mask.all()
    assert idx.tolist() == [590, 600]
    assert h[590, -1].tolist() == [120, -180, -60]
    assert y[590, -1].tolist() == [122, -183, -61]
    v[t > issue[0]] *= -1
    q[t > issue[0]] = [0, 1, 0, 0]
    (h2, _, y2), _, _ = expanded_window(t, v, t, q, issue)
    assert torch.equal(h[:591], h2[:591]) and not torch.equal(y[590], y2[590])
    keep = (t < 50_000_000) | (t > 51_000_000)
    _, idx2, dropped = expanded_window(t[keep], v[keep], t, q, issue)
    assert dropped > 0 and idx2.tolist() == [590 - dropped, 600 - dropped]
    with pytest.raises(ValueError):
        expanded_window(t[::-1], v, t, q, issue)


def test_conditional_preserves_prior_and_isolates_stay_probability():
    prior = torch.randn(5, 4, 7)
    now = torch.arange(5)
    logp = conditional(prior, prior, now)
    torch.testing.assert_close(logp.exp(), prior.softmax(2))
    proposed = prior.clone()
    proposed[:, :, 6] += 2
    p = conditional(proposed, prior, now).exp()
    torch.testing.assert_close(p.sum(2), torch.ones(5, 4))
    torch.testing.assert_close(p[torch.arange(5), :, now], logp.exp()[torch.arange(5), :, now])


def test_turn_gradients_and_reflection():
    net = TurnReadout().eval()
    h = torch.randn(7, 42, 3)
    h[0] = 0
    valid = torch.ones(7, 42, dtype=torch.bool)
    logits = torch.randn(7, 4, 7)
    scores, v, _ = net(h, valid, logits)
    (scores.square().mean() + v.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    permutation = [0, 2, 1, 3, 4, 5, 6]
    mirror = net(h * h.new_tensor([-1, 1, 1]), valid, logits[:, :, permutation])[0]
    torch.testing.assert_close(mirror, scores[:, :, permutation])


def test_blackbird_only_uses_past_ned_pose_and_resets_clock():
    from scripts.turn_field import measure

    t = np.arange(0, 5_000_000, 2500)
    a = np.column_stack((t, t / 1e6, t / 2e6, -t / 4e6, np.ones(len(t)), np.zeros((len(t), 3))))
    xyz, (h, valid, y) = measure(a)
    assert xyz.shape == (100, 3) and h.shape == (3, 42, 3)
    assert valid.all() and torch.equal(y[:-1, -1], h[1:, -1])
    assert h[0, -1].tolist() == [0.5, 0.25, -1.0]
    assert h[0, 0].tolist() == [0.0, 1.0, 0.0]
    a[t > 1_100_000, 1:4] *= -1
    _, (after, _, y2) = measure(a)
    assert torch.equal(h[0], after[0]) and not torch.equal(y[0], y2[0])
    with pytest.raises(ValueError):
        measure(a[::7])
    with pytest.raises(ValueError):
        measure(a[:800])


def test_gate_cannot_ignore_control_or_climb_coverage():
    from scripts.turn_trial import passed

    high = dict(adaptive=dict(correct=91, climbs=35), control=dict(correct=86), metrics_passed=True)
    low = dict(adaptive=dict(correct=82))
    scores = dict(sparse=low, expanded=low, turn=high)
    assert passed(scores) and not passed(scores, 92)
    assert not passed(dict(scores, expanded=dict(adaptive=dict(correct=93))))
    high["adaptive"]["climbs"] = 0
    assert not passed(scores)


def test_terminal_checkpoints_score_the_full_pass(monkeypatch):
    import scripts.sequence_flight as sf
    from scripts.tilt_flight import TiltReadout

    h = torch.randn(10, 42, 3)
    b = sf.Batch(
        h, torch.ones(10, 42, dtype=torch.bool), torch.randn(10, 4, 3), torch.zeros(10, 4, 7)
    )
    monkeypatch.setattr(
        sf, "validate", lambda *_: dict(accuracy=0.5, macroRecall=0.5, changed=dict(n=2, correct=1))
    )

    def fit(terminal: bool):
        return sf.fit_readout(
            [b],
            [b],
            "test",
            lambda: TiltReadout(True),
            epochs=2,
            batches=2,
            per_group=3,
            sweep=True,
            terminal=terminal,
        )

    earlier, i = fit(False)
    final, j = fit(True)
    assert (i, j) == (1, 2)
    assert not torch.equal(next(earlier.parameters()), next(final.parameters()))


def test_policy_rejects_mutated_trials(tmp_path):
    from scripts.turn_trial import POLICY, checked_policy, digest

    assert checked_policy(tmp_path, dict(policy=digest(POLICY))) == POLICY
    (tmp_path / "original-policy.json").write_text("{}")
    with pytest.raises(ValueError, match="Policy changed"):
        checked_policy(tmp_path, dict(policy="unregistered"))
