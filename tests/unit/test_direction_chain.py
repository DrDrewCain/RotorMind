from pathlib import Path
import numpy as np
import pytest
import torch
from scripts.chain_data import phantom, nano
from scripts.direction_chain import propagate, Chain, chain_loss


def test_phantom_previous_only_velocity_and_axis_convention() -> None:
    a = np.zeros((45, 10))
    a[:, 0] = np.arange(len(a)) * 0.1
    a[:, 7:] = a[:, :1] * [1, 2, -3]
    a[:, 6] = 3 * a[:, 0]
    s = phantom(a)
    assert torch.allclose(s[:, :3], torch.tensor([[2.0, 3.0, -1.0]]))
    assert torch.allclose(s[:, 3:], torch.tensor([[0.0, 1.0, 0.0]]))
    a[13:, 7:9] += 10
    assert torch.equal(s[:22], phantom(a)[:22])
    a[12, 0] += 0.001
    with pytest.raises(ValueError):
        phantom(a)


def test_nano_axis_convention_and_no_motor_features() -> None:
    a = np.zeros((250, 21))
    a[:, 0] = np.arange(len(a)) * 0.01
    a[:, 7] = 1
    a[:, 8:11] = [1, 2, 3]
    s = nano(a)
    assert torch.allclose(s, torch.tensor([[1.0, 3.0, -2.0, 0.0, 1.0, 0.0]]))
    a[:, 11:] = 99
    assert torch.equal(s, nano(a))


def test_chain_sums_intermediate_branches_without_teacher_inputs() -> None:
    p = torch.zeros(1, 4, 7, 7)
    p[:] = torch.eye(7)
    p[0, 0, 0] = torch.tensor([0.0, 0.2, 0.0, 0.8, 0.0, 0.0, 0.0])
    p[0, 1, 3] = torch.eye(7)[2]
    y = propagate(p, torch.tensor([0]), True)
    torch.testing.assert_close(y[0, -1], torch.tensor([0.0, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(propagate(p, torch.tensor([0]), False)[0, -1], torch.eye(7)[0])


def test_gradients_reach_both_speed_experts_and_all_horizons() -> None:
    model = Chain(True)
    v = torch.randn(8, 5, 3)
    z = model(torch.randn(8, 174), torch.arange(8) % 2, v[:, 0])
    torch.testing.assert_close(z.prob.sum(-1), torch.ones(8, 4))
    chain_loss(z, v).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_future_samples_cannot_affect_transition_probabilities() -> None:
    from scripts.direction_chain import observe
    from scripts.dynamics_trial import Bank, Dynamics
    from scripts.train_flight import directions

    h = torch.randn(4, 41, 6)
    b = Bank(h, torch.zeros(4, 4, 25), ["a"] * 4)
    enc = Dynamics().eval()
    m = Chain(True).eval()
    p = m(*observe(b, enc), h[:, 20, :3])
    h[:, 21:] = torch.nan
    b.command[:] = torch.nan
    q = m(*observe(b, enc), h[:, 20, :3])
    assert torch.equal(p.prob, q.prob)
    assert torch.equal(p.prob, propagate(p.transition.softmax(3), directions(h[:, 20, :3]), True))


def test_phantom_gate_requires_both_modes_intervals_support_and_control() -> None:
    from scripts.chain_trial import passes

    m = dict(
        n=1000,
        correct=940,
        accuracy=0.94,
        macroRecall=0.91,
        climbs=10,
        climbsCorrect=9,
        changed=dict(correct=90, n=100),
    )
    scores = {
        arm: {mode: m.copy() for mode in ("fixed", "adaptive")}
        for arm in ("direct", "chain", "expanded")
    }
    intervals = dict(fixed=[0.9, 0.99], adaptive=[0.91, 0.99])
    counts = [100, 200, 300, 10, 90, 100, 200]
    assert passes(scores, "phantom", counts, intervals, 30)
    assert not passes(scores, "phantom", counts, intervals, 29)
    assert not passes(scores, "phantom", [0, 300, *counts[2:]], intervals, 30)
    assert not passes(scores, "phantom", counts, dict(intervals, adaptive=[0.899, 0.99]), 30)
    scores["chain"]["fixed"]["correct"] = 941
    assert not passes(scores, "phantom", counts, intervals, 30)
    scores["chain"]["fixed"]["correct"] = 940
    scores["expanded"]["adaptive"]["climbsCorrect"] = 8
    assert not passes(scores, "phantom", counts, intervals, 30)


def test_cache_rejects_changed_measurements_before_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from scripts.chain_data import NANO, RELEASES, fetch
    from scripts.recorded_words import digest

    folder = tmp_path / NANO
    folder.mkdir()
    raw = folder / "run.csv"
    raw.write_bytes(b"recorded")
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"records": {"run": {"sha256": digest(raw)}}}))
    monkeypatch.setitem(RELEASES, NANO, ("", "", digest(manifest)))
    fetch(tmp_path, NANO)
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="CSV"):
        fetch(tmp_path, NANO)
