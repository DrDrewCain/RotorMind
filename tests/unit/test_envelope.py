"""Causal motion integration and matched control."""

from pathlib import Path
import json

import pytest
import torch
from scripts.flight_envelope import Envelope, visited
from scripts.flight_impulse import WIDTH
from scripts.envelope_trial import aligned, retained
from scripts.recorded_words import digest


def test_displacement_axes_and_resets() -> None:
    h = torch.zeros(40, 21, 6)
    h[:, :, 1] = 2
    y = visited(h, ["a"] * 37 + ["b"] * 3, 1)
    assert y.shape == (40, 7, 18)
    assert (y[:, 0, :5] == 0).all()
    assert y[36, 3, :6].sinh().tolist() == pytest.approx([-8, 0, -8, -5, 2, 5], abs=1e-5)
    assert y[36, 4, 12:15].sinh().tolist() == pytest.approx([64, 64, 0], abs=1e-4)
    assert torch.equal(y[0], y[37])
    with pytest.raises(ValueError):
        visited(h, ["a"] * 40, 2)
    with pytest.raises(ValueError):
        visited(torch.zeros(40, 41, 6), ["a"] * 40, 1)


def test_no_future_or_phase_mix() -> None:
    ticks = torch.randn(240, 6)
    dense = ticks[torch.arange(200)[:, None] + torch.arange(21)]
    y = visited(dense, ["a"] * 200, 20)
    assert torch.allclose(y[::20], visited(dense[::20], ["a"] * 10, 1))
    assert torch.equal(y[:84], visited(dense[:84], ["a"] * 84, 20))
    dense[100, 0, 0] += 1
    with pytest.raises(ValueError):
        visited(dense, ["a"] * 200, 20)


def test_matched_control_blind_to_map() -> None:
    x = torch.randn(3, 174 + 7 * WIDTH)
    h = torch.randn(3, 7 * 18)
    i = torch.tensor([0, 0, 1])
    for mode in ["blind", "history"]:
        net = Envelope(mode).eval()
        a = net(torch.cat([x, h], 1), i)[0]
        b = net(torch.cat([x, -h], 1), i)[0]
        assert torch.equal(a, b) == (mode == "blind")


def test_bounded_context_discards_old_motion() -> None:
    h = torch.zeros(34, 21, 6)
    h[0, 1:19, 0] = 1
    result = visited(h, ["a"] * 34, 1)
    assert result[31, 1, 12] != 0
    assert not result[32:].any()


def test_trial_rejects_retiming_and_climb_regression(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    row = dict(file="x", t=0, now=1, actual=3, feedback=None)
    path.write_text(json.dumps(row) + "\n")
    assert aligned(path, digest(path), [row]) == [row]
    with pytest.raises(ValueError):
        aligned(path, digest(path), [dict(row, t=1)])
    with pytest.raises(ValueError):
        aligned(path, "unknown")
    score = {
        m: dict(correct=100, changed=dict(correct=20), climbsCorrect=10)
        for m in ("fixed", "adaptive")
    }
    events = {m: dict(start=dict(correct=8)) for m in score}
    assert retained(score, events, score, events)
    assert not retained(score, events, score, dict(events, adaptive=dict(start=dict(correct=9))))
