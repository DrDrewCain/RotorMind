"""Causal boundary checks for forecasts from measured accelerations and rates."""

import numpy as np
import pytest
import torch

from scripts.diagnose_recorded import Track
from scripts.flight_jepa import MotionJEPA
from scripts.inertial_replay import align, correction, observe, representation, samples, stream


def test_strictly_causal_alignment_and_sample_gap():
    periods = np.arange(200, dtype=np.int64) * 5_000_000
    # A future measurement is closer but must not be selected.
    assert align(periods[:-1] + 4_999_999, periods).tolist() == list(range(199))
    assert align(periods, periods).tolist() == list(range(200))
    with pytest.raises(ValueError):
        align(periods[1:], np.delete(periods, 17))
    with pytest.raises(ValueError):
        align(periods, periods[1:])


def test_overlapping_evaluation_is_disallowed(tmp_path):
    with pytest.raises(ValueError, match="training flights"):
        samples(tmp_path, tmp_path, "V2_02_medium", 10)


def test_future_inertial_and_reference_samples_cannot_change_observation():
    track = Track(
        torch.randn(600, 3), torch.randn(600, 3), torch.eye(3).repeat(600, 1, 1), "", 0.0, 0.0
    )
    signals = torch.randn(600, 6)
    now = torch.tensor([200])
    x, measured = observe(track, signals, now)
    for tensor in (track.velocity, track.position, track.attitude, signals):
        tensor[201:] += 500
    after, after_measured = observe(track, signals, now)
    assert torch.equal(x, after) and torch.equal(measured, after_measured)
    signals[200] += 4
    assert not torch.equal(measured, observe(track, signals, now)[1])


def test_current_target_not_used_for_decision_or_carried_to_new_flight():
    base = MotionJEPA().eval()
    x, measured = torch.randn(2, 5, 3), torch.randn(2, 16, 3)
    v, _ = representation(base, x, measured)
    model = correction(v.size(1)).eval()
    before = [p.detach().clone() for p in model.parameters()]
    target = torch.zeros(2, 3, 3)
    first = stream(base, model, (x, measured, target), "a")
    target[0, -1, 0] = 1
    second = stream(base, model, (x, measured, target), "b")
    assert first[0]["actual"] != second[0]["actual"]
    assert first[0]["guess"] == second[0]["guess"]
    assert first[0]["feedback"] == first[1]["issued"] == 400
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
