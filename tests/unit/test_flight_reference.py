import numpy as np
import pytest

from scripts.flight_reference import clock_shift, slope, corroboration


def test_clock_shift_uses_positions_and_resists_outliers():
    t = np.arange(3001) * 0.005
    ref = np.stack([np.sin(t), np.cos(t), t], 1)
    s = t[100:-100:2]
    y = ref[100:-100:2].copy()
    y[::20] += 5
    assert clock_shift(t, ref, s - 0.165, y) == 165
    with pytest.raises(ValueError):
        clock_shift(t, ref, s[::-1], y)


def test_velocity_requires_coverage_and_correct_units():
    s = np.arange(21) * 0.01
    xyz = np.array([[2.0, -1.0, 3.0]]) * s[:, None] + 3
    assert np.allclose(slope(s, xyz, 0.1, False), [2, -1, 3])
    assert slope(s, xyz, 0, False) is None
    ok = np.abs(s - 0.1) > 0.03
    assert slope(s[ok], xyz[ok], 0.1, False) is None


def test_diagnostic_keeps_every_failure_even_with_gaps():
    evidence = [
        dict(actual=1, predicted=0, tracker=1, position=1, stable=True),
        dict(actual=2, predicted=3, tracker=None, position=2, stable=True),
        dict(actual=4, predicted=4, tracker=4, position=4, stable=False),
    ]
    r = corroboration(evidence)
    assert r["n"] == 3 and r["correct"] == 1 and r["missing"] == 1
    assert r["consistentErrors"] == 1 and r["hypotheticalCorrect"] == 2
