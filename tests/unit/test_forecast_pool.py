import numpy as np
import pytest

from scripts.forecast_pool import Pool, PRIOR, replay


def samples(n=12):
    observed = np.zeros((n, 21, 3))
    observed[:, :, 0] = 1
    fixed = np.full((n, 7), 0.04)
    fixed[:, 2] = 0.76
    return observed, fixed, fixed[:, [0, 2, 1, 3, 4, 5, 6]]


def test_previous_only_and_transition_counts():
    h, p, q = samples()
    a = replay(h, p, q, ["a"] * len(h))
    np.testing.assert_allclose(a.weights[0], PRIOR)
    assert a.weights[1, 1] > PRIOR[1]
    np.testing.assert_allclose(a.static[0], 0.85 * p[0] + 0.15 * q[0])
    np.testing.assert_allclose(
        a.static[1], 0.70 * p[1] + 0.15 * q[1] + 0.15 * (4 * p[1] + np.eye(7)[1]) / 5
    )
    np.testing.assert_allclose(a.dynamic.sum(1), 1)
    assert a.dynamic[-1, 1] > a.static[-1, 1]
    h[6:, 1:, 0] = -1
    h[7:, 0, 0] = -1
    b = replay(h, p, q, ["a"] * len(h))
    np.testing.assert_array_equal(a.dynamic[:6], b.dynamic[:6])
    assert b.weights[6, 1] < a.weights[6, 1]


def test_flight_reset_clears_all_evidence():
    h, p, q = samples()
    a = replay(h, p, q, ["a"] * 6 + ["b"] * 6)
    for array in a:
        np.testing.assert_array_equal(array[:6], array[6:])
    with pytest.raises(ValueError):
        replay(h, p, q, ["a", "b"] + ["a"] * 10)
    h[2, 0, 0] = 0
    with pytest.raises(ValueError):
        replay(h, p, q, ["a"] * len(h))


def test_bad_input_does_not_consume_feedback():
    h, p, q = samples()
    state = Pool()
    state.issue(h[0], p[0], q[0])
    for bad in (np.full(7, np.nan), -p[0], np.zeros(7), np.ones(7), p[0, :6]):
        with pytest.raises(ValueError):
            state.issue(h[1], p[1], bad)
    expected = replay(h[:2], p[:2], q[:2], ["a"] * 2)
    for v, array in zip(state.issue(h[1], p[1], q[1]), expected, strict=True):
        np.testing.assert_array_equal(v, array[1])
