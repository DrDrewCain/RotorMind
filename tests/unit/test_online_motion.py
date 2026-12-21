import numpy as np
import pytest
from scripts.online_motion import Stream, block


def history():
    g = np.random.default_rng(95)
    v = g.normal(size=(161, 3))
    u = g.normal(size=(161, 3))
    return [np.vstack([u[i : i + 21], v[i : i + 21]]) for i in range(0, 141, 20)]


def run(h, rate):
    model = Stream(rate)
    p = [model.predict(block(x), np.ones(7) / 7) for x in h]
    return np.array(p), model


def test_feedback_once_only_and_reset():
    h = history()
    for rate in (1, 20):
        p, m = run(h, rate)
        assert m.updates == 1 + (len(h) - 2) * rate
        np.testing.assert_array_equal(p, run(h, rate)[0])
        np.testing.assert_allclose(p.sum(1), 1.0)
        np.testing.assert_allclose(p[0], np.ones(7) / 7)
        assert not np.allclose(p[-1], p[0])


def test_changing_future_cannot_affect_earlier_decisions():
    h = history()
    p = run(h, 20)[0]
    h[-1][1:21] *= -1
    h[-1][22:] *= -1
    a = run(h, 20)[0]
    np.testing.assert_array_equal(p[:-1], a[:-1])
    assert not np.allclose(p[-1], a[-1])


def test_reject_missing_or_repeated_measurements():
    h = history()
    with pytest.raises(ValueError):
        run([h[0], h[2]], 20)
    with pytest.raises(ValueError):
        run([h[0], h[0]], 1)
    with pytest.raises(ValueError):
        Stream(30)


def test_only_completed_outcomes_enter_online_experts():
    h = history()
    _, m = run(h[:3], 20)
    expected = np.vstack((h[1][-1], h[2][-20:]))
    np.testing.assert_array_equal(m.values[:21], expected)
    _, once = run(h[:3], 1)
    np.testing.assert_array_equal(once.values[:2], expected[::20])


def test_direction_respects_original_threshold_and_ties():
    from scripts.online_motion import direction

    v = np.array([[0.2499, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, -0.25, 0.25], [0.0, 0.0, -0.26]])
    np.testing.assert_array_equal(direction(v), [0, 1, 4, 6])


def test_state_memory_is_bounded_after_a_minute():
    h = history()
    m = Stream(20)
    for _ in range(12):
        for row in h:
            b = block(row)
            if m.previous is not None:
                b[0] = m.previous[-1]
            m.predict(b, np.ones(7) / 7)
    assert m.updates > 1200 and len(m.values) == len(m.keys) == 1200
