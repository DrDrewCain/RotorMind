import numpy as np
from scripts import speaker_memory as sm


def test_online_matches_only_previous_examples():
    rng = np.random.default_rng(1831)
    x = rng.normal(size=(21, 11))
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    y = rng.integers(0, 3, len(x))
    pred = sm.learn(x, y)
    for i in range(len(y)):
        kernel = np.exp(3 * (x[:i] @ x[:i].T - 1)) + 0.1 * np.eye(i)
        query = np.exp(3 * (x[:i] @ x[i] - 1))
        np.testing.assert_allclose(
            pred[i], query @ np.linalg.solve(kernel, np.eye(11)[y[:i]]), atol=1e-8
        )
    y[9:] = (y[9:] + 1) % 3
    again = sm.learn(x, y)
    np.testing.assert_array_equal(again[:10], pred[:10])
    assert not np.allclose(again[10:], pred[10:])
    x[13:] *= -1
    np.testing.assert_array_equal(sm.learn(x, y)[:13], again[:13])
