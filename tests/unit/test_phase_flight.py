import numpy as np
from scripts.phase_flight import PhaseMemory


def test_rotated_horizontal_maneuvers_and_outcome_align():
    t = np.arange(21) * 0.05
    initial = np.column_stack([np.cos(t), np.sin(t), np.sin(t * 3)])
    turn = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    m = PhaseMemory()
    prior = np.ones(7) / 7
    np.testing.assert_array_equal(m.predict(initial, prior), prior)
    arc = np.linspace(initial[-1], [1.5, 0.1, 0], 21)
    m.predict(arc, prior)
    query = initial @ turn
    m.predict(np.linspace(arc[-1], query[0], 21), prior)
    p = m.predict(query, prior)
    assert p.argmax() == 6 and m.trust > 0.8 and m.age >= 1
    assert m.available == 41


def test_uniform_motion_offers_no_phase_and_cache_stays_bounded():
    m = PhaseMemory()
    prior = np.ones(7) / 7
    for _ in range(80):
        np.testing.assert_array_equal(m.predict(np.ones((21, 3)), prior), prior)
    assert m.available <= 1200
