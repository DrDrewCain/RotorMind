import numpy as np
import pytest
from scripts.flight_tempo import align, Tempo


def test_speed_and_yaw_alignment_preserves_vertical_motion():
    rng = np.random.default_rng(467)
    path = rng.normal(size=(90, 3))
    path[42] = [0, 1, 0]
    # 30 + 1.2 * [-20,10] = [6,42]. Earlier path ran more slowly.
    query = np.column_stack(
        [np.interp(30 + 1.2 * np.arange(-20, 1), np.arange(len(path)), v) for v in path.T]
    )
    path[-21:] = query[:, [2, 1, 0]] * [-1.2, 1.2, 1.2]
    assert align(path, False) is None
    guess = align(path, True)
    assert guess is not None
    assert guess.speed == 12 and guess.direction == 3 and guess.delay == 59


def test_no_query_outcomes_or_ambiguous_motion():
    rng = np.random.default_rng(52)
    path = rng.normal(size=(90, 3))
    path[-21:] = path[40:61]
    assert align(path, False) is None
    assert align(np.ones((60, 3)), True) is None
    with pytest.raises(ValueError):
        align(np.full((90, 3), np.nan), True)


def test_time_gap_abandons_pending_updates_and_prior_history():
    t = Tempo(True)
    h = np.zeros((21, 3))
    for i in range(145):
        assert t.issue(i, h, 2, 4, False)[:2] == (2, 4)
    assert len(t.track) <= 1201
    with pytest.raises(ValueError):
        t.issue(144, h, 2, 4, False)
    t.issue(146, h, 2, 4, False)
    assert len(t.track) == 11


def test_skip_occupied_ticks_and_forbid_cross_flight_carry():
    import torch
    from scripts.tempo_trial import replay

    rng = np.random.default_rng(91)
    data = np.tile(rng.normal(size=(120, 3)), (2, 1))
    h = torch.tensor(np.stack([data[i : i + 21] for i in range(0, 220, 20)]))
    controls = [("a", 0, 1, True)] * len(h)
    occupied = replay(h, controls, True)
    assert all(x["proposal"] is None and x["adaptive"] == 1 for x in occupied)
    controls[3] = ("b", 0, 1, True)
    with pytest.raises(ValueError, match="Interrupted"):
        replay(h, controls, True)
