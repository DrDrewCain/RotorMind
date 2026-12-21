import torch
import pytest
from scripts.flight_contrast import match_pairs, pair_loss, preference


def test_pairs_require_the_same_flight_and_disjoint_approaches():
    x = torch.zeros(10, 174)
    x[:, 0] = torch.tensor([0, 0, 0, 9, 4, 1, 0, 0, 2, 0])
    current = torch.ones(10, dtype=torch.long)
    end = current.clone()
    end[0] = 3
    current[6] = end[6] = 2
    expert = torch.zeros_like(current)
    expert[7] = 1
    idx = match_pairs(x, current, end, expert, ["one"] * 9 + ["two"], 1)
    assert idx.tolist() == [[0, 5]]
    dense = match_pairs(x, current, end, expert, ["one"] * 9 + ["two"], 20)
    assert dense.shape == (0, 2)
    with pytest.raises(ValueError):
        match_pairs(x, current, end, expert, ["one"] * 10, 3)


def test_change_log_odds_must_exceed_the_steady_case():
    z = torch.tensor(
        [[[0.0, 2.0, 4.0, 1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 1.0, 3.0, 0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    y = torch.tensor([[2, 1]])
    assert preference(z, y).item() == 3.0
    assert preference(z + torch.tensor([1.0, 3.0]).reshape(1, 2, 1), y).item() == 3.0
    cost = pair_loss(z, y, "matched")
    assert cost < pair_loss(z.flip(1), y, "matched")
    cost.backward()
    assert z.grad is not None and z.grad[0, 0, 2] < 0 and z.grad[0, 1, 2] > 0
    assert not z.grad[:, :, 3:].any()
    with pytest.raises(ValueError):
        pair_loss(z, torch.tensor([[1, 1]]), "matched")


def test_reference_timing_keeps_missing_and_late_changes_separate():
    from scripts.reference_timing import summarize

    records = [
        {"now": 0, "actual": 3, "adaptive": 3},
        {"now": 1, "actual": 3, "adaptive": 1},
        {"now": 3, "actual": 3, "adaptive": 1},
        {"now": 0, "actual": 1, "adaptive": 0},
        {"now": 0, "actual": 4, "adaptive": 0},
    ]
    goals = torch.tensor([[3, 3, 3, 3], [1, 1, 3, 3], [3, 3, 3, 3], [-1, 1, 1, 1], [0, 0, 0, 0]])
    scores = summarize(records, goals)
    assert scores["changes"] == 4 and scores["climbStarts"] == 2
    assert scores["groups"]["issue"] == {"n": 1, "correct": 1, "starts": 1, "startsCorrect": 1}
    assert scores["groups"]["500"]["n"] == 1
    assert scores["groups"]["missing"]["n"] == scores["groups"]["other"]["n"] == 1
    with pytest.raises(ValueError):
        summarize(records, goals[:, :3])


def test_posthoc_targets_use_distinct_past_only_quarters():
    import numpy as np
    from scripts.reference_timing import goal_series

    t = np.array([1000000, 1250001, 1500000, 1700000, 1999999], dtype=np.int64)
    v = np.zeros((5, 11))
    v[:, 4] = [1, 2, -1, np.nan, 3]
    anchors = np.array([1000000, 2000000], dtype=np.int64)
    assert goal_series(t, v, anchors).tolist() == [[1, -1, 2, -1], [1, -1, -1, -1]]
