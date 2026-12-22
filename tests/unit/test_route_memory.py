"""Checks for prefix retrieval, flight grouping and delayed feedback."""

from zipfile import ZipFile

import pytest
import torch
from torch import nn

from scripts.flight_jepa import MotionJEPA
from scripts.route_memory import WINDOW, archive, encode, evaluate, recall, replay, subset


def test_groups_are_fixed_and_no_partial_archive_can_train(tmp_path):
    assert subset("20220516_researchData/flight_data/test4_bbg.csv") == "train"
    assert subset("20220830_researchData/flight_data/test4_bbg.csv") == "novel"
    assert subset("20220901_utilizationFlights/flight_data/test10_bbg.csv") == "familiar"
    with pytest.raises(ValueError):
        subset("20220901_researchData/flight_data/test3_bbg.csv")
    z = tmp_path / "empty.zip"
    with ZipFile(z, "w"):
        pass
    with pytest.raises(ValueError, match="missing"):
        archive(z)


def test_retrieval_matches_online_prefix_is_bounded_and_translation_invariant():
    history = torch.randn(WINDOW + 5, 9)
    features = recall(history)
    for end in (2, 10, WINDOW + 3):
        torch.testing.assert_close(features[end - 2], recall(history[:end])[-1])
    history[: -WINDOW - 1] = 500
    torch.testing.assert_close(features[-1], recall(history)[-1])
    history[:, :3] += 10
    torch.testing.assert_close(features[-1], recall(history)[-1], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        recall(history[:1])


def test_mutating_next_reading_does_not_change_any_prior_decision():
    base = MotionJEPA().eval()
    history = torch.randn(13, 9)
    history[7, 3:6] = 0
    before = encode(base, history)
    history[7:] = 30
    after = encode(base, history)
    assert before[3][5] != after[3][5]
    for i in range(3):
        torch.testing.assert_close(before[i][:6], after[i][:6])


def test_gradient_is_delayed_and_reset_at_segment_boundaries():
    head = nn.Sequential(nn.Linear(2, 7, bias=False))
    with torch.no_grad():
        head[0].weight.zero_()
    z = torch.ones(3, 2)
    prior = torch.zeros(3, 7)
    target = torch.tensor([5, 6, 0])
    batch = z, prior, target, target
    rows = replay(head, head, batch)
    assert rows[0]["adaptive"] == rows[0]["fixed"] == 0
    assert rows[1]["adaptive"] == 5 and rows[1]["fixed"] == 0
    assert rows[1]["issued"] == rows[0]["feedback"]
    assert all(r["updated"] for r in rows)
    assert rows == replay(head, head, batch)
    assert head[0].weight.count_nonzero() == 0


def test_accuracy_alone_cannot_pass_when_turns_are_missed():
    data = [
        dict(
            actual=int(i % 20 == 0), current=0, jepa=0, control=0, fixed=0, adaptive=0, updated=True
        )
        for i in range(600)
    ]
    result = evaluate(data, False)
    assert result["scores"]["adaptive"]["accuracy"] == 0.95
    assert not result["passed"]
