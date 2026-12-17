from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.readout_choice import SCORED, advance, asked_labels, merged_cities
from src.world.live_tuning import MOVING_STAGES
from src.world.readout_choice import create_choice
from tests.unit.test_readout_choice import made_hour


def test_scored_hours_leave_out_the_third_episode() -> None:
    assert SCORED == (0, 1, 3, 4)


def test_only_valid_moving_moments_keep_their_label() -> None:
    labels = np.array([[1.0, 0.0], [np.nan, 1.0], [0.0, 1.0]])
    valid = np.array([[True, True], [True, True], [False, True]])
    moving, still = MOVING_STAGES[0], max(MOVING_STAGES) + 1
    stage = np.array([[moving, still], [moving, moving], [moving, moving]])
    found = asked_labels(labels, valid, stage)
    assert np.array_equal(np.isfinite(found), np.array([[True, False], [False, True], [False, True]]))
    assert found[0, 0] == 1.0 and found[2, 1] == 1.0


def test_each_city_s_inputs_are_joined_into_one_score_row_and_plain_must_agree() -> None:
    results: list[dict[str, object]] = [{"city": "a", "kind": "now", "scores": {"plain": 0.2, "waits/now": 0.1, "refit/now": 0.3}},
               {"city": "a", "kind": "window", "scores": {"plain": 0.2, "waits/window": 0.4, "refit/window": 0.5}},
               {"city": "b", "kind": "now", "scores": {"plain": 0.1, "waits/now": 0.2, "refit/now": 0.2}},
               {"city": "b", "kind": "window", "scores": {"plain": 0.1, "waits/window": 0.3, "refit/window": 0.1}}]
    found = merged_cities(results)
    assert found == [{"plain": 0.2, "waits/now": 0.1, "refit/now": 0.3, "waits/window": 0.4, "refit/window": 0.5},
                     {"plain": 0.1, "waits/now": 0.2, "refit/now": 0.2, "waits/window": 0.3, "refit/window": 0.1}]


def test_a_city_run_in_one_hour_pieces_gives_the_same_result_as_in_one_go(tmp_path: Path) -> None:
    hours = {episode: made_hour(episode) for episode in (1, 2, 3)}
    make = partial(create_choice, ("now",), 0, 4, 50, 40)
    whole = advance("x", "now", hours.__getitem__, tmp_path / "whole", float("inf"), make, (1, 2, 3), (0, 2))
    assert whole is not None
    calls, pieces = 0, None
    while pieces is None and calls < 5:
        pieces = advance("x", "now", hours.__getitem__, tmp_path / "pieces", 0.0, make, (1, 2, 3), (0, 2))
        calls += 1
    assert calls == 3 and pieces is not None
    assert pieces["scores"] == whole["scores"] and pieces["picks"] == whole["picks"] and pieces["hours"] == whole["hours"]
    assert json.loads((tmp_path / "pieces" / "x-now.json").read_text())["scores"] == whole["scores"]
