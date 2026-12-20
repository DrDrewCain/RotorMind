from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.readout_choice import SCORED, advance, asked_labels, merged_cities, simple_forecasts
from src.world.live_tuning import MOVING_STAGES
from src.world.long_life import Hour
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


def test_the_plain_rate_and_the_table_by_signal_and_seconds_closed_forecast_from_joined_labels_only() -> None:
    random = np.random.default_rng(3)
    hours = []
    for _ in range(2):
        labels = np.where(random.random((60, 2)) < 0.4, (random.random((60, 2)) < 0.5).astype(float), np.nan)
        hours.append(Hour(frames=np.zeros((60, 2, 3)), pace=np.zeros((60, 2)), labels=labels, signal=random.random((60, 2)) < 0.5,
                          closed=random.integers(0, 40, (60, 2))))
    found = simple_forecasts(hours, context=4)
    moments = [(h, t, m) for h in range(2) for t in range(3, 60) for m in range(2) if np.isfinite(hours[h].labels[t, m])]

    def key(h: int, t: int, m: int) -> tuple[bool, int]:
        signal, closed = hours[h].signal, hours[h].closed
        assert signal is not None and closed is not None
        return bool(signal[t, m]), min(int(closed[t, m]), 32)

    for h in range(2):
        for t in range(60):
            for m in range(2):
                if (h, t, m) not in moments:
                    assert np.isnan(found["table"][h][t, m]) and np.isnan(found["plain"][h][t, m])
                    continue
                seen = [(a, b, c) for a, b, c in moments if (a < h and b <= 51) or (a == h and b <= t - 8)]
                values = [float(hours[a].labels[b, c]) for a, b, c in seen]
                rate = float(np.mean(values)) if values else 0.5
                alike = [v for (a, b, c), v in zip(seen, values, strict=True) if key(a, b, c) == key(h, t, m)]
                assert np.isclose(found["plain"][h][t, m], rate)
                assert np.isclose(found["table"][h][t, m], (sum(alike) + rate) / (len(alike) + 1))
