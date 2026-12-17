from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.live_long import CHOOSING, CHOOSING_HOURS, CHOOSING_SCORED, CONFIRMING, EPISODES, KEPT, OPENS, RATES, RECORDINGS, UNTRAINED, hour_from, piece_record
from src.world.life_readouts import LEARNERS
from src.world.live_streams import SECONDS, episode_closed, episode_events, episode_stream
from src.world.live_tuning import MOVING_STAGES
from src.world.long_life import VERSIONS, create_life, next_hour, save_life, watch
from src.world.motion import load_motion
from tests.unit.test_long_life import SMALL, hours

ROOT = Path(__file__).resolve().parents[2]


def test_the_choosing_and_confirming_cities_are_split_by_a_rule_named_before_any_run() -> None:
    assert len(KEPT) == 19 and list(KEPT) == sorted(KEPT)
    assert CHOOSING == KEPT[1::2] and CONFIRMING == KEPT[0::2]
    assert len(CHOOSING) == 9 and len(CONFIRMING) == 10 and not set(CHOOSING) & set(CONFIRMING)


def test_a_life_is_episodes_one_to_thirty_and_each_version_has_one_rate() -> None:
    assert EPISODES == tuple(range(1, 31))
    assert RATES == {"A": 1e-4, "B": 1e-4, "C": 1e-4}
    assert CHOOSING_HOURS == 10 and [EPISODES[h] for h in CHOOSING_SCORED] == [6, 7, 8, 9, 10]


def test_the_untrained_copy_carries_every_simple_learner_and_never_learns() -> None:
    assert UNTRAINED.frozen and UNTRAINED.learners == LEARNERS and UNTRAINED.table
    assert replace(UNTRAINED, frozen=False, learners=("latent",), table=False) == VERSIONS["B"]


@pytest.mark.skipif(not (ROOT / RECORDINGS / "rover-vancouver-1.json.gz").exists(), reason="needs the recordings")
def test_an_hour_asks_only_valid_moving_moments_and_carries_the_signal_and_the_closed_count() -> None:
    hour = hour_from(ROOT / RECORDINGS, "vancouver", 1)
    motion = load_motion([ROOT / RECORDINGS / "rover-vancouver-1.json.gz"])
    rows = [seq.rows for seq in motion.sequences]
    stream = episode_stream(rows, motion.fields, motion.privileged, SECONDS)
    raw = episode_events(rows, motion.fields, SECONDS)[..., OPENS]
    kept = stream.valid & np.isin(stream.stage, MOVING_STAGES)
    assert np.array_equal(np.isfinite(hour.labels), np.isfinite(raw) & kept)
    assert (np.isfinite(raw) & ~kept).any()
    assert hour.signal is not None and hour.signal.dtype == bool and hour.signal.shape == (SECONDS, 4)
    column = motion.fields.index("crossing_signal")
    assert np.array_equal(hour.signal, np.stack([r[:SECONDS, column] > 0.5 for r in rows], axis=1))
    assert hour.closed is not None and np.array_equal(hour.closed, episode_closed(rows, motion.fields, SECONDS))


def test_a_piece_record_logs_the_seconds_watched_and_the_frames_seen_in_every_city(tmp_path: Path) -> None:
    life = create_life(SMALL, [3, 4], [3e-3, 1e-3], hours(0), torch.float64, torch.device("cpu"), store=torch.float64)
    watch(life, hours(0), SMALL.seconds, budget=1e9)
    next_hour(life, hours(1))
    watch(life, hours(1), 10, budget=1e9)
    save_life(life, tmp_path)
    record = piece_record("A", ("x", "y"), [0, 50], life, 2.0, 0.5, tmp_path, torch.device("cpu"))
    machines = life.pool.frames.shape[2]
    assert record["to"] == [1, 10] and record["watched"] == SMALL.seconds - 40 and record["frames_seen"] == (SMALL.seconds + 10) * machines * 2
    assert record["ms_per_watched_second"] == 100.0 and record["hour_loading_seconds"] == 0.5 and record["health"] == life.health[-1:]
