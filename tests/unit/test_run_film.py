from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.live_long import CHOOSING_HOURS
from scripts.run_film import (ORDER, TITLE, Piece, complete_hours, draw_frame, draw_newest, film_command, film_scores, frame_state, make_film, piece_of,
                              read_pieces, read_scores, revealed, run_order, shown_errors)
from src.world.live_streams import SECONDS


def record(version: str, to: list[int], rank: float = 40.0, seen: int = 1000) -> dict[str, object]:
    health = [{"hour": to[0], "second": to[1], "spread_mean": [0.1, 0.3], "spread_low": [0.0, 0.0], "rank": [rank, rank + 2]}]
    return {"version": version, "from": [0, 0], "to": to, "watched": 1, "frames_seen": seen, "health": health}


def write_run(place: Path, runs: dict[str, list[list[int]]]) -> None:
    for version, ends in runs.items():
        (place / version).mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(record(version, to, 30.0 + k, 100 * (k + 1))) for k, to in enumerate(ends)]
        (place / version / "progress.jsonl").write_text("\n".join(lines) + "\n")


def scores(hours: int = CHOOSING_HOURS) -> dict[str, object]:
    names = ("latent/ridge", "latent/net", "plain")
    found: dict[str, object] = {v: {n: {"by_hour": [[0.01 * (h + 1), 0.03 * (h + 1)] for h in range(hours)], "cities": [0.0, 0.0], "mean": 0.0} for n in names}
                                for v in ORDER}
    untrained = found["untrained"]
    assert isinstance(untrained, dict)
    for name in ("table", "window/ridge"):
        untrained[name] = {"by_hour": [[0.5, 0.5]] * hours, "cities": [0.5, 0.5], "mean": 0.5}
    return {"versions": found, "choice": "A"}


END = [CHOOSING_HOURS - 1, SECONDS]


def test_the_title_says_what_the_film_is() -> None:
    assert TITLE == "JEPA from zero, choosing run, 9 recorded cities"
    assert ORDER == ("untrained", "A", "B", "C")


def test_pieces_are_read_from_the_logs_with_health_averaged_over_the_cities(tmp_path: Path) -> None:
    write_run(tmp_path, {"untrained": [[1, 100]], "A": [[0, 900], [1, 2000]]})
    found = read_pieces(tmp_path)
    assert set(found) == {"untrained", "A"} and len(found["A"]) == 2
    assert found["A"][1] == Piece(version="A", hour=1, second=2000, frames_seen=200, rank=32.0, spread=0.2, health_at=1 + 2000 / SECONDS)


def test_health_is_placed_at_the_moment_it_was_read_not_where_the_piece_ended() -> None:
    line = record("A", [2, 1000])
    health = line["health"]
    assert isinstance(health, list)
    health[-1]["hour"], health[-1]["second"] = 1, 3599
    assert piece_of("A", line).health_at == 1 + 3599 / SECONDS
    assert piece_of("A", {"to": [0, 20], "health": []}).health_at is None


def test_frames_follow_the_order_the_loop_ran_the_pieces_in() -> None:
    def pieces(version: str, count: int) -> list[Piece]:
        return [Piece(version, k, 0, k, None, None) for k in range(count)]

    found = {"untrained": pieces("untrained", 2), "A": pieces("A", 3), "B": pieces("B", 1), "C": []}
    assert run_order(found) == [("untrained", 0), ("A", 0), ("B", 0), ("untrained", 1), ("A", 1), ("A", 2)]
    state = frame_state(found, run_order(found), 3)
    assert [len(state[v]) for v in ORDER] == [2, 1, 1, 0]


def test_errors_stay_hidden_until_all_four_have_ended_and_the_scores_are_written() -> None:
    ended = {v: [Piece(v, END[0], END[1], 1, None, None)] for v in ORDER}
    assert revealed(ended, scores())
    assert not revealed(ended, None)
    assert not revealed({**ended, "C": [Piece("C", END[0], END[1] - 1, 1, None, None)]}, scores())
    assert not revealed({v: ended[v] for v in ORDER[:3]}, scores())


def test_only_complete_scored_hours_are_shown_and_hours_one_to_five_never() -> None:
    assert complete_hours(Piece("A", 7, 100, 1, None, None)) == 7
    assert complete_hours(Piece("A", 7, SECONDS, 1, None, None)) == 8
    shown = shown_errors(scores(), "A", "latent/ridge", 8)
    assert [h for h, _ in shown] == [6, 7, 8]
    assert np.allclose([e for _, e in shown], [0.02 * 6, 0.02 * 7, 0.02 * 8])
    assert shown_errors(scores(), "A", "latent/ridge", 5) == []
    assert [h for h, _ in shown_errors(scores(), "untrained", "table", CHOOSING_HOURS)] == [6, 7, 8, 9, 10]


def test_city_means_skip_a_city_with_no_asked_moment_in_that_hour() -> None:
    table = scores()
    versions = table["versions"]
    assert isinstance(versions, dict)
    versions["B"]["latent/ridge"]["by_hour"][6] = [float("nan"), 0.4]
    assert shown_errors(table, "B", "latent/ridge", 7)[-1] == (7, 0.4)


def test_scores_are_read_only_when_written(tmp_path: Path) -> None:
    assert read_scores(tmp_path) is None
    (tmp_path / "scores.json").write_text(json.dumps(scores()))
    assert read_scores(tmp_path) == scores()


def test_a_frame_is_a_1280_by_720_picture_drawn_in_under_a_second(tmp_path: Path) -> None:
    write_run(tmp_path, {v: [[k, 1800] for k in range(4)] + [[7, 0]] for v in ORDER})
    found = read_pieces(tmp_path)
    state = frame_state(found, run_order(found), 19)
    draw_frame(state, None, 19, tmp_path / "hidden.png")
    began = time.monotonic()
    draw_frame(state, scores(), 19, tmp_path / "shown.png")
    assert time.monotonic() - began < 1.0
    other = scores()
    versions = other["versions"]
    assert isinstance(versions, dict)
    versions["A"]["latent/ridge"]["by_hour"] = [[0.2, 0.2]] * CHOOSING_HOURS
    draw_frame(state, other, 19, tmp_path / "other.png")
    with Image.open(tmp_path / "hidden.png") as hidden, Image.open(tmp_path / "shown.png") as shown, Image.open(tmp_path / "other.png") as moved:
        assert hidden.size == shown.size == (1280, 720)
        assert not np.array_equal(np.asarray(hidden), np.asarray(shown))
        assert not np.array_equal(np.asarray(shown), np.asarray(moved))


def test_frames_drawn_during_the_run_never_see_the_scores_even_when_written(tmp_path: Path) -> None:
    write_run(tmp_path, {v: [[0, 600], END] for v in ORDER[:3]} | {"C": [[0, 600]]})
    (tmp_path / "scores.json").write_text(json.dumps(scores()))
    assert film_scores(read_pieces(tmp_path), tmp_path) is None
    write_run(tmp_path, {"C": [[0, 600], END]})
    assert film_scores(read_pieces(tmp_path), tmp_path) == scores()


def test_the_newest_frame_is_numbered_by_its_place_in_the_run(tmp_path: Path) -> None:
    write_run(tmp_path, {"untrained": [[0, 600], [1, 0]], "A": [[0, 900]]})
    assert draw_newest(tmp_path) == tmp_path / "film" / "frames" / "frame_0002.png"
    assert (tmp_path / "film" / "frames" / "frame_0002.png").exists()


def test_the_film_is_joined_on_the_processor_and_without_ffmpeg_the_pictures_stay(tmp_path: Path) -> None:
    command = film_command(tmp_path / "frames", tmp_path / "film.mp4", "ffmpeg")
    assert command[0] == "ffmpeg" and "libx264" in command and "yuv420p" in command
    assert not any("videotoolbox" in part or "hwaccel" in part for part in command)
    write_run(tmp_path, {v: [[0, 600], [1, 0]] for v in ORDER})
    assert make_film(tmp_path, None) is None
    assert len(list((tmp_path / "film" / "frames").glob("frame_*.png"))) == 8


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_film_is_made_from_every_frame_when_ffmpeg_is_here(tmp_path: Path) -> None:
    write_run(tmp_path, {v: [[0, 600]] for v in ORDER})
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    film = make_film(tmp_path, ffmpeg)
    assert film is not None and film.exists() and film.stat().st_size > 0


def test_the_health_panels_draw_each_reading_at_its_own_moment(tmp_path: Path) -> None:
    def state(at: float) -> dict[str, list[Piece]]:
        return {v: [Piece(v, 2, 1000, 10, 40.0, 0.2, at)] for v in ORDER}

    draw_frame(state(1.5), None, 0, tmp_path / "early.png")
    draw_frame(state(2.25), None, 0, tmp_path / "late.png")
    with Image.open(tmp_path / "early.png") as early, Image.open(tmp_path / "late.png") as late:
        assert not np.array_equal(np.asarray(early), np.asarray(late))
