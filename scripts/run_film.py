from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.live_long import CHOOSING_HOURS, CHOOSING_SCORED
from src.world.live_streams import SECONDS

TITLE = "JEPA from zero, choosing run, 9 recorded cities"
ORDER = ("untrained", "A", "B", "C")
READOUT = "latent/ridge"
NAMES = {"A": "A", "B": "B", "C": "C", "untrained": "untrained copy"}
COLOURS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "untrained": "#f2a600"}
MARKERS = {"A": "o", "B": "s", "C": "^", "untrained": "D"}
LINES = {"table": ("table by signal and seconds closed", "table", (0, (6, 3))), "plain": ("plain rate", "plain rate", (0, (1, 2))),
         "window/ridge": ("32 s given directly, refitted ridge", "32 s", (0, (6, 2, 1, 2)))}
RIGHT = CHOOSING_HOURS + 1.3
SURFACE, INK, MUTED, GRID, AXIS, SHADE = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f3f3f3"
TOP, RANK_TOP = 0.30, 128
STREAMS = "4 machines in each of 9 cities"


@dataclass(frozen=True)
class Piece:
    version: str
    hour: int
    second: int
    frames_seen: int | None
    rank: float | None
    spread: float | None
    health_at: float | None = None


def mean_of(values: object) -> float | None:
    if not isinstance(values, list) or not values:
        return None
    return float(np.mean([float(v) for v in values]))


def piece_of(version: str, record: object) -> Piece:
    if not isinstance(record, dict):
        raise ValueError("a progress line is not a record")
    to, seen, health = record.get("to"), record.get("frames_seen"), record.get("health")
    if not (isinstance(to, list) and len(to) == 2 and all(isinstance(v, int) for v in to)):
        raise ValueError("a progress line has no place in the life")
    last = health[-1] if isinstance(health, list) and health and isinstance(health[-1], dict) else {}
    hour, second = last.get("hour"), last.get("second")
    at = hour + second / SECONDS if isinstance(hour, int) and isinstance(second, int) else None
    return Piece(version=version, hour=to[0], second=to[1], frames_seen=seen if isinstance(seen, int) else None,
                 rank=mean_of(last.get("rank")), spread=mean_of(last.get("spread_mean")), health_at=at)


def read_pieces(place: Path) -> dict[str, list[Piece]]:
    found = {}
    for version in ORDER:
        progress = place / version / "progress.jsonl"
        if progress.exists():
            found[version] = [piece_of(version, json.loads(line)) for line in progress.read_text().splitlines() if line.strip()]
    return found


def read_scores(place: Path) -> dict[str, object] | None:
    path = place / "scores.json"
    if not path.exists():
        return None
    loaded = json.loads(path.read_text())
    if not isinstance(loaded, dict):
        raise ValueError("the scores are not a table")
    return {str(key): value for key, value in loaded.items()}


def run_order(pieces: dict[str, list[Piece]]) -> list[tuple[str, int]]:
    rounds = max((len(kept) for kept in pieces.values()), default=0)
    return [(version, k) for k in range(rounds) for version in ORDER if k < len(pieces.get(version, []))]


def frame_state(pieces: dict[str, list[Piece]], order: list[tuple[str, int]], frame: int) -> dict[str, list[Piece]]:
    done = order[: frame + 1]
    return {version: pieces.get(version, [])[: sum(1 for v, _ in done if v == version)] for version in ORDER}


def finished(piece: Piece) -> bool:
    return (piece.hour, piece.second) == (CHOOSING_HOURS - 1, SECONDS)


def revealed(pieces: dict[str, list[Piece]], scores: dict[str, object] | None) -> bool:
    return scores is not None and all(pieces.get(version) and finished(pieces[version][-1]) for version in ORDER)


def film_scores(pieces: dict[str, list[Piece]], place: Path) -> dict[str, object] | None:
    scores = read_scores(place)
    return scores if revealed(pieces, scores) else None


def complete_hours(piece: Piece) -> int:
    return piece.hour + 1 if piece.second >= SECONDS else piece.hour


def by_hour(scores: dict[str, object], version: str, name: str) -> list[list[float]]:
    versions = scores.get("versions")
    kept = versions.get(version) if isinstance(versions, dict) else None
    scored = kept.get(name) if isinstance(kept, dict) else None
    rows = scored.get("by_hour") if isinstance(scored, dict) else None
    if not isinstance(rows, list):
        return []
    return [[float(v) for v in row] for row in rows if isinstance(row, list)]


def city_mean(row: list[float]) -> float:
    finite = [v for v in row if np.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


def shown_errors(scores: dict[str, object], version: str, name: str, done: int) -> list[tuple[int, float]]:
    rows = by_hour(scores, version, name)
    found = [(hour + 1, city_mean(rows[hour])) for hour in CHOOSING_SCORED if hour < min(done, len(rows))]
    return [(hour, error) for hour, error in found if np.isfinite(error)]


def done_of(state: dict[str, list[Piece]], version: str) -> int:
    kept = state.get(version, [])
    return complete_hours(kept[-1]) if kept else 0


def life_hours(piece: Piece) -> float:
    return piece.hour + piece.second / SECONDS


def styled(axes: Axes, title: str) -> None:
    axes.set_facecolor(SURFACE)
    axes.set_title(title, loc="left", color=INK, fontsize=11)
    axes.grid(True, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, labelsize=9)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)


def error_lines(state: dict[str, list[Piece]], scores: dict[str, object]) -> list[tuple[str, list[tuple[int, float]]]]:
    versions = [(version, shown_errors(scores, version, READOUT, done_of(state, version))) for version in ORDER]
    simple = [(name, shown_errors(scores, "untrained", name, done_of(state, "untrained"))) for name in LINES]
    return versions + simple


def draw_errors(axes: Axes, state: dict[str, list[Piece]], scores: dict[str, object] | None) -> None:
    styled(axes, "Error by hour, through the refitted ridge")
    lines = error_lines(state, scores) if scores is not None else []
    top = max([TOP] + [1.1 * e for _, shown in lines for _, e in shown])
    axes.set_xlim(0.5, RIGHT)
    axes.set_ylim(0.0, top)
    axes.set_xticks(range(1, CHOOSING_HOURS + 1))
    axes.set_xlabel("hour of the life", color=MUTED, fontsize=10)
    axes.set_ylabel("Brier error, mean over the 9 cities", color=MUTED, fontsize=10)
    axes.axvspan(0.5, CHOOSING_SCORED[0] + 0.5, color=SHADE, linewidth=0)
    axes.text((CHOOSING_SCORED[0] + 1) / 2, 0.97 * top, "hours 1 to 5\nwatched, not scored", ha="center", va="top", color=MUTED, fontsize=10)
    if scores is None:
        axes.text((CHOOSING_SCORED[0] + 1 + CHOOSING_HOURS) / 2, top / 2, "hours 6 to 10 are scored:\nerrors are shown after the run",
                  ha="center", va="center", color=MUTED, fontsize=11)
        return
    for name, shown in lines:
        if not shown:
            continue
        hours, errors = [h for h, _ in shown], [e for _, e in shown]
        if name in LINES:
            label, short, dashes = LINES[name]
            axes.plot(hours, errors, color=MUTED, linewidth=1.5, linestyle=dashes, label=label)
            axes.text(hours[-1] + 0.12, errors[-1], short, color=MUTED, fontsize=9, va="center")
            continue
        axes.plot(hours, errors, color=COLOURS[name], linewidth=2, marker=MARKERS[name], markersize=6, label=NAMES[name])
    if any(shown for _, shown in lines):
        axes.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)


def draw_health(axes: Axes, state: dict[str, list[Piece]], part: str, title: str) -> None:
    styled(axes, title)
    axes.set_xlim(0, CHOOSING_HOURS)
    highest = 0.0
    for version in ORDER:
        kept = [(p.health_at, p.rank if part == "rank" else p.spread) for p in state.get(version, [])]
        points = [(x, y) for x, y in kept if x is not None and y is not None]
        if not points:
            continue
        highest = max(highest, max(y for _, y in points))
        axes.plot([x for x, _ in points], [y for _, y in points], color=COLOURS[version], linewidth=2, marker=MARKERS[version], markersize=5,
                  label=NAMES[version])
    axes.set_ylim(0, RANK_TOP if part == "rank" else max(highest * 1.15, 1e-3))
    axes.set_xlabel("hours of the life watched", color=MUTED, fontsize=9)


def frames_text(piece: Piece | None) -> str:
    if piece is None:
        return "not started"
    seen = f"{piece.frames_seen:,}" if piece.frames_seen is not None else "not logged"
    return f"{life_hours(piece):5.2f} of {CHOOSING_HOURS} hours  {seen} frames"


def draw_progress(axes: Axes, state: dict[str, list[Piece]]) -> None:
    axes.axis("off")
    axes.set_title("Where each life is", loc="left", color=INK, fontsize=11)
    axes.text(0.0, -0.12, f"frames: one a second from each of {STREAMS}", color=MUTED, fontsize=9, transform=axes.transAxes)
    for row, version in enumerate(ORDER):
        kept = state.get(version, [])
        y = 0.82 - row * 0.24
        axes.plot([0.0], [y], marker=MARKERS[version], color=COLOURS[version], markersize=8, transform=axes.transAxes, clip_on=False)
        axes.text(0.05, y, NAMES[version], color=INK, fontsize=10, va="center", transform=axes.transAxes)
        axes.text(0.34, y, frames_text(kept[-1] if kept else None), color=INK, fontsize=9, va="center", family="monospace", transform=axes.transAxes)


def draw_frame(state: dict[str, list[Piece]], scores: dict[str, object] | None, frame: int, path: Path) -> None:
    figure = Figure(figsize=(12.8, 7.2), dpi=100, facecolor=SURFACE)
    grid = figure.add_gridspec(3, 2, width_ratios=(1.55, 1), height_ratios=(1, 1, 0.75), left=0.06, right=0.97, top=0.85, bottom=0.08,
                               wspace=0.16, hspace=0.6)
    figure.text(0.06, 0.95, TITLE, fontsize=18, color=INK, weight="bold")
    figure.text(0.06, 0.905, f"After piece {frame + 1} of the run. Every figure comes from the run's own logs.", fontsize=11, color=MUTED)
    draw_errors(figure.add_subplot(grid[:, 0]), state, scores)
    draw_health(figure.add_subplot(grid[0, 1]), state, "rank", "Effective rank of the latents (of 128)")
    draw_health(figure.add_subplot(grid[1, 1]), state, "spread", "Spread of the latents")
    draw_progress(figure.add_subplot(grid[2, 1]), state)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor=SURFACE)


def frame_path(place: Path, frame: int) -> Path:
    return place / "film" / "frames" / f"frame_{frame:04d}.png"


def draw_newest(place: Path) -> Path:
    pieces = read_pieces(place)
    order = run_order(pieces)
    if not order:
        raise ValueError("no piece has run yet")
    frame = len(order) - 1
    path = frame_path(place, frame)
    draw_frame(frame_state(pieces, order, frame), film_scores(pieces, place), frame, path)
    return path


def film_command(frames: Path, out: Path, ffmpeg: str) -> list[str]:
    return [ffmpeg, "-y", "-loglevel", "error", "-framerate", "2", "-i", str(frames / "frame_%04d.png"), "-vf", "tpad=stop_mode=clone:stop_duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-threads", "3", str(out)]


def make_film(place: Path, ffmpeg: str | None) -> Path | None:
    pieces = read_pieces(place)
    order, scores = run_order(pieces), film_scores(pieces, place)
    for stale in (place / "film" / "frames").glob("frame_*.png"):
        stale.unlink()
    for frame in range(len(order)):
        draw_frame(frame_state(pieces, order, frame), scores, frame, frame_path(place, frame))
    if ffmpeg is None:
        return None
    out = place / "film" / "film.mp4"
    subprocess.run(film_command(place / "film" / "frames", out, ffmpeg), check=True, timeout=120)
    return out


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path, default=Path("data/live-03"))
    cli.add_argument("--film", action="store_true")
    args = cli.parse_args()
    place = args.folder / "life" / "run"
    if args.film:
        made = make_film(place, shutil.which("ffmpeg"))
        print(made if made is not None else f"no ffmpeg here: the pictures are in {place / 'film' / 'frames'}")
        return
    print(draw_newest(place))


if __name__ == "__main__":
    main()
