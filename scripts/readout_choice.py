from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.live_long import CHOOSING, OPENS, RECORDINGS
from scripts.live_long import hour_from as live_hour
from src.world.life_readouts import create_readouts, join_simple, plain_now, table_now
from src.world.life_scores import brier_parts, pooled
from src.world.long_life import Hour
from src.world.running_ridge import LAG
from src.world.live_streams import SECONDS, episode_events, episode_stream
from src.world.motion import load_motion
from src.world.readout_choice import ChoiceLife, asked_labels, chosen_readout, city_scores, create_choice, load_choice, run_hour, save_choice

EPISODES = (1, 2, 3, 4, 5)
SCORED = (0, 1, 3, 4)
FOLDER = Path("data/live-03/readout-choice")


def hour_of(recordings: Path, city: str, episode: int) -> tuple[np.ndarray, np.ndarray]:
    motion = load_motion([recordings / f"rover-{city}-{episode}.json.gz"])
    rows = [seq.rows for seq in motion.sequences]
    stream = episode_stream(rows, motion.fields, motion.privileged, SECONDS)
    return stream.frames, asked_labels(episode_events(rows, motion.fields, SECONDS)[..., OPENS], stream.valid, stream.stage)


def result_of(life: ChoiceLife, city: str, kind: str, scored: tuple[int, ...]) -> dict[str, object]:
    return {"city": city, "kind": kind, "scores": city_scores(life, scored), "hours": [city_scores(life, (h,)) for h in range(len(life.frames))],
            "picks": {name: counts.tolist() for name, counts in life.picks.items()}, "flat": life.flat,
            "moments": int(sum(np.isfinite(life.forecasts["plain"][h]).sum() for h in scored))}


def advance(city: str, kind: str, hours_of: Callable[[int], tuple[np.ndarray, np.ndarray]], folder: Path, budget: float,
            make: Callable[[], ChoiceLife], episodes: tuple[int, ...] = EPISODES, scored: tuple[int, ...] = SCORED) -> dict[str, object] | None:
    began, state = time.monotonic(), folder / "state" / f"{city}-{kind}"
    life = load_choice(state, [hours_of(e) for e in episodes[: done_hours(state)]]) if (state / "numbers.json").exists() else make()
    longest = 0.0
    for episode in episodes[len(life.frames):]:
        if longest and time.monotonic() - began + 1.3 * longest > budget:
            break
        started = time.monotonic()
        run_hour(life, *hours_of(episode))
        longest = max(longest, time.monotonic() - started)
    save_choice(life, state)
    if len(life.frames) < len(episodes):
        return None
    result = result_of(life, city, kind, scored)
    (folder / f"{city}-{kind}.json").write_text(json.dumps(result, indent=1))
    return result


def done_hours(state: Path) -> int:
    found: int = json.loads((state / "numbers.json").read_text())["hours"]
    return found


def merged_cities(results: list[dict[str, object]]) -> list[dict[str, float]]:
    cities: dict[str, dict[str, float]] = {}
    for result in results:
        scores = result["scores"]
        assert isinstance(scores, dict)
        kept = cities.setdefault(str(result["city"]), {})
        assert kept.get("plain", scores["plain"]) == scores["plain"]
        kept.update({str(k): float(v) for k, v in scores.items()})
    return list(cities.values())


def simple_forecasts(hours: list[Hour], context: int = 32) -> dict[str, list[np.ndarray]]:
    seconds, machines = hours[0].labels.shape
    made = create_readouts((), {}, [0], machines, seconds, 1, True, torch.float64, torch.device("cpu"))
    found: dict[str, list[np.ndarray]] = {"plain": [], "table": []}
    for hour in hours:
        if hour.signal is None or hour.closed is None:
            raise ValueError("the table needs the signal and the seconds closed")
        asked = np.where(np.isfinite(hour.labels) & (np.arange(seconds)[:, None] >= context - 1), hour.labels, np.nan)
        plain, table = np.full(asked.shape, np.nan), np.full(asked.shape, np.nan)
        for second in range(seconds):
            if second >= LAG:
                join_simple(made, asked[second - LAG][None], hour.signal[second - LAG][None], hour.closed[second - LAG][None])
            now = np.isfinite(asked[second])
            if now.any():
                plain[second, now] = plain_now(made)[0]
                table[second, now] = table_now(made, hour.signal[second][None], hour.closed[second][None])[0, now]
        found["plain"].append(plain)
        found["table"].append(table)
    return found


def simple_step(cities: tuple[str, ...], recordings: Path, folder: Path) -> dict[str, object]:
    each = {}
    for city in cities:
        hours = [live_hour(recordings, city, episode) for episode in EPISODES]
        found = simple_forecasts(hours)
        labels = np.stack([h.labels for h in hours])[:, None]
        each[city] = {name: float(pooled(*brier_parts(np.stack(kept)[:, None], labels), SCORED)[0]) for name, kept in found.items()}
    means = {name: float(np.mean([c[name] for c in each.values()])) for name in ("plain", "table")}
    result: dict[str, object] = {"means": means, "cities": each}
    (folder / "simple.json").write_text(json.dumps(result, indent=1))
    return result


def summary(folder: Path) -> dict[str, object]:
    results = [json.loads(path.read_text()) for path in sorted(folder.glob("*-*.json"))]
    picks: dict[str, list[int]] = {}
    for result in results:
        for name, counts in result["picks"].items():
            picks[name] = [a + b for a, b in zip(picks.get(name, [0] * len(counts)), counts, strict=True)]
    return {**asdict(chosen_readout(merged_cities(results))), "picks": picks, "cities": sorted({str(r["city"]) for r in results})}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cities", nargs="*", default=list(CHOOSING))
    parser.add_argument("--kind", choices=("now", "window"), default="now")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--simple", action="store_true")
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--budget", type=float, default=200.0)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.simple:
        print(json.dumps(simple_step(tuple(args.cities), RECORDINGS, args.folder), indent=1))
        return
    if args.summary:
        found = summary(args.folder)
        (args.folder / "summary.json").write_text(json.dumps(found, indent=1))
        print(json.dumps(found, indent=1))
        return
    began = time.monotonic()
    for city in args.cities:
        if (args.folder / f"{city}-{args.kind}.json").exists():
            continue
        left = args.budget - (time.monotonic() - began)
        result = advance(city, args.kind, partial(hour_of, RECORDINGS, city), args.folder, left, partial(create_choice, (args.kind,), CHOOSING.index(city)))
        print(city, args.kind, round(time.monotonic() - began, 1), "done" if result else "saved", json.dumps(result["scores"]) if result else "", flush=True)
        if result is None:
            return


if __name__ == "__main__":
    main()
