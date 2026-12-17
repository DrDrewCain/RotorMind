from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.live_long import CHOOSING, OPENS, RECORDINGS
from src.world.live_streams import SECONDS, episode_events, episode_stream
from src.world.live_tuning import MOVING_STAGES
from src.world.motion import load_motion
from src.world.readout_choice import chosen_readout, city_scores, create_choice, run_hour

EPISODES = (1, 2, 3, 4, 5)
SCORED = (0, 1, 3, 4)
FOLDER = Path("data/live-03/readout-choice")


def asked_labels(labels: np.ndarray, valid: np.ndarray, stage: np.ndarray) -> np.ndarray:
    found: np.ndarray = np.where(valid & np.isin(stage, MOVING_STAGES), labels, np.nan)
    return found


def hour_of(recordings: Path, city: str, episode: int) -> tuple[np.ndarray, np.ndarray]:
    motion = load_motion([recordings / f"rover-{city}-{episode}.json.gz"])
    rows = [seq.rows for seq in motion.sequences]
    stream = episode_stream(rows, motion.fields, motion.privileged, SECONDS)
    return stream.frames, asked_labels(episode_events(rows, motion.fields, SECONDS)[..., OPENS], stream.valid, stream.stage)


def run_city(city: str, kind: str, recordings: Path) -> dict[str, object]:
    life = create_choice((kind,), seed=CHOOSING.index(city))
    began = time.monotonic()
    for episode in EPISODES:
        run_hour(life, *hour_of(recordings, city, episode))
    return {"city": city, "kind": kind, "scores": city_scores(life, SCORED), "hours": [city_scores(life, (h,)) for h in range(len(EPISODES))],
            "picks": {name: counts.tolist() for name, counts in life.picks.items()}, "moments": int(sum(np.isfinite(life.labels[h]).sum() for h in SCORED)),
            "seconds": round(time.monotonic() - began, 1)}


def merged_cities(results: list[dict[str, object]]) -> list[dict[str, float]]:
    cities: dict[str, dict[str, float]] = {}
    for result in results:
        scores = result["scores"]
        assert isinstance(scores, dict)
        kept = cities.setdefault(str(result["city"]), {})
        assert kept.get("plain", scores["plain"]) == scores["plain"]
        kept.update({str(k): float(v) for k, v in scores.items()})
    return list(cities.values())


def summary(folder: Path) -> dict[str, object]:
    results = [json.loads(path.read_text()) for path in sorted(folder.glob("*.json")) if path.name != "summary.json"]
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
    parser.add_argument("--folder", type=Path, default=FOLDER)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.summary:
        found = summary(args.folder)
        (args.folder / "summary.json").write_text(json.dumps(found, indent=1))
        print(json.dumps(found, indent=1))
        return
    for city in args.cities:
        result = run_city(city, args.kind, RECORDINGS)
        (args.folder / f"{city}-{args.kind}.json").write_text(json.dumps(result, indent=1))
        print(city, args.kind, result["seconds"], json.dumps(result["scores"]), flush=True)


if __name__ == "__main__":
    main()
