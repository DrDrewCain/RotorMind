from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.live_stage_one import device_now
from src.world.live_learner import layers, mlp, sigreg_each
from src.world.jepa import unit_directions
from src.world.life_readouts import LEARNERS
from src.world.life_scores import score_table
from src.world.live_streams import SECONDS, episode_closed, episode_events, episode_stream
from src.world.long_life import VERSIONS, Hour, Life, advance_life, create_life, life_weights, pool_bytes
from src.world.readout_choice import asked_labels
from src.world.motion import load_motion

KEPT = ("amsterdam", "bangkok", "barcelona", "berlin", "chicago-downtown", "hong-kong", "las-vegas", "los-angeles", "miami", "new-york", "rome",
        "san-diego", "san-francisco", "san-jose", "seattle", "shanghai", "toronto", "vancouver", "washington")
CHOOSING = KEPT[1::2]
CONFIRMING = KEPT[0::2]
EPISODES = tuple(range(1, 31))
RATES = {"A": 1e-4, "B": 1e-4, "C": 1e-4}
RECORDINGS = Path("data/motion-02")
OPENS = 1


UNTRAINED = replace(VERSIONS["B"], frozen=True, learners=LEARNERS, table=True)
CHOOSING_HOURS = 10
CHOOSING_SCORED = (5, 6, 7, 8, 9)


def hour_from(recordings: Path, city: str, episode: int) -> Hour:
    motion = load_motion([recordings / f"rover-{city}-{episode}.json.gz"])
    rows = [seq.rows for seq in motion.sequences]
    stream = episode_stream(rows, motion.fields, motion.privileged, SECONDS)
    labels = asked_labels(episode_events(rows, motion.fields, SECONDS)[..., OPENS], stream.valid, stream.stage)
    column = motion.fields.index("crossing_signal")
    signal = np.stack([table[:SECONDS, column] > 0.5 for table in rows], axis=1)
    return Hour(frames=stream.frames, pace=stream.pace, labels=labels, signal=signal, closed=episode_closed(rows, motion.fields, SECONDS))


class Hours:
    def __init__(self, recordings: Path, cities: tuple[str, ...]) -> None:
        self.recordings, self.cities, self.kept, self.loading = recordings, cities, dict[int, list[Hour]](), 0.0

    def __call__(self, index: int) -> list[Hour]:
        if index not in self.kept:
            began = time.monotonic()
            self.kept = {index: [hour_from(self.recordings, city, EPISODES[index]) for city in self.cities]}
            self.loading += time.monotonic() - began
        return self.kept[index]


def megabytes(count: int) -> float:
    return round(count / 1e6, 1)


def piece_record(version: str, cities: tuple[str, ...], before: list[int], life: Life, taken: float, loading: float, place: Path,
                 device: torch.device) -> dict[str, object]:
    watched = (life.hour - before[0]) * life.config.seconds + life.second - before[1]
    return {"version": version, "cities": list(cities), "from": before, "to": [life.hour, life.second], "watched": watched,
            "frames_seen": life.seen * len(cities), "ms_per_watched_second": round(1000 * taken / max(watched, 1), 1),
            "hour_loading_seconds": round(loading, 1), "max_resident_mb": megabytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "mps_driver_mb": megabytes(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0.0,
            "pool_mb": megabytes(pool_bytes(life.pool)), "state_mb": megabytes((place / "state.pt").stat().st_size), "health": life.health[-1:]}


def run_step(folder: Path, version: str, starts: int, hours_total: int, budget: float, end_second: int = SECONDS) -> dict[str, object]:
    began, device, cities = time.monotonic(), device_now(), CHOOSING[:starts]
    place, hours = folder / "life" / "run" / version, Hours(RECORDINGS, cities)
    config = UNTRAINED if version == "untrained" else VERSIONS[version]
    progress = place / "progress.jsonl"
    before = json.loads(progress.read_text().splitlines()[-1])["to"] if progress.exists() else [0, 0]

    def make() -> Life:
        return create_life(config, list(range(1, starts + 1)), [RATES.get(version, 1e-4)] * starts, hours(0), torch.float32, device)

    life = advance_life(place, make, hours, (hours_total - 1, end_second), budget, torch.float32, device)
    record = piece_record(version, cities, before, life, time.monotonic() - began, hours.loading, place, device)
    place.mkdir(parents=True, exist_ok=True)
    with progress.open("a") as out:
        out.write(json.dumps(record) + "\n")
    return record


def score_step(folder: Path, starts: int, scored: tuple[int, ...]) -> dict[str, object]:
    place, cities = folder / "life" / "run", CHOOSING[:starts]
    forecasts = {}
    for version in (*VERSIONS, "untrained"):
        if (place / version / "state.pt").exists():
            saved = torch.load(place / version / "state.pt", weights_only=True, map_location="cpu")["readouts"]
            forecasts[version] = {key.removeprefix("forecast."): value.numpy() for key, value in saved.items() if key.startswith("forecast.")}
    hours = max(len(next(iter(kept.values()))) for kept in forecasts.values())
    labels = np.stack([np.stack([hour_from(RECORDINGS, city, EPISODES[h]).labels for city in cities]) for h in range(hours)])
    table = asdict(score_table(forecasts, labels, tuple(h for h in scored if h < hours)))
    (place / "scores.json").write_text(json.dumps(table, indent=1))
    return {"choice": table["choice"], "means": {v: {n: s["mean"] for n, s in kept.items()} for v, kept in table["versions"].items()}}


def timed(work: torch.Tensor, device: torch.device, repeats: int) -> float:
    began = time.monotonic()
    for _ in range(repeats):
        work.grad = None
        loss = sigreg_each(work, unit_directions(work.shape[-1], 256, torch.Generator().manual_seed(1)).to(work))
        loss.sum().backward()
    if device.type == "mps":
        torch.mps.synchronize()
    return round(1000 * (time.monotonic() - began) / repeats, 2)


def sigreg_cost_step(starts: int, repeats: int) -> dict[str, object]:
    device, config = device_now(), VERSIONS["B"]
    found: dict[str, object] = {"starts": starts, "device": device.type}
    for size in (32, 6 * VERSIONS["B"].batch, 512):
        latents = torch.randn((starts, size, config.latent), device=device, requires_grad=True)
        timed(latents, device, 3)
        found[f"sigreg_ms_per_second_{size}_latents"] = timed(latents, device, repeats)
    encoder = layers(life_weights(config, list(range(1, starts + 1)), torch.float32, device), "encoder")
    frames = torch.randn((starts, 512, config.context * config.frame), device=device)
    for counting in range(2):
        began = time.monotonic()
        for _ in range(repeats if counting else 3):
            for w, b in encoder:
                w.grad, b.grad = None, None
            sigreg_each(mlp(encoder, frames), unit_directions(config.latent, 256, torch.Generator().manual_seed(1)).to(frames)).sum().backward()
        if device.type == "mps":
            torch.mps.synchronize()
        found["extra_512_present_through_encoder_ms_per_second"] = round(1000 * (time.monotonic() - began) / (repeats if counting else 3), 2)
    return found


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--step", choices=("run", "score", "sigreg-cost"), required=True)
    cli.add_argument("--version", choices=(*VERSIONS, "untrained"), default="A")
    cli.add_argument("--hours", type=int, default=CHOOSING_HOURS)
    cli.add_argument("--end-second", type=int, default=SECONDS)
    cli.add_argument("--starts", type=int, default=len(CHOOSING))
    cli.add_argument("--budget", type=float, default=200.0)
    cli.add_argument("--repeats", type=int, default=30)
    cli.add_argument("--folder", type=Path, default=Path("data/live-03"))
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.step == "run":
        print(json.dumps(run_step(args.folder, args.version, args.starts, args.hours, args.budget, args.end_second)))
        return
    if args.step == "score":
        print(json.dumps(score_step(args.folder, args.starts, CHOOSING_SCORED), indent=1))
        return
    print(json.dumps(sigreg_cost_step(args.starts, args.repeats)))


if __name__ == "__main__":
    main()
