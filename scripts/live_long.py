from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.live_stage_one import device_now
from src.world.live_learner import layers, mlp, sigreg_each
from src.world.jepa import unit_directions
from src.world.live_streams import SECONDS, episode_events, episode_stream
from src.world.long_life import VERSIONS, Hour, create_life, life_weights, load_life, pool_bytes, save_life, watch
from src.world.motion import load_motion

KEPT = ("amsterdam", "bangkok", "barcelona", "berlin", "chicago-downtown", "hong-kong", "las-vegas", "los-angeles", "miami", "new-york", "rome",
        "san-diego", "san-francisco", "san-jose", "seattle", "shanghai", "toronto", "vancouver", "washington")
CHOOSING = KEPT[1::2]
CONFIRMING = KEPT[0::2]
EPISODES = tuple(range(1, 31))
RATES = {"A": 1e-4, "B": 1e-4, "C": 1e-4}
RECORDINGS = Path("data/motion-02")
OPENS = 1


def hour_from(recordings: Path, city: str, episode: int) -> Hour:
    motion = load_motion([recordings / f"rover-{city}-{episode}.json.gz"])
    rows = [seq.rows for seq in motion.sequences]
    stream = episode_stream(rows, motion.fields, motion.privileged, SECONDS)
    return Hour(frames=stream.frames, pace=stream.pace, labels=episode_events(rows, motion.fields, SECONDS)[..., OPENS])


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


def time_step(folder: Path, version: str, starts: int, budget: float, frozen: bool) -> dict[str, object]:
    began = time.monotonic()
    place, cities, device = folder / "life" / "timing" / ("untrained" if frozen else version), CHOOSING[:starts], device_now()
    hours = Hours(RECORDINGS, cities)
    if (place / "state.pt").exists():
        life = load_life(place, hours, torch.float32, device)
    else:
        config = replace(VERSIONS[version], frozen=frozen)
        life = create_life(config, list(range(1, starts + 1)), [RATES[version]] * starts, hours(0), torch.float32, device)
    ready, first = time.monotonic(), life.second
    watch(life, hours(life.hour), SECONDS, budget - (ready - began))
    if device.type == "mps":
        torch.mps.synchronize()
    watched, done = life.second - first, time.monotonic()
    save_life(life, place)
    record = {"version": version, "cities": list(cities), "from": first, "to": life.second, "watched": watched,
              "ms_per_watched_second": round(1000 * (done - ready) / max(watched, 1), 1), "start_seconds": round(ready - began, 1),
              "hour_loading_seconds": round(hours.loading, 1), "save_seconds": round(time.monotonic() - done, 1),
              "max_resident_mb": megabytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
              "mps_driver_mb": megabytes(torch.mps.driver_allocated_memory()) if device.type == "mps" else 0.0,
              "pool_mb": megabytes(pool_bytes(life.pool)), "state_mb": megabytes((place / "state.pt").stat().st_size), "health": life.health[-1:]}
    with (place / "timing.jsonl").open("a") as out:
        out.write(json.dumps(record) + "\n")
    return record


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
    cli.add_argument("--step", choices=("time", "sigreg-cost"), required=True)
    cli.add_argument("--version", choices=tuple(VERSIONS), default="A")
    cli.add_argument("--starts", type=int, default=len(CHOOSING))
    cli.add_argument("--budget", type=float, default=200.0)
    cli.add_argument("--repeats", type=int, default=30)
    cli.add_argument("--folder", type=Path, default=Path("data/live-03"))
    cli.add_argument("--frozen", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.step == "time":
        print(json.dumps(time_step(args.folder, args.version, args.starts, args.budget, args.frozen)))
        return
    print(json.dumps(sigreg_cost_step(args.starts, args.repeats)))


if __name__ == "__main__":
    main()
