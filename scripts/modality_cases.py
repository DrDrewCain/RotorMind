"""Evaluation only. Run one stress suite and retain a row per trial, including misses."""

import argparse
import json
import random
import tempfile
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Iterator

import torch

from src.continual.sensor_stream import LIMITS, SONAR, WRENCH, Stream
from src.speech.audio import from_pcm
from src.speech.command_encoder import AudioInput, TEMPERATURE, THRESHOLD, prototypes, sample_frames, spectrum
from .match_detail import classifier, read_pair, rim_features
from .panorama_match import backbone, features
from .robot_data import load
from .task_adapter import TaskAdapter, latents
from .train_audio_input import mixed


def audio(root: Path) -> Iterator[dict]:
    index = json.loads((root / "commands/index.json").read_bytes())
    test = [row for row in index if row["split"] == "test"]
    known = {row["speaker"] for row in index if row["split"] != "test"}
    if any(row["speaker"] in known for row in test) or len({r["sha256"] for r in index}) != len(index):
        raise ValueError("Overlapping speech split")
    model = AudioInput()
    model.load_state_dict(torch.load(root / "audio1/input.pt", weights_only=True))
    model.eval()
    identity = json.loads((root / "states.json").read_bytes())
    if identity["manifestHash"] != json.loads((root / "audio1/scores.json").read_bytes())["manifest"]:
        raise ValueError("Wrong intent states")
    states = prototypes(torch.tensor(identity["states"]))
    for i, row in enumerate(test):
        key = row["sha256"]
        if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
            raise ValueError("Invalid recording key")
        raw = (root / "commands" / (key + ".pcm")).read_bytes()
        if sha256(raw).hexdigest() != key:
            raise ValueError("Changed recording")
        wave = torch.from_numpy(from_pcm(raw))
        batch = []
        for j in range(40):
            gen = torch.Generator().manual_seed(34000 + i * 40 + j)
            mix, _ = mixed(wave, (j % 5) * 5 - 5, gen)
            power = spectrum(mix)
            batch.append(power[sample_frames(power)])
        values, _ = model(torch.stack(batch))
        prob, indices = (TEMPERATURE * values @ states.T).softmax(-1).max(-1)
        for j, (p, label) in enumerate(zip(prob.tolist(), indices.tolist(), strict=True)):
            yield dict(
                clip=key,
                snr=(j % 5) * 5 - 5,
                source=row["source"],
                expected=row["label"],
                raw=label,
                predicted=label if p >= THRESHOLD else 0,
                confidence=p,
            )


def vision(root: Path) -> Iterator[dict]:
    info = json.loads((root / "detail/matches.json").read_bytes())
    network, predictor = backbone(root / "encoder")
    model = classifier(35)
    model.load_state_dict(torch.load(root / "detail/detail.pt", weights_only=True))
    model.eval()
    if set(info["cities"]) & {*info["training"], info["validation"]}:
        raise ValueError("Held-out map in training")
    with tempfile.TemporaryDirectory() as folder:
        pooled = Path(folder) / "views.rgb"
        for i, city in enumerate(sorted(info["cities"])):
            if Path(city).name != city:
                raise ValueError("Invalid map name")
            original = read_pair(root / "views" / (city + ".rgb"))
            for j in range(10):
                seed = 57200 + (10 * i + j) * 384
                gen = torch.Generator().manual_seed(seed)
                # Shared optical conditions across the gallery. No per-pose watermarks.
                gain, sigma = (0.65, 0.85, 1.0, 1.1, 1.25)[j % 5], 2 if j < 5 else 9
                noisy = original.float() * gain + torch.randn(original.shape, generator=gen) * sigma
                rgb = noisy.round().clamp(0, 255).byte()
                tiles = rgb.reshape(64, 6, 8, 8, 8, 8, 3).sum((3, 5))
                pooled.write_bytes(((tiles + 32) // 64).byte().numpy().tobytes())
                detail = torch.stack([rim_features(rgb, k) for k in range(6)])
                x = torch.cat((features(network, predictor, pooled), detail), -1)
                scores = model(x).squeeze(-1)
                ranks = (scores >= scores.diagonal(dim1=1, dim2=2).unsqueeze(-1)).sum(2)
                for face, row in enumerate(ranks.tolist()):
                    for pose, rank in enumerate(row):
                        yield dict(city=city, gain=gain, sigma=sigma, face=face, pose=pose, rank=rank)


def sensor(root: Path) -> Iterator[dict]:
    for kind in (SONAR, WRENCH):
        baseline, frames = load(kind, root / "sensors")
        _, lo, hi = LIMITS[kind]
        length = 32 if kind == SONAR else 15
        starts = [
            i for i in range(len(frames) - length + 1) if not any(f.boundary for f in frames[i + 1 : i + length])
        ]
        for i in range(8880):
            gen = random.Random(80240 + i + 8880 * int(kind == WRENCH))
            start = gen.choice(starts)
            sigma = gen.uniform(0.001, 0.05) if kind == SONAR else gen.uniform(0.1, 2.0)
            stream = Stream(baseline)
            loss = {key: 0.0 for key in ("error", "frozen_error", "hold_error")}
            correct = frozen = 0
            for frame in frames[start : start + length]:
                values = tuple(min(hi, max(lo, value + gen.gauss(0, sigma))) for value in frame.values)
                result = stream.ingest(replace(frame, values=values))
                if kind == SONAR:
                    correct += int(result["predicted_action"] == frame.action)
                    frozen += int(result["frozen_action"] == frame.action)
                for key in loss:
                    loss[key] += result.get(key, 0.0)
            yield dict(
                source=kind,
                start=frames[start].seq,
                sigma=sigma,
                frames=length,
                correct=correct if kind == SONAR else None,
                frozen=frozen if kind == SONAR else None,
                **{key: value / (length - 1) for key, value in loss.items()},
            )


def task(root: Path) -> Iterator[dict]:
    folder = root / "task-demo"
    info = json.loads((folder / "task.json").read_bytes())
    if sha256((folder / "task.pt").read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Incorrect adapter")
    state = torch.load(folder / "task.pt", weights_only=True)
    adapter = TaskAdapter(state["keys"], state["centre"], info["rank"])
    adapter.load_state_dict(state)
    adapter.eval()
    patterns = {
        "charge": (
            "charge",
            "recharge",
            "battery",
            "top up",
            "refill battery",
            "head to a charger",
            "dock for power",
        ),
        "inspect": (
            "inspect",
            "survey",
            "monitor",
            "check this area",
            "look around",
            "scan the zone",
            "examine the roof",
        ),
        "return": ("return", "fly home", "come home", "go back", "return to base", "head home"),
    }
    rows = [
        {"input": f"D{n} {text}", "label": label, "paraphrase": j >= 3}
        for n in range(101, 201)
        for label, phrases in patterns.items()
        for j, text in enumerate(phrases)
    ]
    x, digest = latents(root / "core", rows, [], False)
    if digest != info["manifest"]:
        raise ValueError("Model and adapter do not match")
    for row, idx in zip(rows, adapter(x).argmax(1).tolist(), strict=True):
        yield {**row, "predicted": info["labels"][idx]}


SUITES = {
    "audio": (34000, 23200, audio),
    "vision": (57200, 23040, vision),
    "sensor": (80240, 17760, sensor),
    "task": (98000, 2000, task),
}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    offset, expected, runner = SUITES[args.suite]
    count = 0
    with args.output.open("x", encoding="utf8") as output:
        for row in runner(args.root):
            output.write(json.dumps(dict(case=offset + count, mode=args.suite, **row), allow_nan=False) + "\n")
            count += 1
    if count != expected:
        raise ValueError(f"Expected {expected}, found {count}")
    print(args.suite, count)


if __name__ == "__main__":
    main()
