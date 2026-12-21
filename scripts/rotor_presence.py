"""Research probe for speech-sequence recognition under real aircraft noise.

Marzena Mięsikowska, Kielce University of Technology, CC BY 4.0,
https://doi.org/10.5281/zenodo.15190811. One operator across all locations.
The filename labels the recording condition, not a specific word or frame.
This experiment never sends a command or modifies controller weights.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import struct
import zlib

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .endpoint_voice import INTENT_TENSOR_SHA256, decide
from .recorded_words import digest
from .voice_transfer import ENCODER_PARENT, Projection, SpeechFeatures
from .world_adapter import fingerprint
from src.speech.command_encoder import TEMPERATURE

PLAN = "e17e22aae8fafde0cdffa55b33f0b3ed5d3affb6595a8a1378e2812f6ac74aea"
AIRCRAFT = {14: "D14 · S900", 15: "D15 · X6D", 16: "D16 · Y6"}
WIDTH = 2048


RANGE_BANK = "1c5ee5e98a0639b327918d6e31819a620ef0f2294d3ac77d579a07ca86917a60"


def verify_ranges(folder: Path, rows: list[dict]) -> None:
    combined = sha256()
    for row in rows:
        path = folder / str(row["aircraft"]) / (str(row["crc"]) + ".range")
        if path.stat().st_size != 458000:
            raise ValueError("Incomplete audio prefix")
        combined.update(path.read_bytes())
    if combined.hexdigest() != RANGE_BANK:
        raise ValueError("Unexpected microphone prefixes")


def crop(data: bytes, name: str, crc: int) -> tuple[Tensor, float, str]:
    """Verify ZIP header identity, bound inflation, then crop before resampling."""
    from scipy.signal import resample_poly

    if len(data) != 458000 or data[:4] != b"PK\x03\x04":
        raise ValueError("Invalid member prefix")
    length, extra = struct.unpack_from("<HH", data, 26)
    if data[30 : 30 + length] != name.encode() or struct.unpack_from("<I", data, 14)[0] != crc:
        raise ValueError("Wrong ZIP member")
    if struct.unpack_from("<H", data, 8)[0] != 8:
        raise ValueError("Expected raw DEFLATE")
    end = 1024 + 5 * 88200
    raw = zlib.decompressobj(-15).decompress(data[30 + length + extra :], end)
    if (
        len(raw) != end
        or raw[:4] != b"RIFF"
        or raw[8:16] != b"WAVEfmt "
        or raw[1016:1020] != b"data"
        or struct.unpack_from("<HHIIHH", raw, 20) != (1, 1, 44100, 88200, 2, 16)
    ):
        raise ValueError("Expected five seconds of Olympus mono 44.1 kHz PCM")
    pcm = np.frombuffer(raw, dtype="<i2", offset=1024 + 88200)
    x = torch.from_numpy(resample_poly(pcm.astype(np.float32), 160, 441).copy()) / 32768
    key = sha256(x.mul(32768).round().clamp(-32768, 32767).short().numpy().tobytes()).hexdigest()
    x = x - x.mean()
    level = float(x.square().mean().sqrt())
    if len(x) != 64000 or not x.isfinite().all() or level < 1e-7:
        raise ValueError("Invalid microphone audio")
    return x * (0.05 / level), level, key


def inputs(folder: Path, encoder: SpeechFeatures) -> tuple[list[dict], Tensor]:
    plan = folder / "plan.json"
    if digest(plan) != PLAN:
        raise ValueError("Expected the preregistered recording ranges")
    rows = json.loads(plan.read_bytes())
    verify_ranges(folder, rows)
    names: set[str] = set()
    pcm: set[str] = set()
    waves = []
    for row in rows:
        path = folder / str(row["aircraft"]) / (str(row["crc"]) + ".range")
        data = path.read_bytes()
        wave, level, key = crop(data, row["filename"], row["crc"])
        if row["filename"] in names or key in pcm:
            raise ValueError("Duplicate microphone recording")
        names.add(row["filename"])
        pcm.add(key)
        row.update(level=level, key=key, received=sha256(data).hexdigest())
        waves.append(wave)
    blocks = []
    for x in torch.stack(waves).split(24):
        blocks.append(encoder(x, torch.full((len(x),), 64000)))
        print(json.dumps(dict(encoded=sum(map(len, blocks)))), flush=True)
    return rows, torch.cat(blocks)


def counts(target: Tensor, pred: Tensor) -> dict:
    if (
        not len(target)
        or target.ndim != 1
        or target.shape != pred.shape
        or not torch.isin(target, torch.tensor([0, 1])).all()
    ):
        raise ValueError("Expected binary condition labels")
    return {
        k: [int(((target == pred) & mask).sum()), int(mask.sum())]
        for k, mask in [
            ("positive", target == 1),
            ("negative", target == 0),
            ("total", target >= 0),
        ]
    }


def fit(x: Tensor, y: Tensor, dev: Tensor, truth: Tensor) -> tuple[nn.Linear, int]:
    print(json.dumps(dict(epoch=0, train=len(x), validation=len(dev))), flush=True)
    model = nn.Linear(WIDTH, 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
    best = -1.0
    for i in range(1, 41):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(x).flatten(), y.float())
        loss.backward()
        opt.step()
        with torch.no_grad():
            p = model(dev).flatten() >= 0
            recall = float(p[truth == 1].float().mean())
            rejection = float((~p[truth == 0]).float().mean())
        if not np.isfinite(recall + rejection):
            raise ValueError("Both development conditions required")
        print(json.dumps(dict(epoch=i, epochs=40, recall=recall, rejection=rejection)), flush=True)
        if recall + rejection > best:
            best, selected, snapshot = recall + rejection, i, deepcopy(model)
    return snapshot.eval(), selected


def replay(model: nn.Linear, x: Tensor, rows: list[dict]) -> list[dict]:
    if len(x) != len(rows) or not x.isfinite().all():
        raise ValueError("Unaligned or non-finite feature bank")
    events = []
    previous = None
    seen: set[tuple[int, str]] = set()
    for i in range(0, len(rows), 10):
        batch = rows[i : i + 10]
        groups = {(r["aircraft"], r["group"]) for r in batch}
        if len(batch) != 10 or len(groups) != 1 or seen.intersection(groups):
            raise ValueError("Incomplete or repeated microphone position")
        seen.update(groups)
        aircraft = batch[0]["aircraft"]
        if aircraft != previous:
            if previous is not None and aircraft <= previous:
                raise ValueError("Invalid aircraft order")
            current = deepcopy(model)
            previous = aircraft
        inputs = x[i : i + 10]
        before = fingerprint(current)
        logits = current(inputs).flatten()
        fixed = model(inputs).flatten().detach().sigmoid().tolist()
        adaptive = logits.detach().sigmoid().tolist()
        labels = torch.tensor([r["speech"] for r in batch], dtype=torch.float)
        current.zero_grad()
        F.binary_cross_entropy_with_logits(logits, labels).backward()
        with torch.no_grad():
            for p in current.parameters():
                if p.grad is None or not p.grad.isfinite().all():
                    raise ValueError("Invalid adaptation gradient")
                p.add_(p.grad, alpha=-0.0002)
        after = fingerprint(current)
        for r, a, f in zip(batch, adaptive, fixed, strict=True):
            events.append(dict(**r, adaptive=a, fixed=f, before=before, after=after))
    return events


def aggregate(events: list[dict]) -> dict:
    truth = torch.tensor([int(e["speech"]) for e in events])
    return {
        key: counts(truth, torch.tensor([e[key] for e in events]) >= 0.5)
        for key in ("energy", "fixed", "adaptive")
    }


def passed(scores: dict) -> bool:
    for key in ("fixed", "adaptive"):
        for condition, goal in [("positive", 0.90), ("negative", 0.99)]:
            correct, count = scores[key][condition]
            if count < 100 or correct / count < goal:
                return False
    return bool(scores["adaptive"]["total"][0] >= scores["fixed"]["total"][0])


def run(folder: Path, encoder: Path, head: Path, out: Path, device: str) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(2134)
    out.mkdir(exist_ok=False)
    rows, raw = inputs(folder, SpeechFeatures(encoder, device))
    expected = [k for k in (1, 2, 3, 14, 15, 16) for _ in range(36 if k < 10 else 90)]
    if [r["aircraft"] for r in rows] != expected:
        raise ValueError("Unexpected split")
    labels = torch.tensor([int(r["speech"]) for r in rows[:108]])
    level = torch.tensor([r["level"] for r in rows])
    baseline = level[:72].sort().values
    accuracies = ((level[:72, None] >= baseline) == labels[:72, None]).float().mean(0)
    threshold = float(baseline[accuracies.argmax()])
    center = raw[:72].mean(0)
    scale = raw[:72].std(0).clamp(min=0.0001)
    x = ((raw - center) / scale).clamp(-8, 8)
    model, epoch = fit(x[:72], labels[:72], x[72:108], labels[72:])
    original = fingerprint(model)
    print(json.dumps(dict(selected=epoch)), flush=True)
    bundle = torch.load(head, map_location="cpu", weights_only=True)
    projection = Projection()
    projection.load_state_dict(bundle["model"])
    if (
        fingerprint(projection) != bundle["digest"]
        or sha256(bundle["keys"].numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256
    ):
        raise ValueError("Speech checkpoint mismatch")
    with torch.no_grad():
        scores = TEMPERATURE * projection.eval()(raw[108:]) @ bundle["keys"].T
        commands = decide(scores, torch.ones(len(scores), dtype=torch.long))
    for r, cmd in zip(rows[108:], commands.tolist(), strict=True):
        r.update(energy=int(r["level"] >= threshold), command=cmd)
    events = replay(model, x[108:], rows[108:])
    if events != replay(model, x[108:], rows[108:]) or fingerprint(model) != original:
        raise ValueError("Non-repeatable or contaminated replay")
    torch.save(dict(model=model.state_dict(), center=center, scale=scale), out / "detector.pt")
    torch.save(raw, out / "features.pt")
    (out / "sources.json").write_text(json.dumps(rows, indent=2))
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    final = aggregate(events)
    report = dict(
        all=final,
        by_aircraft={
            name: aggregate([e for e in events if e["aircraft"] == k])
            for k, name in AIRCRAFT.items()
        },
        passed=passed(final),
        updates=len(events) // 10,
        encoder=ENCODER_PARENT,
        head=original,
        projection=bundle["digest"],
        plan=PLAN,
        range_sha256=RANGE_BANK,
        selected=epoch,
        energy_threshold=threshold,
        false_commands=sum(not e["speech"] and e["command"] != 0 for e in events),
        changed=sum((e["fixed"] >= 0.5) != (e["adaptive"] >= 0.5) for e in events),
        repeated=True,
        full_commands_verified=False,
        deployed=False,
    )
    (out / "results.tmp").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "results.tmp").replace(out / "results.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "encoder", "head", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    run(**vars(p.parse_args()))
