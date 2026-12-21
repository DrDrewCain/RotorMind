"""Prepare real, out-of-scope assistant requests for local research only.

Bastianelli, Vanzo, Swietojanski & Rieser (2020), SLURP, doi:10.18653/v1/2020.emnlp-main.588.
Original audio doi:10.5281/zenodo.4274930, CC BY-NC 4.0. Use real train only.
Parquet mirror marcel-gohsen/slurp revision 6ee060bbac668abfd2f32d8fefb980d1699c32b5.
One microphone per utterance, endpoint cropping and encoder features. No distribution.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Iterator

import torch
from torch import Tensor

from . import field_vocabulary as mswc
from .endpoint_audio import register, windows
from .robot_voice_replay import existing, read_bank
from .recorded_words import digest
from .voice_experiment import encode, microphone
from .voice_transfer import SpeechFeatures

LABELS = "4a05a3de6c7f028aff298c4a90196e6a3fecd1938d96fb1c125d6fd10d5e301e"
PREVIOUS = "35c3d177f6b5fbc8b6a56d7218080f5332b5cd0c6dde17603b5a3895ac25b42d"
SHARDS = (
    "6c2fd437ec4fefec2701e7058e04075df9f47acf5a445adbab5ff97e60302b18",
    "db8446b0bf0662156f8df50d94a38c1249a915b2f172813692d0e2d7b7433f31",
    "af746779b79f8c3495a715e2afc205c9ee54e20d148f3b920bbba7871a67cae8",
    "9952695d2f85ebd919e69832074f0aac1860432cfa3b012a235627a1c4155783",
    "9b8b16b5e996c68e6e3dd83a1164ac34935754b05aaad1ef573183e579adc3ad",
    "ce2e912ba6af486d8e3c552e149af64efeee9820de44eaa4ff08fbc001f6fc1f",
)
TOKENS = set("pause resume survey fly home parcel red blue orange purple yellow green".split())


@dataclass(frozen=True)
class Request:
    identifier: int
    phrase: str
    priority: bool


def take(name: str) -> str:
    if not re.fullmatch(r"audio--?\d+(-headset)?\.flac", name):
        raise ValueError("Invalid human recording ID")
    return name.replace("-headset", "")


def select(rows: list[dict], excluded: set[str]) -> dict[str, Request]:
    choices: dict[str, tuple[str, Request]] = {}
    unavailable = {take(name) for name in excluded}
    transcripts: dict[str, str] = {}
    for row in rows:
        for item in row["recordings"]:
            group = take(item["file"])
            if transcripts.setdefault(group, row["sentence"]) != row["sentence"]:
                unavailable.add(group)
    for row in rows:
        text = row["sentence"].casefold().strip()
        tokens = text.split()
        if len(tokens) < 2 or "stop" in tokens:
            continue
        if not TOKENS.intersection(tokens) and not (
            row["scenario"] in ("music", "play", "audio") and len(tokens) <= 4
        ):
            continue
        if text == "fly home" or re.fullmatch(r"find the \w+ parcel", text):
            raise ValueError("Cannot supervise a command as an unrelated request")
        request = Request(row["slurp_id"], text, bool({"resume", "pause"}.intersection(tokens)))
        for record in row["recordings"]:
            name = record["file"]
            key = take(name)
            if key in unavailable or record["status"] != "correct":
                continue
            if key in choices and choices[key][1] != request:
                raise ValueError("Conflicting transcripts for one recording")
            if key not in choices or "-headset" in name:
                choices[key] = name, request
    return dict(choices.values())


def utterances(folder: Path, pending: dict[str, Request]) -> Iterator[tuple[Request, bytes]]:
    import pyarrow.parquet as pq

    for i, signature in enumerate(SHARDS):
        path = folder / f"train-{i:05d}-of-00006.parquet"
        if digest(path) != signature:
            raise ValueError("Changed real training shard")
        for batch in pq.ParquetFile(path).iter_batches(256, columns=["id", "transcript", "audio"]):
            audio = batch.column("audio")
            for j, name in enumerate(audio.field("path").to_pylist()):
                if name not in pending:
                    continue
                r = pending.pop(name)
                if (
                    batch.column("id")[j].as_py() != r.identifier
                    or batch.column("transcript")[j].as_py().casefold().strip() != r.phrase
                ):
                    raise ValueError("Recording and annotation disagree")
                yield r, audio.field("bytes")[j].as_py()
        print(json.dumps(dict(shard=i, remaining=len(pending))), flush=True)
    if pending:
        raise ValueError("Unresolved human requests")


def exclusions(root: Path) -> set[str]:
    """Rebuild the exclusion list from the original endpoint audio releases."""
    ext = root / "external"
    known = existing(root)
    _, audio = read_bank(ext / "vocub.tar.gz", known)
    for clip in audio:
        register(clip, known)
    del audio
    files = ext / "mswc/spoken"
    rows = [r for p in sorted(files.glob("*.json")) for r in json.loads(p.read_bytes())]
    if mswc.provenance(rows) != mswc.SELECTION:
        raise ValueError("Changed keyword bank")
    for group in mswc.disjoint(rows).values():
        for r in group:
            key = r["sha256"]
            register(mswc.waveform(files / (key + ".opus"), key), known)
    return known


def prepare(root: Path, output: Path, device: str) -> None:
    import soundfile as sf

    torch.set_num_threads(2)
    ext = root / "external"
    labels, previous = ext / "slurp/train.jsonl", ext / "slurp-samples/index.json"
    if digest(labels) != LABELS or digest(previous) != PREVIOUS:
        raise ValueError("Annotation or previous evaluation set changed")
    old = json.loads(previous.read_bytes())
    prior = {r["digest"] for r in old}
    seen = exclusions(root)
    pending = select([json.loads(l) for l in labels.read_bytes().splitlines()], {r["orig"] for r in old})
    if len(pending) != 2819:
        raise ValueError("Unexpected source coverage")
    encoder = SpeechFeatures(ext / "voice-audit-weights/base.en.pt", device)
    receipt: list[dict] = []
    waves: list[Tensor] = []
    encoded = []
    for record, raw in utterances(ext / "requests-real", pending):
        key = sha256(raw).hexdigest()
        if key in prior:
            raise ValueError("Reused audio")
        prior.add(key)
        data, rate = sf.read(BytesIO(raw), dtype="float32")
        if rate != 16000 or data.ndim != 1:
            raise ValueError("Expected 16 kHz mono")
        wave = torch.from_numpy(data)
        register(wave, seen)
        parts = windows(wave)
        waves.extend(parts)
        receipt.append(dict(sha256=key, annotation=record.identifier, priority=record.priority, count=len(parts)))
        if len(waves) >= 48:
            encoded.append(encode(encoder, microphone(waves)))
            waves = []
    if waves:
        encoded.append(encode(encoder, microphone(waves)))
    with output.open("xb") as f:
        torch.save(dict(rows=receipt, features=torch.cat(encoded), hashes=sorted(seen)), f)
    print(json.dumps(dict(requests=len(receipt), digest=digest(output))))


def training_data(path: Path) -> tuple[Tensor, Tensor]:
    """Average windows within one request before applying any training weights."""
    raw = torch.load(path, weights_only=True, map_location="cpu")
    x, rows = raw["features"], raw["rows"]
    counts = [r["count"] for r in rows]
    if (
        len(rows) != 2819
        or len({r["sha256"] for r in rows}) != len(rows)
        or any(type(c) is not int or c < 1 for c in counts)
        or x.shape != (sum(counts), 2048)
        or not torch.isfinite(x).all()
        or any(type(r["priority"]) is not bool for r in rows)
        or sum(r["priority"] for r in rows) != 220
    ):
        raise ValueError("Incomplete, duplicated or changed requests")
    pooled = torch.stack([p.mean(0) for p in x.split(counts)])
    return pooled, torch.tensor([r["priority"] for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = parser.parse_args()
    prepare(args.root, args.output, args.device)
