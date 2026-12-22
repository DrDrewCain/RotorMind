"""Speaker-held-out transfer of RotorMind AudioInput to inspection spectrograms.

Li et al. (2023), Engineering Applications of Artificial Intelligence 117, 105597.
Source, attribution and prospective thresholds are in inspection-policy.json.
The test consumes images of real speech and never reconstructs a waveform.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.speech.command_encoder import AudioInput, TEMPERATURE, THRESHOLD, WIDTH
from .endpoint_voice import INTENT_TENSOR_SHA256, decide
from .flight_recall import report
from .recorded_words import digest
from .world_adapter import fingerprint

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/inspection-policy.json"
WORDS = "backward birds continue four hover nothing one stop task three two".split()
SEED = 1831


ARMS = ("AudioInput", "normalized", "spectral")


def contrast(power: Tensor) -> Tensor:
    """Remove a constant background in log energy, separately for each example and band."""
    x = power.clamp_min(1.0e-10).log10()
    centered = x - x.mean(1, keepdim=True)
    return (centered / (centered.square().mean(1, keepdim=True) + 0.04).sqrt()).clamp(-3.0, 3.0)


class NormalizedInput(AudioInput):
    def forward(self, power: Tensor) -> tuple[Tensor, Tensor]:
        return super().forward(torch.pow(10.0, contrast(power) - 3.0))


class SpectralInput(nn.Module):
    """Frequency-local control. Align completed clips with the same shared intent keys."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = 1
        for size in [16, 24, 40, 64]:
            layers.extend(
                [
                    nn.Conv2d(
                        channels,
                        size,
                        5 if channels == 1 else 3,
                        stride=2,
                        padding=2 if channels == 1 else 1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(size),
                    nn.SiLU(),
                ]
            )
            channels = size
        self.encoder = nn.Sequential(*layers)
        self.readout = nn.Sequential(nn.Dropout(0.15), nn.Linear(64 * 5, WIDTH))

    def forward(self, power: Tensor) -> tuple[Tensor, Tensor]:
        x = contrast(power)
        z = self.encoder(x[:, None])
        pooled = torch.cat([z.mean(2).flatten(1), z.amax((2, 3))], 1)
        return F.normalize(self.readout(pooled), dim=1), x


Encoder = AudioInput | SpectralInput


def metadata(name: str) -> tuple[int, str]:
    pattern = (
        r"Mel-spectrogram data/(?:Subject 1-5|Subject 6-8/subject ([6-8]))/"
        r"(?:train|test|validation)/([a-z]+)/(?:participant_([1-5])_)?[0-9]+\.jpeg"
    )
    match = re.fullmatch(pattern, name)
    if not match or match[2] not in WORDS or bool(match[1]) == bool(match[3]):
        raise ValueError("Unrecognized keyword or speaker")
    return int(match[1] or match[3]), match[2]


def intent(word: str) -> int:
    if word not in WORDS:
        raise ValueError("Unknown keyword")
    return 1 if word in ("stop", "hover") else 2 if word == "continue" else 0


def read_image(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as photo:
        if photo.size != (432, 288) or photo.mode != "RGB" or photo.format != "JPEG":
            raise ValueError("Changed image format")
        inside = photo.crop((56, 38, 388, 250)).convert("L").resize((128, 64), Image.Resampling.BOX)
        return np.ascontiguousarray(np.asarray(inside)[::-1].T)


def data(path: Path) -> tuple[list[dict], Tensor]:
    if digest(path) != json.loads(POLICY.read_bytes())["archive"]:
        raise ValueError("Unknown inspection data")
    unique: dict[str, tuple[int, str]] = {}
    items = []
    pixels: set[str] = set()
    with ZipFile(path) as source:
        for name in source.namelist():
            if name.endswith("/"):
                continue
            speaker, word = metadata(name)
            raw = source.read(name)
            sha = sha256(raw).hexdigest()
            if sha in unique:
                if unique[sha] != (speaker, word):
                    raise ValueError("Conflicting sample identity")
                continue
            unique[sha] = (speaker, word)
            x = read_image(raw)
            code = sha256(x.tobytes()).hexdigest()
            if code in pixels:
                raise ValueError("Duplicate acoustic feature")
            pixels.add(code)
            items.append((dict(sha=sha, speaker=speaker, word=word, image=code), x))
    if len(items) != 4321:
        raise ValueError("Image count changed")
    items.sort(key=lambda a: (a[0]["speaker"], a[0]["sha"]))
    rows, images = zip(*items, strict=True)
    # Level proxy for this diagnostic only. This is not the microphone spectrum.
    level = torch.from_numpy(np.stack(images)).float() / 255
    power = torch.pow(10.0, 6 * (level - level.amax((1, 2), keepdim=True)))
    return list(rows), power


def measure(words: list[str], pred: list[int]) -> dict:
    truth = [intent(w) for w in words]
    pairs = list(zip(truth, pred, strict=True))

    def recall(mask: list[bool]) -> dict:
        n = sum(mask)
        good = sum(yes and y == p for yes, (y, p) in zip(mask, pairs, strict=True))
        return dict(correct=good, n=n, recall=good / max(1, n))

    groups = [recall([v == i for v in truth]) for i in range(3)]
    keywords = {k: recall([w == k for w in words]) for k in ("stop", "hover", "continue")}
    overall = recall([True] * len(words))
    macro = sum(g["recall"] for g in groups) / 3
    false = sum(p != 0 and y != p for y, p in pairs)
    return dict(
        n=overall["n"],
        correct=overall["correct"],
        accuracy=overall["recall"],
        macro=macro,
        false_activations=false,
        rejection=groups[0],
        keywords=keywords,
        passed=overall["recall"] >= 0.9
        and macro >= 0.9
        and groups[0]["recall"] >= 0.99
        and not false
        and all(v["recall"] >= 0.9 for v in keywords.values()),
    )


def adapt(z: Tensor, logits: Tensor, y: Tensor) -> Tensor:
    if (
        z.shape != (len(y), WIDTH)
        or logits.shape != (len(y), 11)
        or not z.isfinite().all()
        or not logits.isfinite().all()
        or not ((y >= 0) & (y <= 2)).all()
    ):
        raise ValueError("Invalid clip feedback")
    delta = z.new_zeros((11, WIDTH))
    out = []
    for state, prior, label in zip(z, logits, y, strict=True):
        score = prior + (delta @ state).clamp(-2, 2)
        out.append(score)
        err = score.softmax(0)
        err[label] -= 1
        delta.mul_(0.985).add_(err[:, None] * state, alpha=-0.75)
    return torch.stack(out)


def classify(logits: Tensor) -> list[int]:
    return list(decide(logits, torch.ones(len(logits), dtype=torch.long)).tolist())


@torch.no_grad()
def encode(net: Encoder, x: Tensor) -> Tensor:
    return torch.cat([net(b)[0] for b in x.split(64)])


def fit(x: Tensor, rows: list[dict], keys: Tensor, arm: str = "AudioInput") -> tuple[Encoder, int]:
    if len(x) != len(rows) or {r["speaker"] for r in rows} != {1, 2, 3, 4, 5}:
        raise ValueError("Only training and development speakers may enter fitting")
    torch.manual_seed(SEED)
    if arm not in ARMS:
        raise ValueError("Invalid acoustic input")
    net: Encoder = (
        SpectralInput()
        if arm == "spectral"
        else NormalizedInput() if arm == "normalized" else AudioInput()
    )
    aux = nn.Linear(WIDTH, len(WORDS))
    train = torch.tensor([i for i, r in enumerate(rows) if r["speaker"] <= 4])
    dev = torch.tensor([i for i, r in enumerate(rows) if r["speaker"] == 5])
    words = [r["word"] for r in rows]
    y = torch.tensor([intent(w) for w in words])
    labels = torch.tensor([WORDS.index(w) for w in words])
    w = torch.ones(11)
    w[:3] = len(train) / (3 * torch.bincount(y[train]))
    opt = torch.optim.AdamW([*net.parameters(), *aux.parameters()], lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
    best, epoch = -1.0, 0
    report(epoch=0, train=len(train), validation=len(dev), arm=arm, seed=SEED)
    for step in range(1, 31):
        net.train()
        for idx in train[torch.randperm(len(train))].split(64):
            z, _ = net(x[idx])
            scores = TEMPERATURE * z @ keys.T
            loss = F.cross_entropy(scores, y[idx], weight=w) + 0.3 * F.cross_entropy(
                10 * aux(z), labels[idx]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        dev_pred = classify(TEMPERATURE * encode(net.eval(), x[dev]) @ keys.T)
        m = measure([words[i] for i in dev], dev_pred)
        report(
            epoch=step,
            epochs=30,
            arm=arm,
            recall=m["macro"],
            rejection=m["rejection"]["recall"],
            accuracy=m["accuracy"],
            keywords=m["keywords"],
            false=m["false_activations"],
        )
        if m["macro"] > best:
            best, epoch, state = m["macro"], step, deepcopy(net.state_dict())
    net.load_state_dict(state)
    report(selected=epoch)
    return net.eval().requires_grad_(False), epoch


def run(root: Path, out: Path, arm: str = "AudioInput") -> None:
    rows, x = data(root / "external/inspection/mel.zip")
    keys = torch.load(root / "voice-full/projection.pt", map_location="cpu", weights_only=True)[
        "keys"
    ]
    if (
        sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256
        or THRESHOLD != 0.8
        or TEMPERATURE != 20
    ):
        raise ValueError("Changed speech prototypes")
    out.mkdir(exist_ok=False)
    files = out / "sources.json"
    files.write_text(json.dumps(rows))
    development = [i for i, r in enumerate(rows) if r["speaker"] <= 5]
    net, epoch = fit(x[development], [rows[i] for i in development], keys, arm)
    path = out / "inspection.pt"
    torch.save(net.state_dict(), path)
    selection = dict(
        epoch=epoch,
        source=digest(files),
        policy=digest(POLICY),
        model=digest(path),
        identity=fingerprint(net),
        by_speaker=Counter(r["speaker"] for r in rows),
        parameters=sum(p.numel() for p in net.parameters()),
    )
    if arm != "AudioInput":
        selection.update(
            arm=arm, transfer_policy=digest(POLICY.with_name("inspection-transfer-policy.json"))
        )
    (out / "selection.json").write_text(json.dumps(selection))
    events = []
    by_speaker = {}

    def scores(clips: list[dict]) -> dict:
        return {
            k: measure([r["word"] for r in clips], [r[k] for r in clips])
            for k in ("fixed", "adaptive")
        }

    for speaker in (6, 7, 8):
        ids = [i for i, r in enumerate(rows) if r["speaker"] == speaker]
        z = encode(net, x[ids])
        logits = TEMPERATURE * z @ keys.T
        target = torch.tensor([intent(rows[i]["word"]) for i in ids])
        online = adapt(z, logits, target)
        if not torch.equal(online, adapt(z, logits, target)):
            raise ValueError("Replay changed")
        clips = [
            dict(**rows[i], fixed=a, adaptive=b, updates=j)
            for j, (i, a, b) in enumerate(zip(ids, classify(logits), classify(online), strict=True))
        ]
        by_speaker[speaker] = scores(clips)
        events.extend(clips)
        report(speaker=speaker, **by_speaker[speaker])
    trace = out / "events.jsonl"
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    total = scores(events)
    passed = all(
        m["fixed"]["passed"]
        and m["adaptive"]["passed"]
        and m["adaptive"]["correct"] >= m["fixed"]["correct"]
        for m in [total, *by_speaker.values()]
    )
    if fingerprint(net) != selection["identity"]:
        raise ValueError("Replay modified the stored model")
    result = dict(
        **selection,
        by_test_speaker=by_speaker,
        scores=total,
        trace=digest(trace),
        subset_passed=passed,
        full_speech_passed=False,
        waveform=False,
        deployed=False,
    )
    temp = out / "results.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--arm", choices=ARMS, default=ARMS[0])
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.out, args.arm)
