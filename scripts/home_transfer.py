"""Research-only 'back home' expert using recorded FELICE commands.

Source: MIVIA FELICE v2, Zenodo 14771083 (CC BY 4.0). Use original English
training WAV files only. Hold out all StudentiUnisa recordings together.
The factory test, whose command IDs differ, is a separate evaluation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator
from zipfile import ZipFile

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.speech.audio import pcm_bytes
from src.speech.command_encoder import MAX_SAMPLES, THRESHOLD, sample_frames, spectrum
from .industrial_voice import decode, observations
from .recorded_words import digest
from .stop_expert import network, normalize

# Ordered training member names, bytes (SHA-256) and labels, before deduplication.
INDEX = "513a8a3758c9ac5f0b326ff36cf021a562b108536a0ce8a1c2488304aea03e29"
PREFIX = "speech_command_dataset_without_synth/training/commands/"
RETURN = 6
Record = tuple[str, str, int, Tensor]
Batch = tuple[Tensor, Tensor, Tensor]


def members(path: Path) -> Iterator[tuple[str, bytes]]:
    if path.is_dir():
        # Allow a verified local subset rather than requiring the entire 7.8 GB archive.
        for item in json.loads((path / "source.json").read_bytes()):
            name = item["sha256"]
            if not isinstance(name, str) or len(name) != 64 or set(name) - set("0123456789abcdef"):
                raise ValueError("Invalid clip digest")
            yield item["source"], (path / "audio" / (name + ".wav")).read_bytes()
        return
    with ZipFile(path) as z:
        for member in z.infolist():
            name = member.filename
            if (
                name.startswith(PREFIX)
                and "/eng/" in name
                and name.endswith(".wav")
                and "_snr" not in name
            ):
                if member.file_size > 4_000_000:
                    raise ValueError("Unexpected recording size")
                yield name, z.read(member)


def recordings(path: Path, held: set[str]) -> list[Record]:
    h = sha256()
    rows = []
    for name, blob in members(path):
        speaker, language, file = name.removeprefix(PREFIX).split("/")
        label = int(file.removeprefix("eng_").removesuffix(".wav"))
        if not name.startswith(PREFIX) or language != "eng" or not 0 <= label <= 10:
            raise ValueError("Unknown MIVIA training clip")
        h.update(f"{name} {sha256(blob).hexdigest()} {label}\n".encode())
        audio = decode(blob)
        key = sha256(pcm_bytes(audio.numpy())).hexdigest()
        if key in held:
            raise ValueError("Audio also appears in an evaluation bank")
        rows.append((key, speaker.split("from")[0], label, audio))
    if len(rows) != 2337 or h.hexdigest() != INDEX:
        raise ValueError("Missing or changed MIVIA recordings")
    return rows


def partition(rows: list[Record]) -> dict[str, list[Record]]:
    # If two participant IDs point to the same recording, move the whole
    # connected group to the same side. Never divide the university cohort.
    grouped: dict[str, list[Record]] = defaultdict(list)
    for row in rows:
        grouped[row[0]].append(row)
    dev = {
        sp
        for _, sp, _, _ in rows
        if int(sha256(sp.encode()).hexdigest(), 16) % 5 == 0
        and not sp.startswith(("StudentiUnisa", "CRF_"))
    }
    while True:
        linked = {
            sp
            for group in grouped.values()
            if any(r[1] in dev for r in group)
            for _, sp, _, _ in group
        }
        if not linked - dev:
            break
        dev.update(linked)
    folds: dict[str, list[Record]] = dict(train=[], dev=[], exam=[])
    for group in grouped.values():
        if len({t[2] for t in group}) != 1:
            raise ValueError("Conflicting labels for one recording")
        if any(t[1].startswith("CRF_") for t in group):
            continue
        exam = {t[1].startswith("StudentiUnisa") for t in group}
        if len(exam) != 1:
            raise ValueError("University test recording also in development")
        record = group[0]
        fold = "exam" if True in exam else "dev" if record[1] in dev else "train"
        folds[fold].append(record)
    return folds


def batch(rows: list[Record], *, training: bool = False) -> Batch:
    xs, labels, valid = [], [], []
    for _, _, label, signal in rows:
        fits = len(signal) <= MAX_SAMPLES
        if not fits and training:
            continue
        # Out-of-window probes are failures. Retain them in the denominator.
        p = spectrum(signal[:MAX_SAMPLES])
        xs.append(p[sample_frames(p)])
        labels.append(label)
        valid.append(fits)
    return torch.stack(xs), torch.tensor(labels), torch.tensor(valid)


def metrics(p: Tensor, y: Tensor, valid: Tensor) -> dict:
    if (
        p.ndim != 1
        or p.shape != y.shape
        or valid.shape != y.shape
        or valid.dtype != torch.bool
        or not p.isfinite().all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Invalid home probabilities or validity flags")
    pos = y == RETURN
    if pos.all() or not pos.any():
        raise ValueError("Both groups are required")
    hit = p >= THRESHOLD
    home = [int((pos & hit & valid).sum()), int(pos.sum())]
    rejected = [int((~pos & ~hit & valid).sum()), int((~pos).sum())]
    recall = home[0] / home[1]
    rejection = rejected[0] / rejected[1]
    return dict(
        home=home,
        rejected=rejected,
        recall=recall,
        rejection=rejection,
        outside=int((~valid).sum()),
        false_home=int((~pos & hit & valid).sum()),
        passed=home[1] >= 100 and recall >= 0.9 and rejection >= 0.99,
    )


@torch.no_grad()
def evaluate(net: nn.Module, data: Batch) -> dict:
    x, y, valid = data
    net.eval()
    prob = torch.cat([net(normalize(t)).softmax(1)[:, RETURN] for t in x.split(64)])
    return metrics(prob, y, valid)


def fit(parent: Path, train: Batch, dev: Batch, out: Path, epochs: int) -> nn.Module:
    x, y, valid = train
    if not valid.all() or epochs < 1 or set(y.tolist()) != set(range(11)):
        raise ValueError("Expected complete human training commands")
    net = network()
    net.load_state_dict(torch.load(parent, weights_only=True, map_location="cpu")["model"])
    net[-1] = nn.Linear(320, 11)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0008)
    weight = torch.bincount(y).float().rsqrt()
    weight[RETURN] *= 2
    print(json.dumps(dict(epoch=0, train=len(x), validation=len(dev[0]))), flush=True)
    best = -1.0
    with (out / "epochs.jsonl").open("x") as log:
        for step in range(1, epochs + 1):
            net.train()
            for ids in torch.randperm(len(x)).split(48):
                loss = F.cross_entropy(net(normalize(x[ids])), y[ids], weight=weight)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
            record = evaluate(net, dev)
            a, b = record["recall"], record["rejection"]
            score = 2 * a * b / max(a + b, 1.0e-9)
            line = json.dumps(dict(**record, epoch=step, epochs=epochs))
            print(line, flush=True)
            print(line, file=log, flush=True)
            if score > best:
                best = score
                torch.save(
                    dict(epoch=step, model=net.state_dict(), index=INDEX, parent=digest(parent)),
                    out / "expert.pt",
                )
    selected = torch.load(out / "expert.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(selected["model"])
    print(json.dumps(dict(selected=selected["epoch"])), flush=True)
    return net.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("recordings", "factory", "parent", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.manual_seed(197)
    torch.set_num_threads(3)
    factory, info = observations(args.factory, set())
    rows = recordings(args.recordings, {s["pcm"] for s in info})
    groups = partition(rows)
    train = batch(groups["train"], training=True)
    dev = batch(groups["dev"])
    args.out.mkdir(exist_ok=False)
    net = fit(args.parent, train, dev, args.out, 24)
    fy = torch.tensor([RETURN if s["home"] else 0 for s in info])
    report = dict(
        scope="isolated return-home detector only",
        threshold=THRESHOLD,
        training_clips=len(train[0]),
        duplicates=len(rows) - len({row[0] for row in rows}),
        counts={
            k: dict(
                clips=len(v),
                speaker_ids=len({s[1] for s in v}),
                classes=dict(Counter(s[2] for s in v)),
            )
            for k, v in groups.items()
        },
        dev=evaluate(net, dev),
        university=evaluate(net, batch(groups["exam"])),
        factory=evaluate(net, (factory, fy, torch.ones_like(fy, dtype=torch.bool))),
        full_commands_verified=False,
    )
    with (args.out / "results.json").open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
