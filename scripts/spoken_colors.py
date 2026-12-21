"""Human color mentions, never drone commands. No controller or actuator imports.

Flickr8k Audio Caption Corpus, Harwath & Glass (ASRU 2015), CC BY-SA 4.0.
https://sls.csail.mit.edu/downloads/flickraudio/
Text captions by Hodosh, Young & Hockenmaier (JAIR 2013).
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.speech.command_encoder import MAX_SAMPLES
from .endpoint_voice import INTENT_TENSOR_SHA256
from .world_adapter import fingerprint
from .recorded_words import digest

CLASSES = ("none", "red", "blue", "green", "yellow", "purple", "orange")
ORDER = ("test", "dev", "train")


def target(text: str) -> int | None:
    words = set(re.findall("[a-z]+", text.lower()))
    hits = [i for i, word in enumerate(CLASSES) if i and word in words]
    if len(hits) > 1:
        return None
    return hits[0] if hits else 0


def group(rows: list[dict], previous: set[str]) -> tuple[dict[str, list[dict]], Counter]:
    """One partition per speaker. Remove cross-partition images and caption matches."""
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated audio id")
    speakers = sorted(
        {r["speaker"] for r in rows},
        key=lambda s: sha256(("flickr-slot-v1:" + s).encode()).digest(),
    )
    part = {
        s: "test" if i < len(speakers) * 4 // 10 else "dev" if i < len(speakers) // 2 else "train"
        for i, s in enumerate(speakers)
    }
    counts = Counter(r["pcm"] for r in rows)
    splits: dict[str, list[dict]] = {k: [] for k in ORDER}
    exclusions: Counter = Counter()
    images: set[str] = set()
    captions: set[str] = set()
    for fold in ORDER:
        for r in sorted(rows, key=lambda q: (q["speaker"], q["key"])):
            if part[r["speaker"]] != fold:
                continue
            if counts[r["pcm"]] > 1 or r["pcm"] in previous:
                exclusions["audio"] += 1
            elif r["image"] in images:
                exclusions["image"] += 1
            elif r["text"] in captions:
                exclusions["text"] += 1
            else:
                splits[fold].append(r)
        images.update(r["image"] for r in splits[fold])
        captions.update(r["text"] for r in splits[fold])
    return splits, exclusions


def report(actual: Tensor, pred: Tensor) -> dict:
    if actual.shape != pred.shape or actual.ndim != 1 or not len(pred):
        raise ValueError("Expected one decision per recording")
    n = torch.bincount(actual, minlength=7)
    hits = torch.bincount(actual[pred == actual], minlength=7)
    if len(n) != 7 or (n == 0).any():
        raise ValueError("Expected every color and negative controls")
    rates = hits.double() / n
    return dict(
        n=len(pred),
        correct=int(hits.sum()),
        accuracy=float(hits.sum()) / len(pred),
        by_color={c: [int(hits[i]), int(n[i])] for i, c in enumerate(CLASSES)},
        macro=float(rates.mean()),
        recall=float(rates[1:].mean()),
        rejection=float(rates[0]),
        meets_thresholds=bool(
            (n[1:] >= 100).all()
            and (rates[1:] >= 0.9).all()
            and rates[0] >= 0.99
            and hits.sum() * 10 >= 9 * len(pred)
        ),
    )


def replay(rows: list[dict], scores: Tensor) -> Iterator[dict]:
    if scores.shape != (len(rows), 7) or not scores.isfinite().all():
        raise ValueError("Invalid slot logits")
    seen: set[str] = set()
    speaker = None
    bias = torch.zeros(7)
    for r, values in zip(rows, scores, strict=True):
        if r["speaker"] != speaker:
            if r["speaker"] in seen:
                raise ValueError("Interleaved speakers")
            speaker = r["speaker"]
            seen.add(speaker)
            bias.zero_()
        logits = values + bias
        event = dict(
            key=r["key"],
            speaker=speaker,
            fixed=int(values.argmax()),
            adaptive=int(logits.argmax()),
            before=bias.tolist(),
        )
        y = r["y"]
        if type(y) is not int or not 0 <= y < 7:
            raise ValueError("Invalid label")
        if r["samples"] > 480000:
            event.update(fixed=-1, adaptive=-1)
        else:
            bias = 0.99 * bias + 0.02 * (F.one_hot(torch.tensor(y), 7) - logits.softmax(0))
        yield dict(**event, actual=y, after=bias.tolist(), overlength=r["samples"] > MAX_SAMPLES)


@dataclass
class Bank:
    rows: list[dict]
    global_features: Tensor
    local: Tensor
    mask: Tensor

    @property
    def labels(self) -> Tensor:
        return torch.tensor([r["y"] for r in self.rows])


class Slot(nn.Module):
    """Learn local evidence relative to the no-color prototype."""

    basis: Tensor

    def __init__(self, keys: Tensor, temporal: bool):
        super().__init__()
        self.register_buffer("basis", keys[5:] - keys[:1])
        self.temporal = temporal
        width = 1024 if temporal else 2048
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(0.1), nn.Linear(width, 96), nn.GELU()
        )
        self.out = nn.Linear(96, 896)

    def forward(self, data: Bank, i: Tensor) -> Tensor:
        if self.temporal:
            row, tick = data.mask[i].nonzero(as_tuple=True)
            x = data.local[i[row], tick].float()
        else:
            x = data.global_features[i]
        # Combine the linear output and fixed prototypes before applying to each frame.
        scores = F.linear(self.net(x), self.basis @ self.out.weight, self.basis @ self.out.bias)
        if self.temporal:
            lengths = data.mask[i].sum(1)
            if (lengths == 0).any():
                raise ValueError("Empty recording")
            scores = torch.segment_reduce(scores, "max", lengths=lengths)
        return F.pad(scores, (1, 0))


@torch.no_grad()
def predict(model: Slot, data: Bank) -> Tensor:
    model.eval()
    return torch.cat([model(data, i) for i in torch.arange(len(data.rows)).split(96)])


def fit(train: Bank, dev: Bank, keys: Tensor, temporal: bool) -> tuple[Slot, dict]:
    torch.manual_seed(241)
    net = Slot(keys, temporal)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    y = train.labels
    weights = torch.bincount(y, minlength=7).float().rsqrt()
    if not weights.isfinite().all():
        raise ValueError("Missing training colors")
    best = -1.0
    print(json.dumps(dict(epoch=0, train=len(y), validation=len(dev.rows))), flush=True)
    for epoch in range(1, 21):
        net.train()
        for i in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            loss = F.cross_entropy(net(train, i), y[i], weight=weights)
            loss.backward()
            opt.step()
        score = report(dev.labels, predict(net, dev).argmax(1))
        print(json.dumps(dict(epoch=epoch, epochs=20, **score)), flush=True)
        if score["macro"] > best:
            best = score["macro"]
            selected = dict(epoch=epoch, **score)
            state = deepcopy(net.state_dict())
    net.load_state_dict(state)
    return net.eval(), selected


def run(bank: Path, parent: Path, out: Path, temporal: bool) -> None:
    torch.set_num_threads(3)
    keys = torch.load(parent, weights_only=True, map_location="cpu")["keys"]
    if (
        keys.shape != (11, 896)
        or sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256
    ):
        raise ValueError("Wrong intent tensor")
    index = json.loads(bank.with_name("index.json").read_bytes())
    if digest(bank) != index["bank"]:
        raise ValueError("Changed color features")
    raw = torch.load(bank, weights_only=True, map_location="cpu", mmap=True)
    groups = {k: Bank(**raw[k]) for k in ORDER}
    for name, part in groups.items():
        n = len(part.rows)
        if (
            n != index["splits"][name]["n"]
            or n != len({r["key"] for r in part.rows})
            or part.global_features.shape != (n, 2048)
            or part.mask.size(0) != n
            or part.local.shape != (*part.mask.shape, 1024)
        ):
            raise ValueError("Unaligned features or duplicate rows")
    for field in ("speaker", "image", "text", "pcm", "key"):
        ids = [{r[field] for r in groups[k].rows} for k in ORDER]
        if sum(map(len, ids)) != len(set.union(*ids)):
            raise ValueError("Shared recording identity")
    out.mkdir(exist_ok=False)
    net, selected = fit(groups["train"], groups["dev"], keys, temporal)
    torch.save(net.state_dict(), out / "slot.pt")
    test = groups["test"]
    logits = predict(net, test)
    events = []
    with (out / "stream.jsonl").open("x") as f:
        for e in replay(test.rows, logits):
            events.append(e)
            f.write(json.dumps(e) + "\n")
    metrics = {}
    for alg in ("fixed", "adaptive"):
        pred = torch.tensor([e[alg] for e in events])
        over = torch.tensor([e["overlength"] for e in events])
        metrics[alg] = dict(
            all=report(test.labels, pred), strict=report(test.labels, pred.masked_fill(over, -1))
        )
    passed = (
        all(s["meets_thresholds"] for item in metrics.values() for s in item.values())
        and metrics["adaptive"]["all"]["correct"] >= metrics["fixed"]["all"]["correct"]
    )
    results = dict(
        temporal=temporal,
        selected=selected,
        model=fingerprint(net),
        features=index["bank"],
        scores=metrics,
        updates=sum(e["fixed"] >= 0 for e in events),
        overlength=int(over.sum()),
        slot_passed=passed,
        command_authority=False,
        full_commands_verified=False,
        deployed=False,
    )
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print(json.dumps(dict(selected=selected["epoch"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "parent", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--temporal", action="store_true")
    args = parser.parse_args()
    run(args.bank, args.parent, args.out, args.temporal)
