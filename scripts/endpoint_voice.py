"""Research-only four-intent speech transfer, including an unseen assistant stress test."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from typing import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

from src.speech.command_encoder import MAX_SAMPLES, TEMPERATURE, THRESHOLD
from .recorded_words import digest
from .robot_voice_replay import label
from .voice_transfer import ENCODER_PARENT, Projection
from .world_adapter import fingerprint

INTENT_TENSOR_SHA256 = "6c1bcf34e20cc0842d5db3473aa7dc38f39ac0cd0e6732ac211d42ef9a931e60"
TARGETS = ("unknown", "stop", "resume", "home", "survey")
TRAIN = ("robot-train", "home-train", "words-train", "google-train")
DEV = ("robot-dev", "home-dev", "words-dev", "google-validation")
TEST = (
    "robot-test",
    "home-exam",
    "factory",
    "google-test",
    "words-test",
    "assistant-guided",
    "assistant-live",
)


@dataclass
class Bank:
    x: Tensor
    y: Tensor
    counts: Tensor
    lengths: Tensor
    meta: list[dict] | None = None

    def __post_init__(self) -> None:
        if (
            self.x.ndim != 2
            or self.x.size(1) not in (2048, 3072)
            or not self.x.isfinite().all()
            or self.y.ndim != 1
            or not len(self.y)
            or self.y.dtype != torch.long
            or (self.y < 0).any()
            or (self.y >= len(TARGETS)).any()
            or self.counts.shape != self.y.shape
            or self.lengths.shape != self.y.shape
            or self.counts.dtype != torch.long
            or (self.counts < 1).any()
            or self.counts.sum() != len(self.x)
            or (self.lengths < 256).any()
        ):
            raise ValueError("Invalid utterance bank")

    def pooled(self) -> Tensor:
        # A long recording contributes one training example even with overlapping windows.
        if len(self.x) == len(self.y):
            return self.x
        pos = torch.arange(len(self.y)).repeat_interleave(self.counts)
        return (
            self.x.new_zeros(len(self.y), self.x.size(1)).index_add_(0, pos, self.x)
            / self.counts[:, None]
        )


def read(folder: Path, name: str) -> Bank:
    index = json.loads((folder / "index.json").read_bytes())
    path = folder / (name + ".pt")
    if digest(path) != index[name]["sha256"]:
        raise ValueError("Feature bank changed")
    return Bank(**torch.load(path, weights_only=True, map_location="cpu"))


def decide(logits: Tensor, counts: Tensor) -> Tensor:
    if (
        logits.shape != (len(logits), 11)
        or not logits.isfinite().all()
        or counts.ndim != 1
        or counts.dtype != torch.long
        or (counts <= 0).any()
        or counts.sum() != len(logits)
    ):
        raise ValueError("Missing windows or invalid command scores")
    conf, pick = logits.detach().softmax(1).max(1)
    pred = torch.where(conf >= THRESHOLD, pick, 0)
    if len(pred) == len(counts):
        return pred
    idx = counts.cumsum(0) - 1
    group = torch.arange(len(counts)).repeat_interleave(counts)
    disagree = (pred != pred[idx][group]).long()
    return pred[idx].masked_fill_(torch.zeros_like(counts).index_add_(0, group, disagree) > 0, 0)


def metrics(y: Tensor, pred: Tensor) -> dict:
    if y.shape != pred.shape:
        raise ValueError("Expected one prediction per utterance")
    return {
        name: [int(((y == i) & (pred == i)).sum()), int((y == i).sum())]
        for i, name in enumerate(TARGETS)
        if (y == i).any()
    } | dict(errors_accepted=int(((pred > 0) & (pred != y)).sum()))


def evaluate(b: Bank, pred: Tensor) -> dict:
    over = b.lengths > MAX_SAMPLES
    return dict(
        endpoint=metrics(b.y, pred),
        strict=metrics(b.y, pred.masked_fill(over, -1)),
        overlength=int(over.sum()),
        multiple=int((b.counts > 1).sum()),
    )


@torch.no_grad()
def predict(net: Projection, keys: Tensor, b: Bank) -> Tensor:
    net.eval()
    return decide(torch.cat([TEMPERATURE * net(x) @ keys.T for x in b.x.split(256)]), b.counts)


def dev_score(rows: list[dict]) -> tuple[float, float]:
    def ratio(key: str) -> float:
        values = [r[key][0] / r[key][1] for r in rows if key in r]
        if not values:
            raise ValueError("Missing development target")
        return float(mean(values))

    return mean(ratio(k) for k in TARGETS[1:]), ratio("unknown")


def fit(
    folder: Path, keys: Tensor, *, negatives: tuple[Tensor, Tensor] | None = None
) -> tuple[Projection, dict]:
    torch.manual_seed(718)
    train = [read(folder, k) for k in TRAIN]
    dev = [read(folder, k) for k in DEV]
    x = torch.cat([b.pooled() for b in train])
    y = torch.cat([b.y for b in train])
    repeats = torch.tensor([1, 1, 4, 8, 4])[y]
    if negatives is not None:
        extra, priority = negatives
        if (
            extra.ndim != 2
            or extra.shape[1] != x.shape[1]
            or not len(extra)
            or not extra.isfinite().all()
            or priority.dtype != torch.bool
            or priority.shape != (len(extra),)
        ):
            raise ValueError("Invalid additional training requests")
        x = torch.cat([x, extra])
        y = torch.cat([y, y.new_zeros(len(extra))])
        repeats = torch.cat([repeats, 1 + 7 * priority.long()])
    ids = torch.arange(len(y)).repeat_interleave(repeats)
    net = Projection()
    net.fit_statistics(x)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02)
    print(
        json.dumps(dict(epoch=0, train=len(y), validation=sum(len(b.y) for b in dev))), flush=True
    )
    selected: dict = {}
    best = -1.0
    for epoch in range(1, 25):
        net.train()
        for i in ids[torch.randperm(len(ids))].split(128):
            logits = TEMPERATURE * net(x[i]) @ keys.T
            opt.zero_grad()
            F.cross_entropy(logits, y[i]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        scores = [metrics(b.y, predict(net, keys, b)) for b in dev]
        recall, rejection = dev_score(scores)
        row = dict(
            epoch=epoch,
            epochs=24,
            recall=recall,
            rejection=rejection,
            by_source=dict(zip(DEV, scores, strict=True)),
        )
        print(json.dumps(row), flush=True)
        if recall + rejection > best:
            selected, best, state = row, recall + rejection, deepcopy(net.state_dict())
    net.load_state_dict(state)
    return net.eval(), selected


def stream(net: Projection, keys: Tensor, b: Bank, *, home_only: bool = False) -> Iterator[dict]:
    """Emit one score per VoCub clip. Only revealed labels update a disposable last layer."""
    if b.meta is None or len(b.meta) != len(b.y):
        raise ValueError("Incomplete speaker metadata")
    seen = set()
    previous = None
    net.eval()
    for i, (row, x) in enumerate(zip(b.meta, b.x.split(b.counts.tolist()), strict=True)):
        if row["speaker"] != previous:
            previous = row["speaker"]
            if not previous or previous in seen:
                raise ValueError("Invalid speaker order")
            seen.add(previous)
            model = deepcopy(net).requires_grad_(False)
            projection = model.project[-1].requires_grad_(True)
            opt = torch.optim.SGD(projection.parameters(), lr=0.02)
        counts = b.counts[i : i + 1]
        with torch.no_grad():
            fixed = int(decide(TEMPERATURE * net(x) @ keys.T, counts)[0])
        logits = TEMPERATURE * model(x) @ keys.T
        adaptive = int(decide(logits, counts)[0])
        target = label(row["phrase"])
        if home_only and target != 3:
            target = 0
        if target != int(b.y[i]):
            raise ValueError("Transcript mismatch")
        opt.zero_grad()
        F.cross_entropy(logits, b.y[i].expand(len(x))).backward()
        torch.nn.utils.clip_grad_norm_(projection.parameters(), 1.0, error_if_nonfinite=True)
        before = [p.detach().clone() for p in projection.parameters()]
        opt.step()
        changed = any(
            not torch.equal(a, p) for a, p in zip(before, projection.parameters(), strict=True)
        )
        yield dict(key=row["key"], target=target, fixed=fixed, adaptive=adaptive, changed=changed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("banks", "parent", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--media-requests", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    keys = torch.load(args.parent, map_location="cpu", weights_only=True)["keys"]
    if (
        keys.shape != (11, 896)
        or sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256
    ):
        raise ValueError("Expected original RotorMind keys from step 680")
    out = args.output
    out.mkdir(exist_ok=False)
    negatives = None
    if args.media_requests:
        from .media_requests import training_data

        negatives = training_data(args.media_requests)
    net, selected = fit(args.banks, keys, negatives=negatives)
    model_hash = fingerprint(net)
    torch.save(
        dict(model=net.state_dict(), keys=keys, digest=model_hash, selected=selected),
        out / "projection.pt",
    )
    print(json.dumps(dict(selected=selected["epoch"])), flush=True)
    scores = {}
    for name in TEST:
        b = read(args.banks, name)
        pred = predict(net, keys, b)
        scores[name] = evaluate(b, pred)
        if name == "robot-test":
            events = []
            with (out / "replay.jsonl").open("x") as f:
                for event in stream(net, keys, b):
                    f.write(json.dumps(event) + "\n")
                    f.flush()
                    events.append(event)
            if [e["fixed"] for e in events] != pred.tolist() or fingerprint(net) != model_hash:
                raise ValueError("Replay differs from control")
            scores["robot-adaptive"] = evaluate(b, torch.tensor([r["adaptive"] for r in events]))
    result = dict(
        selected=selected,
        scores=scores,
        encoder=ENCODER_PARENT,
        keys=INTENT_TENSOR_SHA256,
        projection=model_hash,
        extra_requests=len(negatives[0]) if negatives is not None else 0,
        extra_digest=digest(args.media_requests) if negatives is not None else None,
        updates=sum(r["changed"] for r in events),
        decisions_changed=sum(r["fixed"] != r["adaptive"] for r in events),
        full_commands_verified=False,
        deployed=False,
    )
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
