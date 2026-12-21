"""Follow-up color replay using real short words and longer sentences.

English Multilingual Spoken Words Corpus, Mazumder et al. (NeurIPS 2021),
CC BY 4.0. Caption attribution and training partitions in spoken_colors.
This auxiliary readout has no ability to issue orders.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import Tensor

from . import field_vocabulary as mswc
from .endpoint_audio import WORD_TARGETS
from .endpoint_voice import INTENT_TENSOR_SHA256, read
from .recorded_words import digest
from .spoken_colors import Bank, CLASSES, Slot, fit, predict, replay, report
from .world_adapter import fingerprint


def pooled(rows: list[dict], x: Tensor) -> Bank:
    if x.shape != (len(rows), 2048) or not x.isfinite().all():
        raise ValueError("Incomplete pooled speech")
    return Bank(rows, x, torch.empty(0), torch.empty(0, dtype=torch.bool))


def words(folder: Path, entries: list[dict], fold: str) -> Bank:
    """Match the ordered endpoint_audio feature bank before assigning word targets."""
    data = read(folder, "words-" + fold)
    original = torch.tensor([WORD_TARGETS.get(v["word"], 0) for v in entries])
    if (
        not torch.equal(original, data.y)
        or (data.counts != 1).any()
        or (data.lengths > 16000).any()
    ):
        raise ValueError("Word bank and reference metadata differ")
    rows = [
        dict(
            key=r["sha256"],
            speaker=r["speaker"],
            samples=int(n),
            y=CLASSES.index(r["word"]) if r["word"] in CLASSES else 0,
        )
        for r, n in zip(entries, data.lengths, strict=True)
    ]
    ids = sorted(range(len(rows)), key=lambda i: (rows[i]["speaker"], entries[i]["key"]))
    return pooled([rows[i] for i in ids], data.x[ids])


def join(a: Bank, b: Bank) -> Bank:
    return pooled(a.rows + b.rows, torch.cat([a.global_features, b.global_features]))


@torch.no_grad()
def routed(data: Bank, short: Tensor, long: Slot) -> tuple[Tensor, int]:
    """Select by the number of received samples alone, before any feedback."""
    ticks = torch.tensor([r["samples"] for r in data.rows])
    if short.shape != (len(ticks), 7) or not short.isfinite().all() or (ticks <= 0).any():
        raise ValueError("Missing speech predictions or durations")
    longer = torch.where(ticks > 20000)[0]
    scores = short.clone()
    for ids in longer.split(64):
        if len(ids):
            scores[ids] = long(data, ids)
    return scores, len(ticks) - len(longer)


def rejection_margin(dev: Bank, scores: Tensor) -> float:
    """Conservative 99.5th percentile of short development negatives only."""
    if scores.shape != (len(dev.rows), 7) or not scores.isfinite().all():
        raise ValueError("Invalid calibration scores")
    short = torch.tensor([r["samples"] <= 20000 for r in dev.rows])
    negatives = scores[short & (dev.labels == 0)]
    if len(negatives) < 200:
        raise ValueError("Too few short negative examples")
    margin = negatives[:, 1:].amax(1) - negatives[:, 0]
    return max(0.0, float(torch.quantile(margin, 0.995, interpolation="higher")))


def evaluate(data: Bank, logits: Tensor, path: Path) -> dict:
    events = list(replay(data.rows, logits))
    with path.open("x") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")
    over = torch.tensor([e["overlength"] for e in events])
    metrics = {}
    for name in ("fixed", "adaptive"):
        guess = torch.tensor([e[name] for e in events])
        metrics[name] = dict(
            all=report(data.labels, guess), strict=report(data.labels, guess.masked_fill(over, -1))
        )
    return metrics


def run(root: Path, out: Path) -> None:
    torch.set_num_threads(3)
    folder = root / "end-01"
    if (
        digest(folder / "index.json")
        != "b3b574ea0b421e101af1b4067a7a391bbff0170c4d23e833749c6cbcc96ee649"
    ):
        raise ValueError("Expected the archived English feature index")
    files = root / "external/mswc/spoken"
    rows = [r for p in sorted(files.glob("*.json")) for r in json.loads(p.read_bytes())]
    if mswc.provenance(rows) != mswc.SELECTION:
        raise ValueError("Unexpected English corpus")
    # Pin ordering as well as membership before matching positional features.
    if sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != ORDERED:
        raise ValueError("Word order changed")
    recorded = {k: words(folder, v, k) for k, v in mswc.disjoint(rows).items()}
    bank = root / "color-01/bank.pt"
    raw = torch.load(bank, mmap=True, map_location="cpu", weights_only=True)
    captions = {k: Bank(**v) for k, v in raw.items()}
    previous = root / "color-temporal"
    ref = json.loads((previous / "results.json").read_bytes())
    if digest(bank) != ref["features"]:
        raise ValueError("Changed captions")
    keys = torch.load(root / "endpoint-run/projection.pt", weights_only=True, map_location="cpu")[
        "keys"
    ]
    if sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256:
        raise ValueError("Unexpected intent tensor")
    long = Slot(keys, True).eval()
    long.load_state_dict(torch.load(previous / "slot.pt", weights_only=True, map_location="cpu"))
    if fingerprint(long) != ref["model"]:
        raise ValueError("Changed temporal readout")
    out.mkdir(exist_ok=False)
    train, dev = [join(recorded[k], captions[k]) for k in ("train", "dev")]
    short, selected = fit(train, dev, keys, False)
    torch.save(short.state_dict(), out / "short.pt")
    margin = rejection_margin(dev, predict(short, dev))
    scores = {}
    for domain, data in (("words", recorded["test"]), ("captions", captions["test"])):
        all_short = predict(short, data)
        mixed, n = routed(data, all_short, long)
        adjusted = all_short.clone()
        adjusted[:, 0] += margin
        calibrated, _ = routed(data, adjusted, long)
        scores[domain] = dict(
            calibrated=evaluate(data, calibrated, out / (domain + "-calibrated.jsonl")),
            short_examples=n,
            global_only=evaluate(data, all_short, out / (domain + "-global.jsonl")),
            routed=evaluate(data, mixed, out / (domain + "-routed.jsonl")),
        )
    result = dict(
        scores=scores,
        rejection_margin=margin,
        selected=selected,
        short=fingerprint(short),
        long=ref["model"],
        training=len(train.rows),
        development=len(dev.rows),
        independent_test=False,
        deployed=False,
    )
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(dict(selected=selected["epoch"])), flush=True)


ORDERED = "e729155b6846fe7bf0f69e4c572713f4a59056b0f953292fb8f1c7ebd97d43db"
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
