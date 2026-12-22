"""Blind evaluation of recorded 'stop' and non-command words, never the full command set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .recorded_words import digest, speaker
from .stop_expert import STOP, WORDS, load, network, normalize


def audit(folder: Path) -> dict:
    seen: set[str] = set()
    voices: set[str] = set()
    counts = {}
    data = json.loads((folder / "source.json").read_bytes())
    for split in ("train", "validation", "test"):
        path = folder / (split + ".json")
        if digest(path) != data["folds"][split]["index"]:
            raise ValueError("Changed index")
        rows = json.loads(path.read_bytes())
        group = set()
        for row in rows:
            key = speaker(row["clip"])
            if key != row["speaker"] or row["word"] != row["clip"].split("/")[0]:
                raise ValueError("Clip metadata mismatch")
            if key in voices or row["sha256"] in seen:
                raise ValueError("Repeated recording or speaker overlap")
            group.add(key)
            seen.add(row["sha256"])
        voices.update(group)
        counts[split] = dict(speakers=len(group), clips=len(rows))
    return counts


def decisions(predicted: Tensor, labels: Tensor) -> dict:
    pos = labels == STOP
    if (
        predicted.dtype != torch.bool
        or predicted.shape != labels.shape
        or pos.all()
        or not pos.any()
    ):
        raise ValueError("Missing decision or positive/negative group")
    tp = int(predicted[pos].sum())
    tn = int((~predicted[~pos]).sum())
    p = int(pos.sum())
    n = int((~pos).sum())
    return dict(
        stop=[tp, p],
        rejection=[tn, n],
        false_alarms=n - tn,
        missed=p - tp,
        subset_pass=(10 * tp >= 9 * p and 100 * tn >= 99 * n),
    )


@torch.no_grad()
def evaluate(folder: Path, checkpoint: Path, root: Path, world: Path, shift: Path) -> dict:
    from .live_world import initialize
    from .world_batches import Inputs
    from src.speech.command_encoder import THRESHOLD

    torch.set_num_threads(2)
    folds = audit(folder)
    record = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if digest(folder / "source.json") != record["source"]:
        raise ValueError("Incompatible source manifest")
    expert = network().eval()
    expert.load_state_dict(record["model"])
    x, y = load(folder, "test")
    candidate = torch.cat([expert(normalize(part)) for part in x.split(128)])
    if not candidate.isfinite().all():
        raise ValueError("Non-finite candidate")
    chosen = candidate.softmax(1)[:, STOP] >= THRESHOLD
    metrics = decisions(chosen, y)
    metrics["all_words_top1"] = [int((candidate.argmax(1) == y).sum()), len(y)]
    metrics["false_stops_by_word"] = {
        word: int(chosen[y == i].sum()) for i, word in enumerate(WORDS) if i != STOP
    }
    print(json.dumps(metrics), flush=True)
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, world, None)
    base = online.model.eval()
    change = torch.load(shift, weights_only=True, map_location="cpu")
    if src.identity["intents"][1].lower() != "stop":
        raise ValueError("Incompatible command mapping")
    outputs = []
    for chunk in x.split(64):
        z = base(dict(speech=chunk, key_shift=change))["speech"]
        if not z.isfinite().all():
            raise ValueError("Non-finite baseline")
        outputs.append(z)
    confidence, index = torch.cat(outputs).softmax(1).max(1)
    picked = torch.where(confidence >= THRESHOLD, index, 0)
    before = decisions(picked == 1, y)
    before["other_command_on_negative"] = int(((picked > 1) & (y != STOP)).sum())
    return dict(
        scope="stop detector only",
        full_commands_verified=False,
        source=source,
        folds=folds,
        epoch=record["epoch"],
        threshold=THRESHOLD,
        min_stop=0.90,
        min_rejection=0.99,
        digest=digest(checkpoint),
        before=before,
        candidate=metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "checkpoint", "root", "world", "shift", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = evaluate(args.folder, args.checkpoint, args.root, args.world, args.shift)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
