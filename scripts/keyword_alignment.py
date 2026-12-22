"""Test timing-tolerant online memory on real inspection keyword spectrograms."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from .endpoint_voice import INTENT_TENSOR_SHA256
from .flight_recall import report
from .inspection_trial import (
    NormalizedInput,
    POLICY,
    TEMPERATURE,
    THRESHOLD,
    classify,
    contrast,
    data,
    encode,
    intent,
    measure,
)
from .recorded_words import digest
from .world_adapter import fingerprint

SPEC = POLICY.with_name("keyword-alignment-policy.json")


def align(clips: Tensor, radius: int) -> Tensor:
    """Pairwise cosine DTW, retaining only adjacent cost rows and the final distance."""
    if (
        clips.ndim != 3
        or not 0 < len(clips) <= 600
        or not 0 <= radius < clips.size(1)
        or not clips.isfinite().all()
    ):
        raise ValueError("Invalid template bank")
    size = clips.size(1)
    x = F.normalize(clips, dim=2).transpose(0, 1).contiguous()
    inf = clips.new_full((len(clips), len(clips)), torch.inf)
    prev = [torch.zeros_like(inf)] + [inf] * size
    for i in range(size):
        row = [inf] * (size + 1)
        for j in range(max(0, i - radius), min(size, i + radius + 1)):
            cost = (1 - x[i] @ x[j].T).clamp_min(0)
            row[j + 1] = cost + torch.minimum(prev[j], torch.minimum(prev[j + 1], row[j]))
        prev = row
    return prev[-1] / size


def online(
    logits: Tensor, distance: Tensor, labels: Tensor, scale: float, reference: float
) -> Tensor:
    """Each row i votes over templates [0,i), plus a single acoustic prior."""
    n = len(labels)
    if (
        not 0 < n <= 600
        or labels.shape != (n,)
        or logits.shape != (n, 11)
        or distance.shape != (n, n)
        or not distance.isfinite().all()
        or not logits.isfinite().all()
        or (distance < 0).any()
        or labels.dtype != torch.long
        or (labels < 0).any()
        or (labels > 2).any()
        or not 0 < scale <= 48
        or not 0 <= reference <= 1
    ):
        raise ValueError("Invalid speaker feedback")
    prior = logits.softmax(1)
    result = torch.empty_like(prior)
    memory = torch.zeros_like(prior)
    for i in range(n):
        scores = scale * (reference - distance[i, :i])
        weights = F.pad(scores, (0, 1)).softmax(0)
        result[i] = weights[-1] * prior[i] + weights[:-1] @ memory[:i]
        memory[i, labels[i]] = 1
    return result


def infer(
    logits: Tensor, distance: Tensor, labels: Tensor, scale: float, reference: float
) -> list[int]:
    return classify(online(logits, distance, labels, scale, reference).clamp_min(1e-30).log())


def run(root: Path, out: Path) -> None:
    base = root / "normalized-01"
    previous = root / "memory-01"
    meta = json.loads((base / "results.json").read_bytes())
    baseline = json.loads((previous / "results.json").read_bytes())
    rows, power = data(root / "external/inspection/mel.zip")
    keys = torch.load(root / "voice-full/projection.pt", map_location="cpu", weights_only=True)[
        "keys"
    ]
    net = NormalizedInput().eval().requires_grad_(False)
    if (
        rows != json.loads((base / "sources.json").read_bytes())
        or digest(base / "inspection.pt") != meta["model"]
        or digest(POLICY) != meta["policy"]
        or meta["identity"] != baseline["prior"]
        or digest(previous / "events.jsonl") != baseline["trace"]
        or sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256
        or TEMPERATURE != 20
        or THRESHOLD != 0.8
    ):
        raise ValueError("Audio reference changed")
    net.load_state_dict(torch.load(base / "inspection.pt", map_location="cpu", weights_only=True))
    if fingerprint(net) != meta["identity"]:
        raise ValueError("Acoustic weights changed")
    out.mkdir(exist_ok=False)

    def session(speaker: int):
        ids = [i for i, r in enumerate(rows) if r["speaker"] == speaker]
        clips = power[ids]
        words = [rows[i]["word"] for i in ids]
        logits = TEMPERATURE * encode(net, clips) @ keys.T
        # The distance matrix is a batch replay optimization. Only the strictly
        # lower triangle may be read by the sequential classifier.
        templates = F.avg_pool2d(contrast(clips)[:, None], (4, 2)).squeeze(1)
        distances = align(templates, 4)
        labels = torch.tensor([intent(w) for w in words])
        return ids, words, logits, distances, labels

    _, words, s, d, y = session(5)
    trials = []
    for i, (scale, ref) in enumerate(product((12, 24, 48), (0.2, 0.4, 0.6, 0.8)), 1):
        m = measure(words, infer(s, d, y, scale, ref))
        trials.append(dict(scale=scale, reference=ref, **m))
        report(
            epoch=i,
            epochs=12,
            arm="Time alignment",
            recall=m["macro"],
            rejection=m["rejection"]["recall"],
            false=m["false_activations"],
        )
    selected = max(
        trials,
        key=lambda m: (
            not m["false_activations"],
            min(k["recall"] for k in m["keywords"].values()),
            m["macro"],
            -m["false_activations"],
        ),
    )
    plan = dict(
        prior=meta["identity"],
        comparison=baseline["trace"],
        policy=digest(SPEC),
        selected=selected,
        development=trials,
    )
    (out / "selection.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
    report(selected=trials.index(selected) + 1)
    refs = list(map(json.loads, (previous / "events.jsonl").read_bytes().splitlines()))
    events: list[dict] = []
    by_speaker = {}
    for speaker in (6, 7, 8):
        ids, words, s, d, y = session(speaker)
        old = [r for r in refs if r["speaker"] == speaker]
        if [r["sha"] for r in old] != [rows[i]["sha"] for i in ids] or classify(s) != [
            r["fixed"] for r in old
        ]:
            raise ValueError("Keyword ordering or prior changed")
        pred = infer(s, d, y, selected["scale"], selected["reference"])
        if pred != infer(s, d, y, selected["scale"], selected["reference"]):
            raise ValueError("Unstable speaker adaptation")
        events.extend(dict(**e, aligned=p) for e, p in zip(old, pred, strict=True))
        m = measure(words, pred)
        by_speaker[speaker] = m
        report(speaker=speaker, fixed=baseline["by_speaker"][str(speaker)], adaptive=m)
    path = out / "events.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    scores = measure([e["word"] for e in events], [e["aligned"] for e in events])

    def gate(m: dict, old: dict, fixed: dict) -> bool:
        return bool(m["passed"] and fixed["passed"] and m["correct"] >= old["correct"])

    passed = gate(scores, baseline["scores"], meta["scores"]["fixed"]) and all(
        gate(m, baseline["by_speaker"][str(k)], meta["by_test_speaker"][str(k)]["fixed"])
        for k, m in by_speaker.items()
    )
    info = dict(
        **plan,
        by_speaker=by_speaker,
        scores=scores,
        trace=digest(path),
        subset_passed=passed,
        independent=False,
        full_speech_passed=False,
        deployed=False,
    )
    tmp = out / "results.tmp"
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False))
    tmp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.out)
