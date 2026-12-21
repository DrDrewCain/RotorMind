"""Replay supervised speaker feedback on the public human inspection keyword subset."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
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
    intent,
    measure,
)
from .recorded_words import digest
from .world_adapter import fingerprint

SPEC = POLICY.with_name("speaker-memory-policy.json")


def learn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Predict before feedback. Expand the inverse regularized Gram matrix one clip at a time."""
    if (
        x.ndim != 2
        or not 0 < len(x) <= 600
        or y.shape != (len(x),)
        or not np.issubdtype(y.dtype, np.integer)
        or not np.allclose(np.linalg.norm(x, axis=1), 1)
        or not ((0 <= y) & (y < 11)).all()
    ):
        raise ValueError("Expected unit clip states and bounded feedback")
    n = len(x)
    previous = np.zeros((n, 11))
    inverse = np.zeros((n, n))
    scores = np.zeros_like(previous)
    for i, row in enumerate(x):
        query = np.exp(3 * (x[:i] @ row - 1))
        coeff = inverse[:i, :i] @ query
        scores[i] = coeff @ previous[:i]
        # Only now read the observed intent and incorporate this clip.
        previous[i, y[i]] = 1.0
        residual = 1.1 - query @ coeff
        if residual <= 0:
            raise ValueError("Unstable speaker kernel")
        v = np.append(coeff, -1.0)
        inverse[: i + 1, : i + 1] += np.outer(v, v) / residual
    return scores


@torch.no_grad()
def states(net: NormalizedInput, power: Tensor, keys: Tensor) -> tuple[np.ndarray, Tensor]:
    embeddings = []
    scores = []
    for clip in power.split(64):
        z, gains = net(clip)
        band = contrast(clip)
        level = (1 + (band - band.amax((1, 2), keepdim=True)) / 6).clamp(0, 1)
        temporal = net.temporal((level * gains).transpose(1, 2))
        image = F.avg_pool2d(band[:, None], (4, 4))
        features = torch.cat([F.normalize(t.flatten(1), dim=1) for t in (z, temporal, image)], 1)
        embeddings.append(F.normalize(features.double(), dim=1))
        scores.append(TEMPERATURE * z @ keys.T)
    return torch.cat(embeddings).numpy(), torch.cat(scores)


def classify_session(prior: Tensor, local: np.ndarray, gain: float, fraction: float) -> list[int]:
    return classify(prior * fraction + gain * torch.from_numpy(local))


def run(root: Path, out: Path) -> None:
    source = root / "normalized-01"
    meta = json.loads((source / "results.json").read_bytes())
    path = source / "inspection.pt"
    rows, power = data(root / "external/inspection/mel.zip")
    keys = torch.load(root / "voice-full/projection.pt", map_location="cpu", weights_only=True)[
        "keys"
    ]
    if (
        rows != json.loads((source / "sources.json").read_bytes())
        or digest(path) != meta["model"]
        or digest(source / "events.jsonl") != meta["trace"]
        or digest(POLICY) != meta["policy"]
        or sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256
        or THRESHOLD != 0.8
        or TEMPERATURE != 20
    ):
        raise ValueError("Changed prior or audio set")
    net = NormalizedInput().eval().requires_grad_(False)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if fingerprint(net) != meta["identity"]:
        raise ValueError("Changed acoustic checkpoint")
    out.mkdir(exist_ok=False)

    def sample(speaker: int):
        ids = [i for i, r in enumerate(rows) if r["speaker"] == speaker]
        x, s = states(net, power[ids], keys)
        words = [rows[i]["word"] for i in ids]
        labels = np.array([intent(w) for w in words])
        local = learn(x, labels)
        if not np.array_equal(local, learn(x, labels)):
            raise ValueError("Changed speaker replay")
        return s, local, words, ids

    prior, local, words, _ = sample(5)
    trials = []
    for i, (gain, fraction) in enumerate(product((6, 10, 14, 20), (0.0, 0.15, 0.35)), 1):
        m = measure(words, classify_session(prior, local, gain, fraction))
        trials.append(dict(gain=gain, fraction=fraction, **m))
        report(
            epoch=i,
            epochs=12,
            arm="Speaker memory",
            recall=m["macro"],
            rejection=m["rejection"]["recall"],
            false=m["false_activations"],
        )
    selected = max(
        trials, key=lambda d: (not d["false_activations"], d["macro"], -d["false_activations"])
    )
    plan = dict(prior=meta["identity"], policy=digest(SPEC), selected=selected, development=trials)
    (out / "selection.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
    report(selected=trials.index(selected) + 1)
    reference = [json.loads(r) for r in (source / "events.jsonl").read_bytes().splitlines()]
    by_speaker = {}
    events: list[dict] = []
    for speaker in (6, 7, 8):
        prior, local, words, ids = sample(speaker)
        pred = classify_session(prior, local, selected["gain"], selected["fraction"])
        refs = [r for r in reference if r["speaker"] == speaker]
        if [r["sha"] for r in refs] != [rows[i]["sha"] for i in ids] or classify(prior) != [
            r["fixed"] for r in refs
        ]:
            raise ValueError("Changed clip split, ordering or fixed prediction")
        events.extend(dict(**ref, memory=p) for ref, p in zip(refs, pred, strict=True))
        m = measure(words, pred)
        by_speaker[speaker] = m
        report(speaker=speaker, fixed=meta["by_test_speaker"][str(speaker)]["adaptive"], adaptive=m)
    scores = measure([r["word"] for r in events], [r["memory"] for r in events])
    path = out / "events.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in events))

    def qualifies(a: dict, b: dict) -> bool:
        return bool(
            a["passed"] and b["fixed"]["passed"] and a["correct"] >= b["adaptive"]["correct"]
        )

    passed = qualifies(scores, meta["scores"]) and all(
        qualifies(m, meta["by_test_speaker"][str(k)]) for k, m in by_speaker.items()
    )
    value = dict(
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
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.out)
