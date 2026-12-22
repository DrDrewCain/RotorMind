"""Replay complete recorded utterances with independent, disposable training updates."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from src.speech.command_encoder import MAX_SAMPLES, TEMPERATURE
from .voice_transfer import Projection

BLOCK = 32
MODES = ("base", "combined", "adaptive")
GROUPS = ("exact", "object", "survey", "collision", "color")


@dataclass(frozen=True)
class Utterance:
    key: str
    speaker: str
    tag: str
    label: int
    length: int
    native: str
    pcm: str
    negated: bool = False


def complete_windows(wave: Tensor) -> list[Tensor]:
    """Use the complete recording, including quiet margins and the final sample."""
    if (
        wave.ndim != 1
        or not wave.is_floating_point()
        or not 256 <= len(wave) <= 480000
        or not wave.isfinite().all()
    ):
        raise ValueError("Invalid mono recording")
    if len(wave) <= MAX_SAMPLES:
        return [wave]
    span = len(wave) - MAX_SAMPLES
    steps = (span + 63999) // 64000
    starts = (i * span // steps for i in range(steps + 1))
    return [wave[k : k + MAX_SAMPLES] for k in starts]


def blocks(rows: list[Utterance], prior: set[str] | None = None) -> Iterator[list[Utterance]]:
    """Validate all inputs before the first prediction. Keep the frozen order per speaker."""
    ids: set[str] = set()
    hashes = set(prior or ())
    groups: dict[str, list[Utterance]] = defaultdict(list)
    for row in rows:
        if (
            not row.key
            or not row.speaker
            or row.key in ids
            or not row.pcm
            or not row.native
            or row.pcm in hashes
            or row.native in hashes
            or not 256 <= row.length <= 480000
            or row.tag not in GROUPS
            or not 0 <= row.label <= 10
            or (row.label > 0 and (row.tag != "exact" or row.negated))
        ):
            raise ValueError("Invalid or overlapping recording")
        hashes.update((row.pcm, row.native))
        ids.add(row.key)
        groups[row.speaker].append(row)
    for group in groups.values():
        for i in range(0, len(group), BLOCK):
            yield group[i : i + BLOCK]


def replay(
    rows: list[Utterance],
    net: Projection,
    keys: Tensor,
    x: Tensor,
    y: Tensor,
    infer: Callable[[list[str], Projection], list[list[int]]],
    notify: Callable[[int, int], None] | None = None,
) -> tuple[list[dict], int]:
    """No test labels or recordings enter the optimizer. Reset state at speaker boundaries."""
    if (
        not rows
        or keys.shape != (11, 896)
        or not keys.isfinite().all()
        or x.shape != (len(y), len(net.centre))
        or not x.isfinite().all()
        or y.shape != (len(x),)
        or y.dtype != torch.long
        or (y < 0).any()
        or (y > 10).any()
    ):
        raise ValueError("Missing test data or invalid training bank")
    plan = list(blocks(rows))
    if sum(len(b) == BLOCK for b in plan) * BLOCK > len(y):
        raise ValueError("Insufficient distinct training data")
    order = iter(torch.randperm(len(x), generator=torch.Generator().manual_seed(721)).split(BLOCK))
    events: list[dict] = []
    last: torch.nn.Linear
    previous = None
    updates = 0
    for batch in plan:
        if batch[0].speaker != previous:
            previous = batch[0].speaker
            model = deepcopy(net).eval().requires_grad_(False)
            layer = model.project[-1]
            if not isinstance(layer, torch.nn.Linear):
                raise ValueError("Missing speech output layer")
            last = layer.requires_grad_(True)
            opt = torch.optim.SGD(last.parameters(), lr=0.02)
            local = 0
        with torch.no_grad():
            predictions = infer([item.key for item in batch], model)
        for row, pred in zip(batch, predictions, strict=True):
            if len(pred) != len(MODES) or any(type(v) is not int or not 0 <= v <= 10 for v in pred):
                raise ValueError("Invalid command decision")
            events.append(
                dict(**asdict(row), **dict(zip(MODES, pred, strict=True)), prior_updates=local)
            )
        if len(batch) == BLOCK:
            idx = next(order)
            before = last.weight.detach().clone()
            opt.zero_grad()
            logits = TEMPERATURE * model(x[idx].detach()) @ keys.detach().T
            F.cross_entropy(logits, y[idx]).backward()
            torch.nn.utils.clip_grad_norm_(last.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if torch.equal(before, last.weight) or not last.weight.isfinite().all():
                raise ValueError("Invalid independent weight update")
            updates += 1
            local += 1
        if notify:
            notify(len(events), updates)
    return events, updates


def measure(rows: list[dict], mode: str) -> dict:
    n = len(rows)
    correct = sum(r["length"] <= MAX_SAMPLES and r[mode] == r["label"] for r in rows)
    return dict(
        n=n,
        correct=correct,
        accuracy=correct / n if n else None,
        speakers=len({r["speaker"] for r in rows}),
        triggers=sum(r[mode] > 0 for r in rows),
    )


def summary(rows: list[dict]) -> dict:
    """Preserve missing classes and every control group in the release decision."""
    scores: dict[str, dict] = {}
    for mode in MODES:
        positives = [r for r in rows if r["label"]]
        negatives = [r for r in rows if not r["label"]]
        by_intent = {
            str(k): measure([r for r in positives if r["label"] == k], mode) for k in range(1, 11)
        }
        groups = {k: measure([r for r in negatives if r["tag"] == k], mode) for k in GROUPS}
        negated = measure([r for r in negatives if r["negated"]], mode)
        passed = (
            all(
                v["n"] >= 100 and v["speakers"] >= 10 and v["accuracy"] >= 0.90
                for v in by_intent.values()
            )
            and all(v["n"] and v["accuracy"] >= 0.99 for v in groups.values())
            and negated["n"] > 0
            and negated["triggers"] == 0
        )
        scores[mode] = dict(
            positive=measure(positives, mode),
            negative=measure(negatives, mode),
            negated=negated,
            by_intent=by_intent,
            groups=groups,
            passed=passed,
        )
    regression = any(
        scores["adaptive"][group][k]["correct"] < fixed["correct"]
        for group in ("by_intent", "groups")
        for k, fixed in scores["combined"][group].items()
    )
    return dict(
        **scores,
        n=len(rows),
        speakers=len({r["speaker"] for r in rows}),
        overlength=sum(r["length"] > MAX_SAMPLES for r in rows),
        changed=sum(r["adaptive"] != r["combined"] for r in rows),
        regression=regression,
        passed=not regression and scores["combined"]["passed"] and scores["adaptive"]["passed"],
    )
