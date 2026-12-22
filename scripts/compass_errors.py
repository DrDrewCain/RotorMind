"""After replay, separate missed direction changes from incorrect alternatives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

from .compass_flight import compass_inputs
from .compass_trial import assessment, heads, SPEC
from .envelope_trial import aligned
from .flight_context import update
from .flight_update import past_outcomes, segments, STEPS_PER_CLIP
from .force_trial import initialize
from .recorded_words import digest
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint


def breakdown(logits: Tensor, path: Tensor) -> dict:
    """With hindsight, force only the stay/change bit and preserve all other ranks."""
    if (
        logits.shape != (len(path), 7)
        or not logits.isfinite().all()
        or path.shape != (len(path), 21)
        or path.dtype != torch.long
        or not ((path >= 0) & (path < 7)).all()
    ):
        raise ValueError("Expected aligned direction logits and 20 Hz outcome paths")
    now, actual = path[:, 0], path[:, -1]
    predicted = logits.argmax(1)
    alternative = logits.scatter(1, now[:, None], -torch.inf).argmax(1)
    changed = now != actual
    correct = predicted == actual
    late = (path[:, :11] != actual[:, None]).all(1)

    def group(mask: Tensor) -> dict:
        return dict(
            n=int(mask.sum()),
            correct=int((mask & correct).sum()),
            bestAlternative=int((mask & (alternative == actual)).sum()),
        )

    return dict(
        n=len(path),
        correct=int(correct.sum()),
        falseChange=int((~changed & ~correct).sum()),
        missedChange=int((changed & (predicted == now)).sum()),
        wrongTurn=int((changed & ~correct & (predicted != now)).sum()),
        wrongAlternative=int((changed & (alternative != actual)).sum()),
        perfectSwitch=int((~changed | (alternative == actual)).sum()),
        early=group(changed & ~late),
        late=group(late),
        climbs=group(changed & (actual == 3)),
    )


def delayed(base: Tensor, q: Tensor, k: Tensor, past: Tensor, flights: list[str]) -> Tensor:
    """Reconstruct the prior-error memory, resetting at each gap."""
    predictions = []
    for a, z in segments(flights):
        for i in range(a, z):
            s = slice(max(a, i + 1 - STEPS_PER_CLIP), i + 1)
            predictions.append(
                update(base[None, s], q[None, s], k[None, s], past[None, s], True)[0, -1, -1]
            )
    return torch.stack(predictions)


@torch.inference_mode()
def diagnose(root: Path, out: Path) -> None:
    result_path = out / "results.json"
    result = json.loads(result_path.read_bytes())
    state = result["progress"]
    lock = result["weights"]
    _, encoder = initialize(root)
    if (
        state["stage"] != "Complete"
        or state["n"] != state["total"]
        or lock != json.loads((out / "lock.json").read_bytes())
        or lock["policy"] != digest(SPEC)
        or lock["encoder"] != fingerprint(encoder)
    ):
        raise ValueError("Expected a completed replay and matching weights")
    folder = out / "diagnostic"
    folder.mkdir(exist_ok=True)
    banks = assessment(root, folder)
    if any(digest(folder / (key + ".json")) != v for key, v in result["receipts"].items()):
        raise ValueError("Flight data changed")
    models = heads(root, out, lock)
    groups: dict = {}
    for key, b in banks.items():
        history = b.series[:, :21]
        inputs = compass_inputs(history, encoder)
        past = past_outcomes(history)
        groups[key] = {}
        for name, head in models.items():
            score = state["scores"][key][name]
            rows = aligned(out / name / (key + "-attention.jsonl"), score["trace"])
            base, q, k = head(*inputs)
            forecasts = dict(fixed=base[:, -1], adaptive=delayed(base, q, k, past, b.flights))
            path = directions(b.series[:, 20:, :3].flatten(0, 1)).view(-1, 21)
            if (
                [v["file"] for v in rows] != b.flights
                or [v["now"] for v in rows] != path[:, 0].tolist()
                or [v["actual"] for v in rows] != path[:, -1].tolist()
            ):
                raise ValueError("Unexpected direction history")
            groups[key][name] = {}
            for mode, values in forecasts.items():
                if [v[mode] for v in rows] != values.argmax(1).tolist():
                    raise ValueError("Predictions changed since replay")
                groups[key][name][mode] = breakdown(values, path)
    save(folder, "errors", dict(source=digest(result_path), retrospective=True, groups=groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    diagnose(args.root, args.out)
