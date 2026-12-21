"""Prequential 20 Hz model updates with unchanged one-second decision times."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .arpl_trial import inventory
from .flight_recall import report
from .inertial_replay import audit as audit_eth
from .online_motion import Stream, block
from .px4_trial import audit
from .recorded_eval import TEST
from .recorded_words import digest
from .sequence_flight import Window
from .sequence_trial import predict, metrics
from .swarm_field import restore
from .tilt_flight import regular, prepare
from .tilt_trial import euroc, px4, restore_models, POLICY

RATES = (1, 20)
COUNTS = {"euroc": 448, "px4": 3630, "pi_tcn": 3472, "neurobem": 4128}


def record(history: np.ndarray, reference: list[dict], rate: int) -> list[dict]:
    model = Stream(rate)
    rows = []
    for i, (h, r) in enumerate(zip(history, reference, strict=True)):
        probabilities = model.predict(block(h), np.asarray(r["probabilities"]))
        expected = 1 + (i - 1) * rate if i else 0
        if model.updates != expected:
            raise ValueError("Unexpected update count")
        rows.append(
            {
                **r,
                "tilt": r["adaptive"],
                "adaptive": int(probabilities.argmax()),
                "probabilities": probabilities.tolist(),
                "weights": model.weights.tolist(),
                "completed_updates": model.updates,
            }
        )
    return rows


def live(group: str, rate: int, rows: list[dict]) -> None:
    changes = [r for r in rows if r["now"] != r["actual"]]
    report(
        dataset=f"{group} / {rate} Hz",
        n=len(rows),
        total=COUNTS[group],
        accuracy=sum(r["adaptive"] == r["actual"] for r in rows) / len(rows),
        changed=dict(n=len(changes), correct=sum(r["adaptive"] == r["actual"] for r in changes)),
    )


def score(root: Path, out: Path, group: str, tracks: dict[str, Window]) -> dict:
    trained = root / "tilt-01"
    meta = json.loads((trained / "selection.json").read_bytes())
    net = restore_models(trained, meta)["tilt"]
    base = restore(root)["natural"]
    previous = trained if group in ("px4", "euroc") else root / "arpl-01"
    path = previous / f"{group}-tilt.jsonl"
    before = json.loads((previous / "results.json").read_bytes())["scores"][group]["tilt"]
    if digest(path) != before["trace"]:
        raise ValueError("Comparison changed")
    refs: dict[str, list[dict]] = defaultdict(list)
    for line in path.read_bytes().splitlines():
        ref = json.loads(line)
        refs[ref["file"]].append(ref)
    if refs.keys() != tracks.keys():
        raise ValueError("Recording set changed")
    events: dict[int, list[dict]] = {rate: [] for rate in RATES}
    for i, (name, samples) in enumerate(tracks.items()):
        b = prepare([samples], base)
        if predict(name, b, net, 1) != refs[name] or not torch.equal(
            b.history[1:, -1], b.target[:-1, -1]
        ):
            raise ValueError("Prior, timing or outcome mismatch")
        for rate in RATES:
            rows = record(b.history.numpy(), refs[name], rate)
            if rows != record(b.history.numpy(), refs[name], rate):
                raise ValueError("Non-repeatable learning")
            events[rate].extend(rows)
            if i % 10 == 0 or i + 1 == len(tracks):
                live(group, rate, events[rate])
    result = {}
    for rate, stream in events.items():
        if len(stream) != COUNTS[group]:
            raise ValueError("Incomplete forecast set")
        trace = out / f"{group}-{rate}.jsonl"
        trace.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in stream))
        by_file = {r["file"]: r["completed_updates"] for r in stream}
        result[str(rate)] = dict(
            **metrics(stream),
            trace=digest(trace),
            comparison=digest(path),
            samples_learned=sum(by_file.values()),
        )
    best = result["20"]
    result["passed"] = best["metrics_passed"] and best["adaptive"]["correct"] >= max(
        before["adaptive"]["correct"],
        result["1"]["adaptive"]["correct"],
        249 if group == "euroc" else 0,
    )
    return result


def run(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    audit_eth(root / "euroc", root / "external/eth-imu")
    axis = torch.tensor(json.loads((root / "tilt-01/selection.json").read_bytes())["axis"])
    tracks = {k: regular(a.velocity, a.attitude, axis, 200) for k, a in euroc(root, TEST).items()}
    scores = {"euroc": score(root, out, "euroc", tracks)}
    folder = root / "external/px4forecast"
    scores["px4"] = score(root, out, "px4", px4(folder, audit(folder)["test"]))
    external, sources = inventory(root)
    if sources != json.loads((root / "arpl-01/sources.json").read_bytes()):
        raise ValueError("Different external data")
    for group, subset in external.items():
        scores[group] = score(root, out, group, subset)
    result = dict(
        scores=scores,
        policy=digest(POLICY.with_name("online-motion-policy.json")),
        passed=all(d["passed"] for d in scores.values()),
        independent=False,
        replay_identical=True,
        deployed=False,
    )
    temp = out / "results.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(out / "results.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.out)
