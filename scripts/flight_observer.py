"""One observation at a time, without access to an outstanding forecast's label."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import torch
from torch import Tensor
from .flight_dynamics import Dynamics
from .flight_recall import report
from .flight_update import FEATURES, SPEC, Learner, advance, past_outcomes, segments
from .inertial_stream import Windows, collect
from .instrument_motion import encode
from .recorded_words import digest
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint


class Observer:
    """One observer per flight. The caller supplies a regular one-second clock."""

    def __init__(self, net: Dynamics, model: Learner) -> None:
        if net.training or model.training:
            raise ValueError("Set models to evaluation mode")
        self.net = net
        self.model = model
        self.last: int | None = None
        self.updates = 0
        self.weights = torch.zeros(1, FEATURES, 4)
        self.last_observation: Tensor
        self.keys: Tensor
        self.logits: Tensor

    @torch.inference_mode()
    def issue(self, tick: int, history: Tensor, instruments: Tensor) -> dict:
        if type(tick) != int or tick < 0 or (self.last is not None and tick <= self.last):
            raise ValueError("Duplicate or late observation")
        if (
            history.shape != (21, 6)
            or instruments.shape != (20, 12)
            or any(
                x.dtype != torch.float32 or not x.isfinite().all() for x in (history, instruments)
            )
        ):
            raise ValueError("Expected a complete one-second history only")
        feedback = self.last if self.last == tick - 1 else None
        if feedback is not None and not torch.equal(self.last_observation, history[0]):
            raise ValueError("Motion history does not continue prior observation")
        inputs = encode(Windows(history[None], instruments[None], torch.empty(0)), self.net)
        raw = self.model.model(inputs).logits
        keys = self.model.keys(inputs, raw)
        measured = past_outcomes(history[None])
        if feedback is None:
            weights, logits = torch.zeros_like(self.weights), raw
        else:
            weights, logits = advance(self.weights, self.logits, self.keys, measured, raw, keys)
        if not (logits.isfinite().all() and weights.isfinite().all() and keys.isfinite().all()):
            raise ValueError("Non-finite forecast")
        self.updates = self.updates + 1 if feedback is not None else 0
        self.weights, self.keys, self.logits = weights, keys, logits
        self.last = tick
        self.last_observation = history[-1].clone()
        return dict(
            t=tick,
            updates=self.updates,
            feedback=feedback,
            observed=measured[0].tolist(),
            forecast=logits[0].argmax(1).tolist(),
            fixed=raw[0].argmax(1).tolist(),
            weights=sha256(weights.numpy().tobytes()).hexdigest(),
        )


def run(root: Path, folder: Path, out: Path) -> None:
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    net, _ = load_inputs(root)
    locks = json.loads((folder / "checkpoints.json").read_bytes())
    lock = locks["models"]["learned"]
    path = folder / "learned.pt"
    if digest(path) != lock["sha"] or digest(SPEC) != locks["policy"]:
        raise ValueError("Wrong checkpoint")
    model = Learner().eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    streams, audit = collect(root)
    if audit != json.loads((folder / "training.json").read_bytes())["sources"]:
        raise ValueError("Changed data")
    g = streams["euroc"]
    w = g.data
    ranges = list(segments(g.flights))
    if len(ranges) != 4 or len(g.flights) != 448:
        raise ValueError("Wrong validation set")
    observers = {a: Observer(net, model) for a, _ in ranges}
    issued: dict[int, dict] = {}
    correct = 0
    fixed = 0
    total = 0
    updates = 0
    log = out / "journal.jsonl"
    start = time.monotonic()
    with log.open("x") as f:
        for t in range(1 + max(b - a for a, b in ranges)):
            time.sleep(max(0, start + t - time.monotonic()))
            for a, b in ranges:
                i = a + t
                if i > b:
                    continue
                if i == b:
                    # The final measurement settles the pending forecast without another issue.
                    measured = past_outcomes(w.series[i - 1 : i, 20:])[0].tolist()
                    tick: dict = dict(file=g.flights[a], t=t, observed=measured, terminal=True)
                else:
                    before = time.monotonic()
                    tick = observers[a].issue(t, w.series[i, :21], w.sensor[i])
                    tick.update(
                        file=g.flights[a], terminal=False, ms=(time.monotonic() - before) * 1000
                    )
                    issued[i] = tick
                    measured = tick["observed"]
                    updates += int(t > 0)
                if t:
                    previous = issued[i - 1]
                    correct += int(previous["forecast"][-1] == measured[-1])
                    fixed += int(previous["fixed"][-1] == measured[-1])
                    total += 1
                tick["elapsed"] = time.monotonic() - start
                f.write(json.dumps(tick, allow_nan=False) + "\n")
            f.flush()
            report(
                tick=t,
                n=total,
                correct=correct,
                fixed=fixed,
                updates=updates,
                issued=len(issued),
                elapsed=time.monotonic() - start,
            )

    # Open the reference only once every online forecast has been written.
    ref = folder / "evaluation/euroc-learned.jsonl"
    results = json.loads((folder / "evaluation/results.json").read_bytes())
    matched = results["results"]["euroc"]["learned"]
    if digest(ref) != matched["trace"] or results["checkpoints"] != locks:
        raise ValueError("Unverified reference")
    rows = list(map(json.loads, ref.read_bytes().splitlines()))
    for i, r in enumerate(rows):
        item = issued[i]
        if (
            any(item[k] != r[k] for k in ("file", "t", "feedback"))
            or item["fixed"] != r["predictions"]
            or item["forecast"][-1] != r["adaptive"]
            or item["observed"][-1] != r["now"]
            or (item["t"] and item["observed"] != rows[i - 1]["targets"])
        ):
            raise ValueError("Stream and batch outputs differ")
    if (
        len(rows) != len(issued)
        or total != len(rows)
        or correct != matched["adaptive"]["correct"]
        or fixed != matched["fixed"]["correct"]
        or updates != matched["updates"]
        or fingerprint(net) != LATENT
        or fingerprint(model) != lock["hash"]
    ):
        raise ValueError("Incomplete or changed evaluation")
    duration = torch.tensor([r["ms"] for r in issued.values()])
    save(
        out,
        "results",
        dict(
            n=total,
            correct=correct,
            fixed=fixed,
            updates=updates,
            journal=digest(log),
            reference=digest(ref),
            model=lock["hash"],
            seconds=time.monotonic() - start,
            latencyMs=torch.quantile(duration, torch.tensor([0.5, 0.95, 1.0])).tolist(),
            matched=True,
            recorded=True,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "training", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.training, args.out)
