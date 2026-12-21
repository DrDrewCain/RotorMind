"""Clock the quarter-second observer against four concurrent recorded streams."""

from __future__ import annotations
import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from torch import Tensor
import torch.nn.functional as F

from .flight_dynamics import Dynamics
from .flight_innovation import DECAY, RATE, SPEC, Filter, dense, features
from .flight_recall import report
from .flight_update import FEATURES, segments
from .inertial_stream import Windows, collect
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint


class Observer:
    """Carry one aircraft's hidden state and the four pending one-second forecasts."""

    def __init__(self, net: Dynamics, model: Filter):
        if net.training or model.training:
            raise ValueError("Observer requires evaluation mode")
        self.net = net
        self.model = model
        self.last: int | None = None
        self.pending: deque[tuple[Tensor, Tensor]] = deque(maxlen=4)
        self.weights = torch.zeros(FEATURES)
        self.updates = 0
        self.history: Tensor
        self.imu: Tensor
        self.state: Tensor
        self.expected: Tensor

    @torch.inference_mode()
    def issue(self, tick: int, h: Tensor, s: Tensor) -> dict:
        if type(tick) != int or tick < 0 or self.last is not None and tick <= self.last:
            raise ValueError("Duplicate or out-of-order tick")
        if (
            h.shape != (21, 6)
            or s.shape != (20, 12)
            or h.dtype != torch.float32
            or s.dtype != torch.float32
        ):
            raise ValueError("One complete second of measurements required")
        continuity = self.last == tick - 1
        if continuity and (
            not torch.equal(self.history[5:], h[:-5]) or not torch.equal(self.imu[5:], s[:-5])
        ):
            raise ValueError("Discontinuous observations")
        data = features(Windows(h[None], s[None], torch.empty(0)), self.net)
        error = data.observed - self.expected if continuity else torch.zeros_like(data.observed)
        x, state = self.model.condition(
            data.signals, error[:, None], self.state if continuity else None
        )
        raw = self.model.model(x).logits
        keys = self.model.keys(x, raw)[0]
        fixed = raw[0, -1]
        observed = directions(h[-1:, :3])[0]
        weights = self.weights if continuity else torch.zeros_like(self.weights)
        feedback = None
        if continuity and len(self.pending) == 4:
            old, previous = self.pending[0]
            delta = F.one_hot(observed, 7) - old.softmax(-1)
            weights = DECAY * weights + RATE * (previous * delta[:, None]).sum(0)
            feedback = tick - 4
        score = fixed + (keys @ weights).clamp(-2, 2)
        if not all(t.isfinite().all() for t in (score, raw, keys, weights, state, data.predicted)):
            raise ValueError("Non-finite prediction")
        if not continuity:
            self.pending.clear()
            self.updates = 0
        self.updates += int(feedback is not None)
        self.pending.append((fixed, keys))
        self.last = tick
        self.weights = weights
        self.state = state
        self.expected = data.predicted
        self.history = h.clone()
        self.imu = s.clone()
        return dict(
            tick=tick,
            updates=self.updates,
            feedback=feedback,
            observed=int(observed),
            forecast=int(score.argmax()),
            fixed=raw[0].argmax(1).tolist(),
            weights=sha256(weights.numpy().tobytes()).hexdigest(),
        )


def run(root: Path, folder: Path, out: Path) -> None:
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    net, _ = load_inputs(root)
    lock = json.loads((folder / "checkpoints.json").read_bytes())
    path = folder / "innovation.pt"
    if (
        digest(path) != lock["models"]["innovation"]["sha"]
        or digest(SPEC) != lock["policy"]
        or digest(folder / "training.json") != lock["training"]
    ):
        raise ValueError("Changed model or policy")
    model = Filter(True).eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    groups, audit = collect(root)
    if audit != json.loads((folder / "training.json").read_bytes())["sources"]:
        raise ValueError("Flight sources changed")
    g = groups["euroc"]
    original = list(segments(g.flights))
    windows, anchors, ranges = dense(g)
    if len(ranges) != 4 or len(anchors) != 448:
        raise ValueError("Changed number of flights or anchors")
    observers = [Observer(net, model) for _ in ranges]
    log = out / "journal.jsonl"
    issued: dict[int, dict] = {}
    elapsed = []
    correct = fixed = total = updates = 0
    start = time.monotonic()
    with log.open("x") as f:
        for t in range(max(b - a for a, b in ranges) + 4):
            time.sleep(max(0, start + t / 4 - time.monotonic()))
            for (a, b), (first, end), observer in zip(ranges, original, observers, strict=True):
                j = first + t // 4
                terminal = a + t == b + 3
                if a + t >= b and not terminal:
                    continue
                if terminal:
                    # Settle the final scored forecast. Never forecast from a partial window.
                    measured = int(directions(g.data.series[end - 1 : end, -1, :3])[0])
                    event: dict = dict(tick=t, observed=measured)
                else:
                    before = time.monotonic()
                    event = observer.issue(t, windows.series[a + t], windows.sensor[a + t])
                    elapsed.append(1000 * (time.monotonic() - before))
                    event["ms"] = elapsed[-1]
                    measured = event["observed"]
                    updates += int(event["feedback"] is not None)
                    if t % 4 == 0:
                        if int(anchors[j]) != a + t:
                            raise ValueError("Changed scoring clock")
                        issued[j] = event
                event.update(
                    file=g.flights[first], elapsed=time.monotonic() - start, terminal=terminal
                )
                if t and t % 4 == 0:
                    prior = issued[j - 1]
                    correct += int(prior["forecast"] == measured)
                    fixed += int(prior["fixed"][-1] == measured)
                    total += 1
                f.write(json.dumps(event, allow_nan=False) + "\n")
            f.flush()
            if t % 4 == 0:
                report(
                    tick=t,
                    n=total,
                    correct=correct,
                    fixed=fixed,
                    updates=updates,
                    issued=len(issued),
                    elapsed=time.monotonic() - start,
                )

    # Open the historical replay only after committing the real-time decisions.
    path = folder / "evaluation/euroc-innovation.jsonl"
    ref = json.loads((folder / "evaluation/progress.json").read_bytes())["euroc"]
    m = ref["innovation"]
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    if digest(path) != m["trace"] or len(rows) != len(issued) or len(rows) != total:
        raise ValueError("Incomplete or changed replay")
    for i, r in enumerate(rows):
        e = issued[i]
        if (e["file"], e["tick"], e["observed"], e["fixed"], e["forecast"]) != (
            r["file"],
            4 * r["t"],
            r["now"],
            r["predictions"],
            r["adaptive"],
        ):
            raise ValueError("Online prediction differs from batch")
    if (
        len(elapsed) != ref["ticks"]
        or updates != ref["corrections"]
        or correct != m["adaptive"]["correct"]
        or fixed != m["fixed"]["correct"]
        or fingerprint(model) != lock["models"]["innovation"]["hash"]
        or fingerprint(net) != LATENT
    ):
        raise ValueError("Aggregate or network mismatch")
    latency = torch.quantile(torch.tensor(elapsed), torch.tensor([0.5, 0.95, 1.0])).tolist()
    save(
        out,
        "results",
        dict(
            n=total,
            fixed=fixed,
            correct=correct,
            ticks=len(elapsed),
            updates=updates,
            reference=digest(path),
            journal=digest(log),
            latencyMs=latency,
            seconds=time.monotonic() - start,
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
