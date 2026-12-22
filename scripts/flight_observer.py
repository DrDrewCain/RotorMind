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
from .instrument_motion import Forecast, Signals, encode
from .flight_exposure import SPEC as EXPOSURE
from .flight_balance import Readout, SPEC as BALANCE
from .flight_rollout import Rollout, SPEC as ROLLOUT
from .forecast_pool import Pool
from .maneuver_memory import History, SPEC as RETRIEVAL
from .sequence_flight import context, correct_step
from .recorded_words import digest
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint


class FlightClock:
    """One observer per flight. The caller supplies a regular one-second clock."""

    def __init__(self, net: Dynamics, model: torch.nn.Module) -> None:
        if net.training or model.training:
            raise ValueError("Set models to evaluation mode")
        self.net = net
        self.last: int | None = None
        self.updates = 0
        self.last_observation: Tensor

    def predict(self, inputs: Signals, history: Tensor, measured: Tensor, reset: bool) -> dict:
        raise NotImplementedError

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
        measured = past_outcomes(history[None])
        prediction = self.predict(inputs, history, measured, feedback is None)
        self.updates = self.updates + 1 if feedback is not None else 0
        self.last = tick
        self.last_observation = history[-1].clone()
        return dict(
            t=tick,
            updates=self.updates,
            feedback=feedback,
            observed=measured[0].tolist(),
            **prediction,
        )


class Observer(FlightClock):
    def __init__(self, net: Dynamics, model: Learner) -> None:
        super().__init__(net, model)
        self.model = model
        self.weights = torch.zeros(1, FEATURES, 4)
        self.keys: Tensor
        self.logits: Tensor

    def predict(self, inputs: Signals, history: Tensor, measured: Tensor, reset: bool) -> dict:
        raw = self.model.model(inputs).logits
        keys = self.model.keys(inputs, raw)
        if reset:
            weights, logits = torch.zeros_like(self.weights), raw
        else:
            weights, logits = advance(self.weights, self.logits, self.keys, measured, raw, keys)
        if not (logits.isfinite().all() and weights.isfinite().all() and keys.isfinite().all()):
            raise ValueError("Non-finite forecast")
        self.weights, self.keys, self.logits = weights, keys, logits
        return dict(
            forecast=logits[0].argmax(1).tolist(),
            fixed=raw[0].argmax(1).tolist(),
            weights=sha256(weights.numpy().tobytes()).hexdigest(),
        )


class PoolObserver(FlightClock):
    """One pending gradient, four expert votes and bounded cycle history per flight."""

    def __init__(self, net: Dynamics, model: Forecast) -> None:
        super().__init__(net, model)
        self.model = model
        self.weights: Tensor
        self.features: Tensor
        self.online: Tensor
        self.pool: Pool

    def predict(self, inputs: Signals, history: Tensor, measured: Tensor, reset: bool) -> dict:
        logits = self.model(inputs).logits[0]
        if not logits.isfinite().all():
            raise ValueError("Non-finite forecast")
        logp = logits[-1].log_softmax(0)
        features = context(inputs.now, logp[None], logp.new_zeros((1, 7, 1)))[0]
        if reset:
            self.pool = Pool()
            weights = features.new_zeros(features.size(1))
        else:
            weights = correct_step(self.weights, self.online, self.features, measured[0, -1])
        online = (logp + (features @ weights).clamp(-1.5, 1.5)).softmax(0)
        vote = self.pool.issue(history[:, :3].numpy(), logp.exp().numpy(), online.numpy())
        self.features, self.weights, self.online = features, weights, online
        fixed = logits.argmax(1).tolist()
        return dict(
            fixed=fixed,
            gradient=int(online.argmax()),
            forecast=[*fixed[:3], int(vote.dynamic.argmax())],
            mixture=vote.weights.tolist(),
            weights=sha256(weights.numpy().tobytes()).hexdigest(),
        )


class BalanceObserver(FlightClock):
    def __init__(self, net: Dynamics, model: Forecast, arm: str) -> None:
        super().__init__(net, model)
        self.model = model
        self.index = ("uniform", "balanced").index(arm)
        self.readout = Readout()

    def predict(self, inputs: Signals, history: Tensor, measured: Tensor, reset: bool) -> dict:
        if reset:
            self.readout = Readout()
        logits = self.model(inputs).logits[0]
        tick = 0 if self.readout.last is None else self.readout.last + 1
        pair = self.readout.issue(tick, history.numpy(), logits.softmax(1).numpy())
        fixed = logits.argmax(1).tolist()
        return dict(
            fixed=fixed,
            forecast=[*fixed[:3], pair[self.index]],
            mass=self.readout.mass.tolist(),
            weights=sha256(self.readout.weights[self.index].tobytes()).hexdigest(),
        )


class MemoryObserver(BalanceObserver):
    """Retain completed motion patterns from this continuous flight only."""

    def __init__(self, net: Dynamics, model: Forecast, arm: str) -> None:
        super().__init__(net, model, "balanced")
        self.span = {"short": 20, "long": 360}[arm]
        self.history = History(self.span)

    def predict(self, inputs: Signals, history: Tensor, measured: Tensor, reset: bool) -> dict:
        row = super().predict(inputs, history, measured, reset)
        if reset:
            self.history = History(self.span)
        tick = self.readout.last
        assert tick is not None
        base = row["forecast"][-1]
        choice = self.history.issue(tick, history[:, :3].numpy(), row["fixed"][-1], base)
        return dict(
            baseFixed=row["fixed"],
            baseAdaptive=base,
            fixed=[*row["fixed"][:3], choice.fixed],
            forecast=[*row["forecast"][:3], choice.adaptive],
            weights=sha256(row["weights"].encode() + self.history.counts.tobytes()).hexdigest(),
            mass=row["mass"],
            vote=choice.vote._asdict() if choice.vote else None,
            wins=choice.wins,
            losses=choice.losses,
        )


def run(
    root: Path, folder: Path, out: Path, arm: str = "learned", reference: Path | None = None
) -> None:
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    net, _ = load_inputs(root)
    locks = json.loads((folder / "checkpoints.json").read_bytes())
    memory = arm in ("short", "long")
    balance = memory or arm in ("uniform", "balanced")
    if balance != (reference is not None):
        raise ValueError(
            "Balanced and memory trials require a separate reference, others forbid it"
        )
    checkpoint = "rollout" if balance else arm
    if checkpoint not in ("learned", "control", "focused", "rollout"):
        raise ValueError("Unknown replay")
    spec = SPEC if arm == "learned" else EXPOSURE
    if checkpoint == "rollout" or (arm == "control" and locks["policy"] == digest(ROLLOUT)):
        spec = ROLLOUT
    lock = locks["models"][checkpoint]
    path = folder / (checkpoint + ".pt")
    if (
        digest(path) != lock["sha"]
        or digest(spec) != locks["policy"]
        or digest(folder / "training.json") != locks["training"]
        or locks["encoder"] != LATENT
    ):
        raise ValueError("Wrong checkpoint")
    model: Learner | Forecast
    if spec == ROLLOUT:
        model = Rollout(supervise=checkpoint == "rollout").eval()
    elif arm == "learned":
        model = Learner().eval()
    else:
        model = Forecast("rotor").eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    streams, audit = collect(root)
    if audit != json.loads((folder / "training.json").read_bytes())["sources"]:
        raise ValueError("Changed data")
    g = streams["euroc"]
    w = g.data
    ranges = list(segments(g.flights))
    if len(ranges) != 4 or len(g.flights) != 448:
        raise ValueError("Wrong validation set")
    if fingerprint(model) != lock["hash"]:
        raise ValueError("Changed model")

    def observer() -> FlightClock:
        if isinstance(model, Learner):
            return Observer(net, model)
        if memory:
            return MemoryObserver(net, model, arm)
        if balance:
            return BalanceObserver(net, model, arm)
        return PoolObserver(net, model)

    observers = {a: observer() for a, _ in ranges}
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
    directory = reference if reference is not None else folder / "evaluation"
    ref = directory / ("euroc-" + arm + ".jsonl")
    results = json.loads((directory / "results.json").read_bytes())
    if balance and results["policy"] != digest(RETRIEVAL if memory else BALANCE):
        raise ValueError("Unverified update policy")
    matched = results["results"]["euroc"][arm]
    if digest(ref) != matched["trace"] or results["checkpoints"] != locks:
        raise ValueError("Unverified reference")
    rows = list(map(json.loads, ref.read_bytes().splitlines()))
    original = rows
    if memory:
        base = folder / "evaluation"
        source = base / "euroc-rollout.jsonl"
        meta = json.loads((base / "results.json").read_bytes())
        if (
            meta["checkpoints"] != locks
            or digest(source) != meta["results"]["euroc"]["rollout"]["trace"]
        ):
            raise ValueError("Wrong underlying trajectory forecasts")
        original = list(map(json.loads, source.read_bytes().splitlines()))
    for i, (r, raw) in enumerate(zip(rows, original, strict=True)):
        item = issued[i]
        if (
            any(item[k] != r[k] for k in ("file", "t", "feedback"))
            or ("gradient" in item and item["gradient"] != r["gradient"])
            or item.get("baseFixed", item["fixed"]) != raw["predictions"]
            or item["fixed"][-1] != r["fixed"]
            or (memory and any(item[k] != r[k] for k in ("vote", "wins", "losses")))
            or item["forecast"][-1] != r["adaptive"]
            or item["observed"][-1] != r["now"]
            or (item["t"] and item["observed"] != original[i - 1]["targets"])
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
    parser.add_argument(
        "--arm",
        choices=[
            "learned",
            "control",
            "focused",
            "rollout",
            "uniform",
            "balanced",
            "short",
            "long",
        ],
        default="learned",
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    run(args.root, args.training, args.out, args.arm, args.reference)
