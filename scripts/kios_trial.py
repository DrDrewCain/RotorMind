"""Replay the locked flight-rollout trial on prospectively held-out KIOS data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from .body_attitude import pooled_forecast, report_scores
from .feedback_trial import paired
from .flight_rollout import SPEC as POLICY, Rollout
from .inertial_stream import Stream
from .instrument_motion import Forecast, encode
from .kios_field import SPEC, cohort, independent_pass
from .recorded_words import digest
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .update_trial import Forecasts, checked_forecasts
from .world_adapter import fingerprint


def load_models(training: Path, rotor: Path) -> tuple[dict[str, Forecast], dict]:
    lock = training / "checkpoints.json"
    if digest(lock) != json.loads(SPEC.read_bytes())["lock"]:
        raise ValueError("Unregistered trial")
    locks = json.loads(lock.read_bytes())
    meta = json.loads(POLICY.read_bytes())
    if (
        digest(POLICY) != locks["policy"]
        or digest(training / "training.json") != locks["training"]
        or locks["encoder"] != LATENT
        or meta["latent"] != LATENT
        or set(locks["models"]) != {"control", "rollout"}
    ):
        raise ValueError("Unverified training inputs")
    models: dict[str, Forecast] = {"rotor": Forecast("rotor")}
    for arm in locks["models"]:
        models[arm] = Rollout(supervise=arm == "rollout")
    for arm, model in models.items():
        path = rotor if arm == "rotor" else training / (arm + ".pt")
        sha = meta["rotor"] if arm == "rotor" else locks["models"][arm]["sha"]
        if digest(path) != sha:
            raise ValueError("Changed checkpoint")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval().requires_grad_(False)
        if arm != "rotor" and fingerprint(model) != locks["models"][arm]["hash"]:
            raise ValueError("Incorrect network")
    return models, locks


def run(root: Path, training: Path, rotor: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    protocol = digest(SPEC)
    models, locks = load_models(training, rotor)
    hashes = {k: fingerprint(m) for k, m in models.items()}
    net, _ = load_inputs(root)
    if fingerprint(net) != LATENT:
        raise ValueError("Changed encoder")
    group, audit = cohort(root)
    save(out, "audit", audit)

    @torch.no_grad()
    def predict(stream: Stream) -> Forecasts:
        x = encode(stream.data, net)
        return {k: pooled_forecast(stream, x, m) for k, m in models.items()}

    before, forecasts = checked_forecasts(group, predict)
    if (
        fingerprint(net) != LATENT
        or digest(SPEC) != protocol
        or digest(POLICY) != locks["policy"]
        or any(fingerprint(m) != hashes[k] for k, m in models.items())
    ):
        raise ValueError("Network or protocol changed during evaluation")
    scores, rows = report_scores(group, forecasts, "kios", out, before)
    scores["paired"] = {k: paired(rows[k], rows["rollout"]) for k in ("rotor", "control")}
    flights = {r["file"].split("/")[0] for r in before}
    if flights != set(audit["flights"]):
        raise ValueError("Missing test recordings")
    classes = len({r["actual"] for r in before})
    save(
        out,
        "results",
        dict(
            results=scores,
            checkpoints=locks,
            policy=protocol,
            audit=digest(out / "audit.json"),
            passed=independent_pass(scores, len(flights), classes),
            deployed=False,
            independent=True,
            classes=classes,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "training", "rotor", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.training, args.rotor, args.out)
