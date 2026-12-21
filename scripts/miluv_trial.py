"""Verify route-free transfer to untouched MILUV flights without training."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from torch import Tensor
from .body_attitude import pooled_forecast, report_scores
from .dynamics_trial import Dynamics
from .feedback_trial import paired
from .inertial_stream import Stream, Windows
from .instrument_motion import Forecast, encode
from .instrument_trial import clock
from .miluv_field import SPEC, cohort
from .recorded_words import digest
from .scene_memory import FEATURES
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint


def passes(spec: dict, results: dict, support: dict) -> bool:
    if any(support[k] < v for k, v in spec["minimum"].items()):
        return False
    score = results["all"]["primary"]
    for mode in ("fixed", "adaptive"):
        s = score[mode]
        changes = s["changed"]
        if not changes["n"] or not s["climbs"]:
            return False
        values = [
            s["accuracy"],
            s["macroRecall"],
            changes["correct"] / changes["n"],
            s["climbsCorrect"] / s["climbs"],
            score["intervals"][mode][0],
        ]
        values.extend(results[k]["primary"][mode]["accuracy"] for k in spec["groups"])
        controls = [results["all"][k][mode]["correct"] for k in spec["models"] if k != "primary"]
        if min(values) < spec["threshold"] or s["correct"] < max(s["steady"]["n"], *controls):
            return False
    return True


@torch.no_grad()
def predict(
    group: Stream, net: Dynamics, model: Forecast, primary: bool
) -> tuple[Tensor, Tensor, Tensor]:
    x = encode(group.data, net)
    if primary:
        # This arm was trained with the spatial channels held at zero.
        x = x._replace(motion=torch.nn.functional.pad(x.motion, (0, 2 * FEATURES)))
    return pooled_forecast(group, x, model)


def evaluate(
    g: Stream, net: Dynamics, models: dict[str, Forecast], spec: dict, key: str, out: Path
) -> tuple[dict, dict]:
    before = clock(g)
    w = g.data
    stripped = Stream(Windows(w.series[:, :21], w.sensor, torch.empty(0)), g.flights)
    cut = max(1, len(g.flights) // 2)
    prefix = Stream(Windows(*(x[:cut] for x in stripped.data)), g.flights[:cut])
    forecasts = {}
    for arm, model in models.items():
        full = predict(g, net, model, arm == "primary")
        for check in (stripped, prefix):
            trial = predict(check, net, model, arm == "primary")
            if any(not torch.equal(a[: len(b)], b) for a, b in zip(full, trial, strict=True)):
                raise ValueError("Future measurements changed a decision")
        if fingerprint(model) != spec["models"][arm]["hash"]:
            raise ValueError("Changed model")
        forecasts[arm] = full
    results, traces = report_scores(g, forecasts, key, out, before)
    results["paired"] = {k: paired(traces[k], traces["primary"]) for k in models if k != "primary"}
    return results, traces


def run(root: Path, reference: Path, scene: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    policy = digest(SPEC)
    spec = json.loads(SPEC.read_bytes())
    net, _ = load_inputs(root)
    models = {}
    for arm, lock in spec["models"].items():
        primary = arm == "primary"
        path = scene / "control.pt" if primary else reference / (arm + ".pt")
        if digest(path) != lock["sha"]:
            raise ValueError("Unexpected checkpoint")
        model = Forecast("rotor" if primary else arm, 50 + 2 * FEATURES if primary else 50)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[arm] = model.eval().requires_grad_(False)
    groups, audit = cohort(root)
    save(out, "audit", audit)
    results = {}
    index: dict[tuple[str, str, int], dict] = {}
    for name, g in groups.items():
        results[name], traces = evaluate(g, net, models, spec, name, out)
        for arm, rows in traces.items():
            for r in rows:
                k = arm, r["file"], r["t"]
                if name == "all":
                    if r != index.pop(k):
                        raise ValueError("Grouping changed predictions")
                else:
                    index[k] = r
        save(out, "progress", results)
    if index or policy != digest(SPEC) or fingerprint(net) != LATENT or LATENT != spec["encoder"]:
        raise ValueError("Incomplete or unverified evaluation")
    s = results["all"]["primary"]["fixed"]
    support = dict(
        flights=len(audit["records"]),
        decisions=s["n"],
        changes=s["changed"]["n"],
        climbs=s["climbs"],
        classes=sum(sum(row) > 0 for row in s["confusion"]),
    )
    save(
        out,
        "results",
        dict(
            results=results,
            encoder=LATENT,
            checkpoints=spec["models"],
            support=support,
            policy=policy,
            audit=digest(out / "audit.json"),
            passed=passes(spec, results, support),
            deployed=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "reference", "scene", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.root, args.reference, args.scene, args.out)
