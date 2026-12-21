"""Evaluate the locked per-aircraft update against matched and historical controls."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import TypeVar
import json
from pathlib import Path

import torch
from torch import Tensor

from .body_attitude import pooled_forecast, report_scores
from .feedback_trial import paired
from .fleet_field import CATALOG, AIRFRAMES, fleet
from .flight_dynamics import Dynamics
from .flight_update import SPEC, Learner, past_outcomes, replay
from .inertial_stream import Stream, Windows, collect
from .instrument_motion import Forecast, encode
from .instrument_trial import clock
from .miluv_field import cohort
from .motion_experts import qualifies
from .recorded_words import digest
from .trajectory_memory import LATENT, load_inputs
from .transition_time import correct
from .turn_trial import save
from .world_adapter import fingerprint


def passes(results: dict, support: dict | None = None, *, original: bool = False) -> bool:
    learned = results["learned"]
    if support is not None:
        if (
            support["sessions"] != 16
            or support["tracks"] != 48
            or support["n"] < 3000
            or support["classes"] != 7
            or len(support["airframes"]) != 6
            or min(support["airframes"]) < 0.90
        ):
            return False
    for mode in ("fixed", "adaptive"):
        s = learned[mode]
        if support is not None and (
            s["changed"]["n"] < 300 or s["climbs"] < 30 or learned["intervals"][mode][0] < 0.90
        ):
            return False
        if (
            not s["climbs"]
            or not qualifies(s)
            or s["correct"]
            < max(
                results["control"][mode]["correct"],
                results["rotor"][mode]["correct"],
                learned["fixed"]["correct"],
                s["steady"]["n"],
                249 if original else 0,
            )
        ):
            return False
    return True


def counts(rows: list[dict]) -> dict:
    airframes = []
    for air in AIRFRAMES:
        part = [r for r in rows if r["file"].split("/")[1] == air]
        for mode in ("fixed", "adaptive"):
            airframes.append(sum(r[mode] == r["actual"] for r in part) / len(part))
    return dict(
        sessions=len({r["file"].split("/")[0] for r in rows}),
        tracks=len({r["file"].rsplit("/", 1)[0] for r in rows}),
        n=len(rows),
        classes=len({r["actual"] for r in rows}),
        airframes=airframes,
    )


@torch.no_grad()
def infer(
    g: Stream, net: Dynamics, rotor: Forecast, models: dict[str, Learner]
) -> dict[str, tuple[Tensor, Tensor, Tensor]]:
    x = encode(g.data, net)
    observed = past_outcomes(g.data.series)
    result = {"rotor": pooled_forecast(g, x, rotor)}
    for arm, learner in models.items():
        raw = learner.model(x).logits
        simple = correct(raw[:, -1].log_softmax(1), x.now, g.flights).argmax(1)
        if arm == "learned":
            adaptive = replay(raw, learner.keys(x, raw), observed, g.flights)[:, -1].argmax(1)
        else:
            adaptive = simple
        result[arm] = raw.argmax(2), simple, adaptive
    return result


def compare_previous(scores: dict, rows: dict, key: str, prior: Path, arm: str) -> None:
    """Match the established clocks, previous learned update and rotor baseline."""
    previous = json.loads((prior / "results.json").read_bytes())["results"][key]
    if scores["rotor"]["trace"] != previous["rotor"]["trace"]:
        raise ValueError("Forecast clocks, baseline or outcomes changed")
    reference = prior / (key + "-learned.jsonl")
    if digest(reference) != previous["learned"]["trace"]:
        raise ValueError("Changed adaptive reference")
    original = list(map(json.loads, reference.read_bytes().splitlines()))
    candidate = rows[arm]
    scores["paired"] = {
        k: paired(src, candidate)
        for k, src in [
            ("rotor", rows["rotor"]),
            ("control", rows["control"]),
            ("previous", original),
        ]
    }
    support = counts(candidate) if key == "fleet" else None
    scores["support"] = support
    scores["passed"] = passes(
        dict(scores, learned=scores[arm]), support, original=key == "euroc"
    ) and all(
        scores[arm][mode]["correct"] >= previous["learned"][mode]["correct"]
        for mode in ("fixed", "adaptive")
    )


def validate_history(g: Stream) -> None:
    actual = g.data.series[:, 25::5, :3]
    history = g.data.series[:, 5:21:5, :3]
    same = torch.tensor([a == b for a, b in zip(g.flights, g.flights[1:])], dtype=torch.bool)
    if not torch.equal(actual[:-1][same], history[1:][same]):
        raise ValueError("Inconsistent feedback endpoints")


Forecasts = dict[str, tuple[Tensor, Tensor, Tensor]]


def checked_forecasts(
    g: Stream, predict: Callable[[Stream], Forecasts]
) -> tuple[list[dict], Forecasts]:
    before = clock(g)
    validate_history(g)
    w = g.data
    clean = Windows(w.series[:, :21], w.sensor, torch.empty(0))
    predictions = predict(Stream(clean, g.flights))
    cut = max(1, len(before) // 2)
    prefix = Stream(Windows(*(x[:cut] for x in clean)), g.flights[:cut])
    for check in (g, prefix):
        repeated = predict(check)
        for arm, values in predictions.items():
            if any(
                len(b) != len(check.flights)
                or len(a) != len(g.flights)
                or not torch.equal(a[: len(b)], b)
                for a, b in zip(values, repeated[arm], strict=True)
            ):
                raise ValueError("Prediction changed on future masking or truncation")
    return before, predictions


def evaluate(
    g: Stream,
    net: Dynamics,
    rotor: Forecast,
    models: dict[str, Learner],
    key: str,
    out: Path,
    prior: Path,
) -> dict:
    before, predictions = checked_forecasts(g, lambda stream: infer(stream, net, rotor, models))
    m, rows = report_scores(g, predictions, key, out, before)
    if key != "fleet":
        ref = prior / (key + "-control.jsonl")
        study = json.loads((prior / "results.json").read_bytes())
        if (
            digest(ref) != study["results"][key]["control"]["trace"]
            or (out / (key + "-rotor.jsonl")).read_bytes() != ref.read_bytes()
        ):
            raise ValueError("Forecast clocks, reference decisions or outcomes changed")
    support = counts(rows["learned"]) if key == "fleet" else None
    m["support"] = support
    m["paired"] = {k: paired(rows[k], rows["learned"]) for k in ("control", "rotor")}
    m["passed"] = passes(m, support, original=key == "euroc")
    return m


Model = TypeVar("Model", bound=torch.nn.Module)


def locked_trial(
    root: Path,
    training: Path,
    rotor_path: Path,
    prior: Path,
    out: Path,
    *,
    spec: Path,
    candidate: str,
    build: Callable[[str], Model],
    score: Callable[[Stream, Dynamics, Forecast, dict[str, Model], str, Path, Path], dict],
    metadata: dict,
) -> None:
    """Verify both checkpoints before reading outcomes and again after each cohort."""
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    lock = json.loads((training / "checkpoints.json").read_bytes())
    cfg = json.loads(spec.read_bytes())
    if (
        digest(prior / "results.json") != cfg["previous"]
        or digest(rotor_path) != cfg["rotor"]
        or digest(spec) != lock["policy"]
        or lock["encoder"] != LATENT
        or cfg["latent"] != LATENT
        or digest(training / "training.json") != lock["training"]
        or set(lock["models"]) != {"control", candidate}
    ):
        raise ValueError("Unverified trial inputs")
    net, _ = load_inputs(root)
    rotor = Forecast("rotor").eval()
    rotor.load_state_dict(torch.load(rotor_path, map_location="cpu", weights_only=True))
    parent = fingerprint(rotor)
    models: dict[str, Model] = {}
    for arm, meta in lock["models"].items():
        path = training / (arm + ".pt")
        if digest(path) != meta["sha"]:
            raise ValueError("Unexpected checkpoint")
        model = build(arm).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[arm] = model.requires_grad_(False)

    def verify() -> None:
        if (
            fingerprint(net) != LATENT
            or fingerprint(rotor) != parent
            or any(fingerprint(m) != lock["models"][k]["hash"] for k, m in models.items())
        ):
            raise ValueError("Mutated network")

    verify()
    groups, audit = collect(root)
    if audit != json.loads((training / "training.json").read_bytes())["sources"]:
        raise ValueError("Unexpected training split")
    a, b = groups["manual"], groups["pattern"]
    combined = Windows(*(torch.cat(t) for t in zip(a.data, b.data, strict=True)))
    singles, single_audit = cohort(root)
    results = {}
    for key, g in [
        ("euroc", groups["euroc"]),
        ("independent", Stream(combined, a.flights + b.flights)),
        ("miluv", singles["all"]),
    ]:
        results[key] = score(g, net, rotor, models, key, out, prior)
        verify()
        save(out, "progress", results)
    catalog = digest(CATALOG)
    group, inputs = fleet(root, singles["all"], single_audit)
    save(out, "audit", inputs)
    results["fleet"] = score(group, net, rotor, models, "fleet", out, prior)
    verify()
    if catalog != digest(CATALOG) or digest(spec) != lock["policy"]:
        raise ValueError("Changed field protocol")
    save(
        out,
        "results",
        dict(
            results=results,
            checkpoints=lock,
            policy=lock["policy"],
            catalog=catalog,
            audit=digest(out / "audit.json"),
            **metadata,
            deployed=False,
            passed=all(r["passed"] for r in results.values()),
        ),
    )


def run(root: Path, training: Path, rotor_path: Path, prior: Path, out: Path) -> None:
    locked_trial(
        root,
        training,
        rotor_path,
        prior,
        out,
        spec=SPEC,
        candidate="learned",
        build=lambda _: Learner(),
        score=evaluate,
        metadata=dict(fastWeights=96, independent="fleet"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "training", "rotor", "prior", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    run(args.root, args.training, args.rotor, args.prior, args.out)
