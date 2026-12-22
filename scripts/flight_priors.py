"""Separate climb ranking errors from competition with frequent directions."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
import torch
from torch import Tensor

from .body_attitude import pooled_logits, report_scores
from .inertial_stream import Stream, Windows, collect
from .instrument_motion import Forecast, Signals, encode, fit
from .instrument_trial import clock
from .miluv_field import cohort
from .motion_experts import qualifies
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/flight-priors.json"


def log_prior(counts: Tensor) -> Tensor:
    if counts.shape != (2, 4, 7) or (counts < 0).any() or not counts.isfinite().all():
        raise ValueError("Invalid training counts")
    prior = (counts.double() / counts.sum(2, keepdim=True)).mean(0)
    horizontal = [1, 2, 5, 6]
    prior[:, horizontal] = prior[:, horizontal].mean(1, keepdim=True)
    if not prior.isfinite().all() or (prior <= 0).any():
        raise ValueError("Missing training support")
    return prior.log().float()


def climb_ranking(p: Tensor, y: Tensor) -> dict:
    """Non-interpolated average precision. Score tied forecasts as a block."""
    if (
        p.ndim != 1
        or y.shape != p.shape
        or not p.isfinite().all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid probabilities")
    scores, ix = p.sort(descending=True)
    tp = (y[ix] == 3).long().cumsum(0)
    if not len(tp) or not tp[-1]:
        raise ValueError("No climbs")
    ends = torch.cat([scores.diff() != 0, torch.tensor([True])])
    n = torch.arange(1, len(tp) + 1)[ends]
    positives = tp[ends]
    ap = (
        positives.double() / n * positives.diff(prepend=torch.zeros(1, dtype=tp.dtype))
    ).sum() / tp[-1]
    return dict(averagePrecision=float(ap), prevalence=int(tp[-1]) / len(tp))


def passed(m: dict) -> bool:
    for mode in ("fixed", "adaptive"):
        s = m["balanced"][mode]
        if (
            not s["climbs"]
            or not s["predictedClimbs"]
            or not qualifies(s)
            or s["climbsCorrect"] < 0.9 * s["predictedClimbs"]
            or s["correct"]
            < max(s["steady"]["n"], m["control"][mode]["correct"], m["post"][mode]["correct"])
        ):
            return False
    return True


def counts_for(w: Windows) -> Tensor:
    return torch.stack(
        [torch.bincount(directions(w.series[:, i, :3]), minlength=7) for i in range(25, 41, 5)]
    )


def run(root: Path, pool: Path, miluv: Path, control: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    policy = json.loads(SPEC.read_bytes())
    if any(
        digest(path) != policy[k]
        for k, path in [
            ("pool", pool / "results.json"),
            ("miluv", miluv / "results.json"),
            ("control", control),
        ]
    ):
        raise ValueError("Unpinned reference")
    net, _ = load_inputs(root)
    groups, _ = collect(root)

    def sample(k: str) -> tuple[Signals, Windows]:
        w = groups[k].data
        return encode(w, net), w

    train = [sample(k) for k in ("train", "extra")]
    counts = torch.stack([counts_for(w) for _, w in train])
    shift = log_prior(counts)
    save(out, "counts", dict(training=counts.tolist(), logPrior=shift.tolist()))
    model = fit("rotor", train, sample("dev"), label="balanced", train_shift=shift)
    torch.save(model.state_dict(), out / "balanced.pt")
    baseline = Forecast("rotor").eval()
    baseline.load_state_dict(torch.load(control, weights_only=True, map_location="cpu"))
    locks = {
        "control": dict(hash=fingerprint(baseline), sha=policy["control"]),
        "balanced": dict(hash=fingerprint(model), sha=digest(out / "balanced.pt")),
    }
    save(out, "checkpoints", locks)
    a, b = groups["manual"], groups["pattern"]
    combined = Windows(*(torch.cat(x) for x in zip(a.data, b.data, strict=True)))
    field, audit = cohort(root)
    if audit != json.loads((miluv / "audit.json").read_bytes()):
        raise ValueError("Changed MILUV recordings")
    sets = {
        "euroc": groups["euroc"],
        "independent": Stream(combined, a.flights + b.flights),
        "miluv": field["all"],
    }
    results = {}
    for k, g in sets.items():
        is_miluv = k == "miluv"
        ref = miluv / "all-rotor.jsonl" if is_miluv else pool / f"{k}-dynamic.jsonl"
        source = json.loads((ref.parent / "results.json").read_bytes())["results"]
        if digest(ref) != (source["all"]["rotor"] if is_miluv else source[k])["trace"]:
            raise ValueError("Changed comparison")
        before = clock(g)
        w = g.data
        clean = Windows(w.series[:, :21], w.sensor, torch.empty(0))
        x = encode(clean, net)
        if any(not torch.equal(u, v) for u, v in zip(x, encode(w, net), strict=True)):
            raise ValueError("Observed future")
        with torch.no_grad():
            frozen = baseline(x).logits
            logits = dict(control=frozen, post=frozen - shift, balanced=model(x).logits)
        stripped = Stream(clean, g.flights)
        scores = {arm: pooled_logits(stripped, x, l) for arm, l in logits.items()}
        m, rows = report_scores(g, scores, k, out, before)
        for r, s in zip(
            rows["control"], map(json.loads, ref.read_bytes().splitlines()), strict=True
        ):
            if any(
                r[col] != s[col]
                for col in (
                    "file",
                    "t",
                    "feedback",
                    "now",
                    "actual",
                    "first",
                    "fixed",
                    "adaptive",
                    "gradient",
                )
            ):
                raise ValueError("Changed control, labels or feedback")
        y = directions(w.series[:, -1, :3])
        for arm, l in logits.items():
            m[arm]["climbRanking"] = climb_ranking(l[:, -1].softmax(1)[:, 3], y)
            for mode in ("fixed", "adaptive"):
                s = m[arm][mode]
                s["falseClimbs"] = s["predictedClimbs"] - s["climbsCorrect"]
        results[k] = dict(**m, passed=passed(m))
        save(out, "progress", results)
    if fingerprint(net) != LATENT or any(
        fingerprint(mdl) != locks[key]["hash"]
        for key, mdl in [("control", baseline), ("balanced", model)]
    ):
        raise ValueError("Changed model")
    save(
        out,
        "results",
        dict(
            results=results,
            policy=digest(SPEC),
            counts=digest(out / "counts.json"),
            checkpoints=locks,
            encoder=LATENT,
            retrospective=True,
            deployed=False,
            passed=all(m["passed"] for m in results.values()),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "pool", "miluv", "control", "out"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    run(args.root, args.pool, args.miluv, args.control, args.out)
