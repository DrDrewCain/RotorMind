"""Learn to anticipate late maneuvers from short-horizon revisions on training data."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from .compass_flight import Compass, compass_inputs
from .compass_trial import heads
from .context_climb import compare_streams
from .context_data import bank as mocap
from .context_trial import progress
from .dynamics_trial import Bank, Dynamics
from .envelope_trial import aligned
from .flight_revision import ARMS, Revision, forecast, lead_histories, objective, shifted, signals
from .force_trial import initialize
from .harmonic_flight import Harmonic, clock_features
from .harmonic_trial import SPEC as PARENT, features, field_cohorts
from .impulse_trial import forecast_gate
from .motion_experts import SOURCES
from .periodic_trial import POLICY, load_files
from .public_flight import cohort, selection
from .public_trial import check_history, climb_breakdown
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import load_inputs
from .transition_trial import splits
from .turn_trial import save
from .util_field import motion_keys
from .world_adapter import fingerprint

SPEC = PARENT.with_name("flight-revision.json")
SEED = 7151


class Examples(NamedTuple):
    inputs: Tensor
    logits: Tensor
    outcome: Tensor
    later: Tensor
    other: Tensor
    valid: Tensor


def restore(root: Path, cfg: dict) -> tuple[Dynamics, Compass, Harmonic, dict]:
    previous = root / "harmonic36-01"
    lock = json.loads((previous / "lock.json").read_bytes())
    if (
        digest(previous / "lock.json") != cfg["reference"]
        or digest(previous / "results.json") != cfg["traces"]
        or digest(PARENT) != lock["policy"]
    ):
        raise ValueError("Changed phase study")
    study = json.loads((previous / "results.json").read_bytes())
    if study["weights"] != lock:
        raise ValueError("Unexpected phase checkpoint")
    _, encoder = initialize(root)
    folder = root / "compass32-01"
    teacher = heads(root, folder, json.loads((folder / "lock.json").read_bytes()))["trained"]
    weights = previous / "phase/correction.pt"
    if (
        fingerprint(encoder) != lock["encoder"]
        or fingerprint(teacher) != lock["head"]
        or digest(weights) != lock["models"]["phase"]["sha"]
    ):
        raise ValueError("Changed parent weights")
    phase = Harmonic("phase").requires_grad_(False).eval()
    phase.load_state_dict({**phase.state_dict(), **teacher.state_dict()})
    phase.correction.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    if fingerprint(phase) != lock["hashes"]["phase"]:
        raise ValueError("Phase reconstruction failed")
    return encoder, teacher, phase, study


@torch.no_grad()
def prepare(b: Bank, hop: int, encoder: Dynamics, teacher: Compass, phase: Harmonic) -> Examples:
    x, expert, wave = features(b, encoder, hop)
    obs = torch.cat([x, wave.flatten(1)], 1)
    prior = torch.cat(
        [phase(p, r)[0] for p, r in zip(obs.split(512), expert.split(512), strict=True)]
    )
    current = signals(obs, prior)
    label = directions(b.series[:, -1, :3])
    revised = []
    for h, j in zip(lead_histories(b.series), (1, 0), strict=True):
        inputs, route = compass_inputs(h, encoder)
        revised.append(
            torch.cat(
                [
                    teacher(p, r)[0][:, j]
                    for p, r in zip(inputs.split(512), route.split(512), strict=True)
                ]
            )
        )
    later = torch.stack(revised, 1)
    idx, valid = shifted(b.flights, hop)
    # Mismatch the entire correction, keeping each teacher paired with its own origin.
    other = later[idx] - prior[idx, -1:, :] + prior[:, -1:, :]
    return Examples(current, prior, label, later, other, valid)


def train_one(out: Path, name: str, arm: Revision, train: list[Examples]) -> dict:
    if name not in ARMS:
        raise ValueError("Unexpected revision study")
    return optimize(out, name, arm.revision, train, SEED, "revision.pt", revision_cost)


def revision_cost(name: str, net: torch.nn.Module, batch: Examples) -> tuple[Tensor, Tensor]:
    revisions = net(batch.inputs)
    pred = forecast(batch.logits, revisions)
    loss = objective(
        pred,
        revisions,
        batch.outcome,
        batch.other if name == "shifted" else batch.later,
        batch.logits[:, -1],
        batch.valid & (name != "outcome"),
    )
    return pred, loss


def optimize(
    out: Path,
    name: str,
    net: torch.nn.Module,
    train: list[Examples],
    seed: int,
    filename: str,
    compute: Callable[[str, torch.nn.Module, Examples], tuple[Tensor, Tensor]],
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    if optimizer is None:
        net.requires_grad_(True).train()
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    initial = fingerprint(net)
    trainable = [p for p in net.parameters() if p.requires_grad]
    if not trainable or {id(p) for p in trainable} != {
        id(p) for group in optimizer.param_groups for p in group["params"]
    }:
        raise ValueError("Optimizer and trainable layers disagree")
    opt = optimizer
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800)
    rng = torch.Generator().manual_seed(seed)
    draws = sha256()
    counts = [torch.zeros(len(b.outcome), dtype=torch.long) for b in train]
    for epoch in range(1, 21):
        loss_total = 0.0
        correct = 0
        for _ in range(40):
            ids = [torch.randint(len(b.outcome), (64,), generator=rng) for b in train]
            for count, index in zip(counts, ids, strict=True):
                draws.update(index.numpy().tobytes())
                count.index_add_(0, index, torch.ones_like(index))
            batch = Examples(
                *(
                    torch.cat([tensor[i] for tensor, i in zip(source, ids, strict=True)])
                    for source in zip(*train, strict=True)
                )
            )
            pred, loss = compute(name, net, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            decay.step()
            loss_total += float(loss.detach())
            correct += int((pred[:, -1].detach().argmax(1) == batch.outcome).sum())
        progress(
            out,
            stage="Training",
            arm=name,
            epoch=epoch,
            step=epoch * 40,
            loss=loss_total / 40,
            correct=correct,
            n=40 * 64 * len(train),
            rank=fingerprint(net),
        )
    net.eval().requires_grad_(False)
    if fingerprint(net) == initial:
        raise ValueError("No revision update")
    path = out / name / filename
    torch.save(net.state_dict(), path)
    return dict(
        initial=initial,
        rank=fingerprint(net),
        sha=digest(path),
        draws=draws.hexdigest(),
        params=sum(p.numel() for p in trainable),
        seen=[int((c > 0).sum()) for c in counts],
    )


def train_models(
    out: Path, learn: list[Bank], encoder: Dynamics, teacher: Compass, phase: Harmonic
) -> tuple[dict[str, Harmonic], dict]:
    batches = []
    for source, b, hop in zip(SOURCES, learn, (1, 20, 1, 1), strict=True):
        progress(out, stage="Encoding", source=source, n=len(b.flights))
        batches.append(prepare(b, hop, encoder, teacher, phase))
    arms = {"phase": phase}
    models = {}
    (out / "phase").mkdir()
    for name in ARMS:
        (out / name).mkdir()
        torch.manual_seed(SEED)
        student = Revision().requires_grad_(False).eval()
        student.load_state_dict({**student.state_dict(), **phase.state_dict()})
        models[name] = train_one(out, name, student, batches)
        arms[name] = student
    if len({(m["draws"], m["initial"]) for m in models.values()}) != 1:
        raise ValueError("Unequal training schedule")
    lock = dict(
        policy=digest(SPEC),
        encoder=fingerprint(encoder),
        teacher=fingerprint(teacher),
        windows=[len(b.outcome) for b in batches],
        eligible=[int(b.valid.sum()) for b in batches],
        models=models,
        hashes={k: fingerprint(v) for k, v in arms.items()},
    )
    save(out, "lock", lock)
    return arms, lock


def field_history(root: Path, out: Path, known: list[Bank], cfg: dict, prior: dict) -> list[Bank]:
    ext = root / "external"
    loc = ext / "lead37"
    if (
        digest(loc / "selection.json") != cfg["selection"]
        or digest(loc / "protocol.json") != cfg["protocol"]
    ):
        raise ValueError("Changed aircraft plan")
    past = field_cohorts(root, out, known)
    for key in ("compass32", "harmonic36"):
        if digest(out / (key + ".json")) != prior["receipts"][key]:
            raise ValueError("Previous aircraft ledger changed")
    plan = selection(
        ext / "px4open23",
        reserve=ext / "impulse24/selection.json",
        additional=ext / "vibration26/selection.json",
        followup=ext / "intent27/selection.json",
        next_sample=ext / "load29/selection.json",
        later=tuple(
            ext / k / "selection.json" for k in ("force30", "compass32", "harmonic36", "lead37")
        ),
    )
    new, records = cohort(loc, plan, "transfer", known + past, next_sample=True)
    check_history(new)
    save(out, "lead37", records)
    return past + [new._replace(command=torch.empty(0))]


def fresh(root: Path, out: Path, known: list[Bank], cfg: dict, prior: dict) -> Bank:
    return field_history(root, out, known, cfg, prior)[-1]


def late_groups(series: Tensor, trace: list[dict]) -> dict:
    """After scoring only, count endpoints absent through the first half second."""
    if series.shape != (len(trace), 41, 6):
        raise ValueError("Unaligned timing diagnostic")
    path = directions(series[:, 20:, :3].flatten(0, 1)).reshape(-1, 21)
    changed = path[:, 0] != path[:, -1]
    late = (path[:, :11] != path[:, -1:]).all(1)
    if path[:, 0].tolist() != [r["now"] for r in trace] or path[:, -1].tolist() != [
        r["actual"] for r in trace
    ]:
        raise ValueError("Wrong outcome stream")
    result = {}
    for key, mask in (
        ("early", changed & ~late),
        ("late", late),
        ("lateClimb", late & (path[:, -1] == 3)),
    ):
        correct = {}
        for mode in ("fixed", "adaptive"):
            issued = torch.tensor([r[mode] for r in trace])
            correct[mode] = int(((issued == path[:, -1]) & mask).sum())
        result[key] = dict(n=int(mask.sum()), **correct)
    return result


def passes(
    k: str, scores: dict, climbs: dict, vehicles: int, names: tuple[str, str, str] = ARMS
) -> bool:
    left, right, candidate = names
    if len({"phase", *names}) != 4 or set(scores) != {"phase", *names}:
        raise ValueError("Expected three distinct readers and the phase reference")
    return all(
        forecast_gate(k, scores[candidate], scores["phase"], scores[c], climbs[candidate], vehicles)
        for c in (left, right)
    ) and all(
        climbs[candidate][m]["start"]["n"] > 0
        and (k != "vertical" or scores[candidate][m]["correct"] >= 51)
        for m in ("fixed", "adaptive")
    )


@torch.inference_mode()
def replay(
    root: Path,
    out: Path,
    banks: dict[str, Bank],
    encoder: Dynamics,
    arms: dict[str, Harmonic],
    previous: dict,
    *,
    names: tuple[str, str, str] = ARMS,
    supplement: Callable[[Tensor, list[str], int], Tensor] | None = None,
    include_history: bool = False,
) -> dict:
    extra = {}
    for key, b in banks.items():
        prefix = Bank(b.series[:, :21], torch.empty(0), b.flights)
        x, _, wave = features(prefix, encoder, 20)
        # Compare every batch row with an independent call that ends at issue time.
        start = 0
        for j, name in enumerate(b.flights):
            if not j or name != b.flights[j - 1]:
                start = j
            span = slice(max(j - 15, start), j + 1)
            check = clock_features(prefix.series[span, :, :3], b.flights[span], 20)
            torch.testing.assert_close(check[-1], wave[j], rtol=1e-6, atol=1e-6)
        extra[key] = torch.cat([x[:, 174:], wave.flatten(1)], 1)
        if supplement is not None:
            history = supplement(prefix.series[:, :, :3], b.flights, 20)
            extra[key] = torch.cat([extra[key], history.flatten(1)], 1)
        if include_history:
            extra[key] = torch.cat([extra[key], prefix.series.flatten(1)], 1)
    state = compare_streams(
        out, {k: (encoder, m) for k, m in arms.items()}, banks, True, extra=extra
    )
    if (
        state["n"] != state["total"]
        or state["n"] != sum(len(b.flights) for b in banks.values())
        or not state["realtime"]
        or state["seconds"] < state["tick"] - 0.01
    ):
        raise ValueError("Incomplete measured replay")
    checks = {}
    counts = {}
    climbs: dict = {}
    timing: dict = {}
    for key, group in state["scores"].items():
        counts[key] = len({f.split("/")[0] for f in banks[key].flights})
        ref = None
        if key not in ("transfer", "px4", "departures", "fresh", "unseen"):
            ref = aligned(
                root / "harmonic36-01/phase" / (key + "-attention.jsonl"),
                previous["progress"]["scores"][key]["phase"]["trace"],
            )
        climbs[key] = {}
        timing[key] = {}
        for name, score in group.items():
            trace = aligned(out / name / (key + "-attention.jsonl"), score["trace"], ref)
            if name == "phase" and ref is not None and ref != trace:
                raise ValueError("Phase benchmark changed")
            ref = trace
            climbs[key][name] = climb_breakdown(trace)
            timing[key][name] = late_groups(banks[key].series, trace)
        checks[key] = passes(
            "transfer" if key in ("departures", "fresh", "unseen") else key,
            group,
            climbs[key],
            counts[key],
            names,
        )
    return dict(
        checks=checks,
        vehicles=counts,
        climbs=climbs,
        timing=timing,
        progress=dict(stage="Complete", **state),
    )


def recordings(
    root: Path, out: Path, previous: dict, *, include_px4: bool = False
) -> tuple[list[Bank], dict[str, Bank], list[Bank]]:
    _, known = load_inputs(root)
    learn, dev, test = splits(root, known)
    groups, meta = load_files(root, json.loads(POLICY.read_bytes()))
    save(out, "uncal", meta)
    if digest(out / "uncal.json") != previous["receipts"]["uncal"]:
        raise ValueError("Changed motion capture files")
    banks = {
        "euroc": test[0],
        "development": dev[0],
        "autonomous": test[2],
        "piloted": test[3],
        **{key: mocap(g) for key, g in groups.items()},
    }
    if include_px4:
        banks["px4"] = test[1]
    all_banks = learn + dev + test + [banks[k] for k in groups]
    seen: set[bytes] = set()
    for b in all_banks:
        ids = motion_keys(b)
        if not ids or ids & seen:
            raise ValueError("Missing or duplicate motion")
        seen.update(ids)
    if len(seen) != previous["moving"]:
        raise ValueError("Changed source coverage")
    return learn, banks, all_banks


def study(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking sources")
    cfg = json.loads(SPEC.read_bytes())
    original = digest(SPEC)
    encoder, teacher, phase, previous = restore(root, cfg)
    learn, banks, all_banks = recordings(root, out, previous)
    arms, lock = train_models(out, learn, encoder, teacher, phase)
    progress(out, stage="Checking new aircraft")
    banks["transfer"] = fresh(root, out, all_banks, cfg, previous)
    banks = {k: b._replace(command=torch.empty(0)) for k, b in banks.items()}
    outcome = replay(root, out, banks, encoder, arms, previous)
    if (
        lock != json.loads((out / "lock.json").read_bytes())
        or original != lock["policy"]
        or original != digest(SPEC)
        or lock["encoder"] != fingerprint(encoder)
        or lock["teacher"] != fingerprint(teacher)
        or lock["hashes"]["phase"] != previous["weights"]["hashes"]["phase"]
        or any(fingerprint(net) != lock["hashes"][k] for k, net in arms.items())
        or any(digest(out / k / "revision.pt") != lock["models"][k]["sha"] for k in ARMS)
    ):
        raise ValueError("Weights or policy changed during replay")
    save(
        out,
        "results",
        dict(
            **outcome,
            weights=lock,
            deployed=False,
            moving=previous["moving"],
            overlap=0,
            receipts={
                k: digest(out / (k + ".json"))
                for k in ("uncal", "compass32", "harmonic36", "lead37")
            },
        ),
    )
    save(out, "progress", outcome["progress"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out)
