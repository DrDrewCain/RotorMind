"""Compare maneuver phase against a matched magnitude control on recorded flights."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch import Tensor

from .compass_flight import Compass, compass_inputs
from .compass_trial import SPEC as REFERENCE, heads
from .context_climb import compare_streams
from .context_data import bank as mocap
from .context_trial import cost, progress
from .dynamics_trial import Bank, Dynamics
from .envelope_trial import aligned
from .flight_update import segments
from .force_trial import assessment_banks, initialize
from .harmonic_flight import Harmonic, MODES, clock_features, evidence
from .impulse_trial import forecast_gate
from .motion_experts import SOURCES
from .periodic_trial import POLICY, load_files
from .public_flight import cohort, selection
from .public_trial import check_history, climb_breakdown
from .recorded_words import digest
from .train_flight import directions
from .trajectory_memory import load_inputs, check_clock
from .transition_trial import splits
from .turn_trial import save
from .util_field import motion_keys
from .world_adapter import fingerprint

SPEC = REFERENCE.with_name("flight-harmonic.json")
SEED = 7150


def field_cohorts(root: Path, out: Path, known: list[Bank]) -> list[Bank]:
    ext = root / "external"
    config = json.loads(SPEC.read_bytes())
    loc = ext / "harmonic36"
    if (
        digest(loc / "selection.json") != config["selection"]
        or digest(loc / "protocol.json") != config["protocol"]
    ):
        raise ValueError("Changed field reservation")
    _, past = assessment_banks(root, out)
    prior = json.loads((root / "compass32-01/results.json").read_bytes())["receipts"]
    if any(digest(out / (k + ".json")) != prior[k] for k in ("fresh", "transfer", "independent")):
        raise ValueError("Changed prior field data")
    later = [ext / "force30/selection.json"]
    for name in ("compass32", "harmonic36"):
        later.append(ext / name / "selection.json")
        roster = selection(
            ext / "px4open23",
            reserve=ext / "impulse24/selection.json",
            additional=ext / "vibration26/selection.json",
            followup=ext / "intent27/selection.json",
            next_sample=ext / "load29/selection.json",
            later=tuple(later),
        )
        sample, receipt = cohort(ext / name, roster, "transfer", past + known, next_sample=True)
        check_history(sample)
        save(out, name, receipt)
        if name == "compass32" and digest(out / (name + ".json")) != prior["unseen"]:
            raise ValueError("Changed preceding transfer")
        past.append(sample)
    return past


def transfer(root: Path, out: Path, known: list[Bank]) -> Bank:
    return field_cohorts(root, out, known)[-1]._replace(command=torch.empty(0))


def features(bank: Bank, encoder: Dynamics, hop: int) -> tuple[Tensor, Tensor, Tensor]:
    h = bank.series[:, :21]
    x, route = compass_inputs(h, encoder)
    wave = clock_features(h[:, :, :3], bank.flights, hop)
    return x, route, wave


@torch.no_grad()
def training(bank: Bank, encoder: Dynamics, head: Compass, hop: int) -> tuple[Tensor, ...]:
    x, route, wave = features(bank, encoder, hop)
    base = torch.cat([head(x[j : j + 512], route[j : j + 512])[0] for j in range(0, len(x), 512)])
    target = directions(bank.series[:, 25::5, :3].flatten(0, 1)).reshape(-1, 4)
    return base, x[:, 174:177].clone(), wave, target


def fit(out: Path, model: Harmonic, samples: list[tuple[Tensor, ...]]) -> dict:
    rank = model.correction.train().requires_grad_(True)
    initial = fingerprint(rank)
    gen = torch.Generator().manual_seed(SEED)
    draws = sha256()
    opt = torch.optim.AdamW(rank.parameters(), lr=0.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800)
    exposure = [torch.zeros(len(b[0]), dtype=torch.long) for b in samples]
    for epoch in range(1, 21):
        total = 0.0
        correct = 0
        for _ in range(40):
            ids = [torch.randint(len(s[0]), (64,), generator=gen) for s in samples]
            for i, idx in enumerate(ids):
                draws.update(idx.numpy().tobytes())
                exposure[i].index_add_(0, idx, torch.ones_like(idx))
            base, velocity, wave, target = [
                torch.cat([v[j] for v, j in zip(column, ids, strict=True)])
                for column in zip(*samples, strict=True)
            ]
            data = evidence(base, velocity, wave, model.band)
            logits = base + 3 * rank(data).transpose(1, 2)
            loss = cost(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rank.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            decay.step()
            total += float(loss.detach())
            correct += int((logits.detach()[:, -1].argmax(1) == target[:, -1]).sum())
        progress(
            out,
            stage="Training",
            arm=model.band,
            epoch=epoch,
            step=epoch * 40,
            loss=total / 40,
            correct=correct,
            n=40 * 64 * len(samples),
            rank=fingerprint(rank),
        )
    model.eval().requires_grad_(False)
    if initial == fingerprint(rank):
        raise ValueError("No change in model")
    file = out / model.band / "correction.pt"
    torch.save(rank.state_dict(), file)
    return dict(
        initial=initial,
        rank=fingerprint(rank),
        sha=digest(file),
        draws=draws.hexdigest(),
        params=sum(p.numel() for p in rank.parameters()),
        seen=[int((q > 0).sum()) for q in exposure],
    )


def train(
    out: Path, banks: list[Bank], encoder: Dynamics, head: Compass
) -> tuple[dict[str, Harmonic], dict]:
    samples = []
    for source, b, hop in zip(SOURCES, banks, (1, 20, 1, 1), strict=True):
        progress(out, stage="Encoding", source=source, n=len(b.flights))
        samples.append(training(b, encoder, head, hop))
    arms = {}
    meta = {}
    for name in ("prior", *MODES):
        (out / name).mkdir()
        torch.manual_seed(SEED)
        model = Harmonic("motion" if name == "prior" else name).requires_grad_(False).eval()
        model.load_state_dict({**model.state_dict(), **head.state_dict()})
        if name != "prior":
            meta[name] = fit(out, model, samples)
        arms[name] = model
    if len({(m["draws"], m["initial"]) for m in meta.values()}) != 1:
        raise ValueError("Unmatched training")
    lock = dict(
        policy=digest(SPEC),
        encoder=fingerprint(encoder),
        head=fingerprint(head),
        windows=[len(b.flights) for b in banks],
        models=meta,
        hashes={k: fingerprint(m) for k, m in arms.items()},
    )
    save(out, "lock", lock)
    return arms, lock


def history(root: Path, name: str, compass: dict, journey: dict) -> list[dict]:
    if name in ("euroc", "development"):
        return aligned(
            root / "compass32-01/trained" / (name + "-attention.jsonl"),
            compass["progress"]["scores"][name]["trained"]["trace"],
        )
    if name in ("autonomous", "piloted", "transfer"):
        raise ValueError("Not a stored history")
    return aligned(
        root / "journey21-01" / (name + "-long.jsonl"), journey["results"][name]["long"]["trace"]
    )


def accept(key: str, arms: dict, climbs: dict, vehicles: int) -> bool:
    return all(
        forecast_gate(key, arms["phase"], arms["prior"], arms[control], climbs["phase"], vehicles)
        for control in ("motion", "magnitude")
    ) and all(
        climbs["phase"][m]["start"]["n"] > 0
        and (key != "vertical" or arms["phase"][m]["correct"] >= 51)
        for m in ("fixed", "adaptive")
    )


@torch.inference_mode()
def replay(
    root: Path, out: Path, banks: dict[str, Bank], arms: dict[str, Harmonic], encoder: Dynamics
) -> dict:
    extra = {}
    references = {}
    coverage = {}
    compass = json.loads((root / "compass32-01/results.json").read_bytes())
    journey = json.loads((root / "journey21-01/results.json").read_bytes())
    for key, b in banks.items():
        x, _, wave = features(b, encoder, 20)
        # Recompute independently at the middle of every flight to catch lookahead.
        for a, z in segments(b.flights):
            mid = a + (z - a + 1) // 2
            clip = clock_features(b.series[a:mid, :21, :3], b.flights[a:mid], 20)
            torch.testing.assert_close(clip, wave[a:mid], atol=1e-6, rtol=1e-6)
        extra[key] = torch.cat([x[:, 174:], wave.flatten(1)], 1)
        coverage[key] = wave[:, 0, :, 0].sum(0).long().tolist()
        if key in ("autonomous", "piloted"):
            references[key] = check_clock(root, key, b)
        elif key != "transfer":
            references[key] = history(root, key, compass, journey)
    state = compare_streams(
        out, {k: (encoder, v) for k, v in arms.items()}, banks, True, extra=extra
    )
    counts = {k: len({s.split("/")[0] for s in b.flights}) for k, b in banks.items()}
    climbs: dict = {}
    checks = {}
    for key, scores in state["scores"].items():
        ref = references.get(key)
        climbs[key] = {}
        for mode, score in scores.items():
            trace = aligned(out / mode / (key + "-attention.jsonl"), score["trace"], ref)
            if mode == "prior" and key in ("euroc", "development") and trace != ref:
                raise ValueError("Changed compass decisions")
            ref = trace
            climbs[key][mode] = climb_breakdown(trace)
        checks[key] = accept(key, scores, climbs[key], counts[key])
    if (
        state["n"] != sum(len(b.flights) for b in banks.values())
        or not state["realtime"]
        or state["seconds"] < state["tick"] - 0.01
    ):
        raise ValueError("Incomplete real-time trial")
    return dict(
        progress=dict(stage="Complete", **state),
        climbs=climbs,
        checks=checks,
        vehicles=counts,
        coverage=coverage,
    )


def study(root: Path, out: Path) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking sources")
    cfg = json.loads(SPEC.read_bytes())
    prior = root / "compass32-01"
    if (
        digest(prior / "lock.json") != cfg["reference"]
        or digest(prior / "results.json") != cfg["traces"]
        or digest(root / "journey21-01/results.json") != cfg["uncal"]
    ):
        raise ValueError("Changed controls")
    lock = json.loads((prior / "lock.json").read_bytes())
    _, encoder = initialize(root)
    if fingerprint(encoder) != lock["encoder"] or digest(REFERENCE) != lock["policy"]:
        raise ValueError("Changed parent")
    head = heads(root, prior, lock)["trained"]
    _, known = load_inputs(root)
    learn, dev, test = splits(root, known)
    groups, files = load_files(root, json.loads(POLICY.read_bytes()))
    save(out, "uncal", files)
    banks = {
        "euroc": test[0],
        "development": dev[0],
        "autonomous": test[2],
        "piloted": test[3],
        **{k: mocap(g) for k, g in groups.items()},
    }
    all_banks = learn + dev + test + [banks[k] for k in groups]
    fingerprints: set[bytes] = set()
    for b in all_banks:
        seen = motion_keys(b)
        if not seen or seen & fingerprints:
            raise ValueError("Duplicate or missing motion")
        fingerprints.update(seen)
    arms, meta = train(out, learn, encoder, head)
    progress(out, stage="Checking new aircraft")
    banks["transfer"] = transfer(root, out, all_banks)
    banks = {k: b._replace(command=torch.empty(0)) for k, b in banks.items()}
    result = replay(root, out, banks, arms, encoder)
    if (
        meta["encoder"] != fingerprint(encoder)
        or meta["head"] != fingerprint(head)
        or meta["policy"] != digest(SPEC)
        or meta != json.loads((out / "lock.json").read_bytes())
        or any(meta["hashes"][k] != fingerprint(m) for k, m in arms.items())
        or any(meta["models"][k]["sha"] != digest(out / k / "correction.pt") for k in MODES)
    ):
        raise ValueError("Unexpected replay update")
    save(
        out,
        "results",
        dict(
            **result,
            weights=meta,
            deployed=False,
            moving=len(fingerprints),
            overlap=0,
            receipts={k: digest(out / (k + ".json")) for k in ("uncal", "compass32", "harmonic36")},
        ),
    )
    save(out, "progress", result["progress"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.out)
