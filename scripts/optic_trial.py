"""Compare frozen motion, matched residuals, camera orientation and image motion."""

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
from .context_trial import cost, progress
from .dynamics_trial import Bank, Dynamics, eth
from .envelope_trial import aligned
from .flight_update import segments
from .force_trial import initialize
from .impulse_trial import forecast_gate
from .inertial_replay import audit
from .optic_flight import MODES, Optic, flow_history, predictors
from .public_trial import check_history, climb_breakdown
from .recorded_eval import TRAIN, VALIDATION, TEST
from .recorded_words import digest
from .scene_memory import manifest
from .tilt_flight import calibrate
from .tilt_trial import euroc
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint

SPEC = REFERENCE.with_name("flight-optic.json")


def checked(record: dict, n: int, stride: int) -> Tensor:
    v: Tensor = record["features"]
    count = torch.tensor(record["counts"])
    if (
        stride not in (1, 4)
        or not torch.equal(record["ticks"], 200 + torch.arange(n) * (200 // stride))
        or v.shape != (n, 7, 16)
        or not v.isfinite().all()
        or count.shape != (n,)
        or count.min() < 0
        or count.max() > 192
        or v[count < 5, :, 6:].any()
    ):
        raise ValueError("Inconsistent observation support or clock")
    return v


def cohort(
    root: Path, grid: Path, catalog: dict, keys: tuple[str, ...], axis: Tensor
) -> tuple[Bank, Tensor]:
    source = eth(root, keys, axis)
    stride = 4 if keys == TRAIN else 1
    pieces = []
    features = []
    for i, j in segments(source.flights):
        name = source.flights[i]
        index = torch.arange(i, j, 5 if stride == 4 else 1)
        path = grid / (name + ".pt")
        meta = catalog["records"][name]
        if digest(path) != meta["sha"]:
            raise ValueError("Changed image features")
        record = torch.load(path, map_location="cpu", weights_only=True)
        if (
            record["source"] != digest(root / "external/vision-eth" / name / "meta.json")
            or record["reference"] != digest(root / "euroc" / (name + ".csv"))
            or meta["supported"] != sum(c >= 5 for c in record["counts"])
        ):
            raise ValueError("Changed measurement source")
        features.append(checked(record, len(index), stride))
        pieces.append(index)
    ids = torch.cat(pieces)
    bank = Bank(source.series[ids], torch.empty(0), [source.flights[i] for i in ids.tolist()])
    if stride == 1:
        check_history(bank)
    else:
        for i, j in segments(bank.flights):
            if not torch.equal(bank.series[i : j - stride, 20:], bank.series[i + stride : j, :21]):
                raise ValueError("Discontinuous training samples")
    return bank, flow_history(torch.cat(features), bank.flights, stride)


def arm(head: Compass, mode: str) -> Optic:
    torch.manual_seed(7149)
    model = Optic(mode).eval().requires_grad_(False)
    model.load_state_dict({**model.state_dict(), **head.state_dict()})
    return model


def fit(out: Path, model: Optic, x: Tensor, base: Tensor, visual: Tensor, y: Tensor) -> dict:
    mode = model.vision
    inputs = predictors(base, x, visual, mode)
    gen = torch.Generator().manual_seed(7149)
    rank = model.correction.train().requires_grad_(True)
    initial = fingerprint(rank)
    opt = torch.optim.AdamW(rank.parameters(), lr=0.003)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 384)
    draws = sha256()
    for epoch in range(1, 13):
        total = 0.0
        correct = 0
        for _ in range(32):
            ids = torch.randint(len(y), (128,), generator=gen)
            draws.update(ids.numpy().tobytes())
            logits = base[ids] + 1.5 * rank(inputs[ids]).transpose(1, 2)
            loss = cost(logits, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rank.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            decay.step()
            total += float(loss.detach())
            correct += int((logits.detach()[:, -1].argmax(1) == y[ids, -1]).sum())
        progress(
            out,
            stage="Training",
            arm=mode,
            epoch=epoch,
            step=epoch * 32,
            loss=total / 32,
            n=4096,
            correct=correct,
            rank=fingerprint(rank),
        )
    if fingerprint(rank) == initial:
        raise ValueError("No learning")
    model.eval().requires_grad_(False)
    file = out / mode / "correction.pt"
    torch.save(rank.state_dict(), file)
    return dict(
        initial=initial,
        rank=fingerprint(rank),
        sha=digest(file),
        draws=draws.hexdigest(),
        params=sum(p.numel() for p in rank.parameters()),
    )


def train(
    out: Path, bank: Bank, visual: Tensor, encoder: Dynamics, head: Compass, policy: Path
) -> tuple[dict[str, Optic], dict]:
    with torch.no_grad():
        x, expert = compass_inputs(bank.series[:, :21], encoder)
        base = head(x, expert)[0]
        y = directions(bank.series[:, 25::5, :3].flatten(0, 1)).view(-1, 4)
    arms = {"baseline": arm(head, "blind"), **{k: arm(head, k) for k in MODES}}
    for name in arms:
        (out / name).mkdir()
    models = {k: fit(out, arms[k], x, base, visual, y) for k in MODES}
    if len({(m["initial"], m["draws"]) for m in models.values()}) != 1:
        raise ValueError("Unmatched initializations or batches")
    lock = dict(
        policy=digest(policy),
        encoder=fingerprint(encoder),
        head=fingerprint(head),
        models=models,
        hashes={k: fingerprint(m) for k, m in arms.items()},
        windows=len(y),
    )
    save(out, "lock", lock)
    return arms, lock


@torch.inference_mode()
def replay(
    root: Path,
    out: Path,
    encoder: Dynamics,
    arms: dict[str, Optic],
    datasets: dict[str, tuple[Bank, Tensor]],
    previous: dict,
) -> dict:
    banks = {k: b for k, (b, _) in datasets.items()}
    extra = {
        k: torch.cat([compass_inputs(b.series[:, :21], encoder)[0][:, 174:], v.flatten(1)], 1)
        for k, (b, v) in datasets.items()
    }
    data = compare_streams(
        out, {k: (encoder, m) for k, m in arms.items()}, banks, True, extra=extra
    )
    climbs: dict = {}
    checks = {}
    for name, bank in banks.items():
        scores = data["scores"][name]
        filename = name + "-attention.jsonl"
        old = aligned(
            root / "compass32-01/trained" / filename,
            previous["progress"]["scores"][name]["trained"]["trace"],
        )
        climbs[name] = {}
        for key in arms:
            rows = aligned(out / key / filename, scores[key]["trace"], old)
            if key == "baseline" and rows != old:
                raise ValueError("Changed prior predictions")
            climbs[name][key] = climb_breakdown(rows)
        checks[name] = all(
            forecast_gate(
                name,
                scores["flow"],
                scores["baseline"],
                scores[k],
                climbs[name]["flow"],
                len(set(bank.flights)),
            )
            and all(
                scores["flow"][m]["changed"]["correct"] > scores[k][m]["changed"]["correct"]
                for m in ("fixed", "adaptive")
            )
            for k in ("blind", "rotation")
        )
    if data["n"] != 648:
        raise ValueError("Incomplete forecasts")
    return dict(progress=dict(stage="Complete", **data), climbs=climbs, checks=checks)


def compare_geometry(result: dict, previous: dict) -> None:
    """Require exact control traces and a strict change gain over the directional mask."""
    for key, scores in result["progress"]["scores"].items():
        old = previous["progress"]["scores"][key]
        if any(scores[k] != old[k] for k in ("baseline", "blind", "rotation")):
            raise ValueError("Non-visual controls must reproduce exactly")
        for m in ("fixed", "adaptive"):
            a, b = scores["flow"][m], old["flow"][m]
            if a["correct"] < b["correct"] or a["changed"]["correct"] <= b["changed"]["correct"]:
                result["checks"][key] = False


def study(root: Path, grid: Path, out: Path, *, directional: Path | None = None) -> None:
    out.mkdir(exist_ok=False)
    progress(out, stage="Checking sources")
    prior = root / "compass32-01"
    policy = SPEC if directional is None else SPEC.with_name("flight-transverse.json")
    cfg = json.loads(policy.read_bytes())
    if directional is not None and digest(directional / "results.json") != cfg["directional"]:
        raise ValueError("Changed directional comparison")
    if (
        digest(prior / "lock.json") != cfg["reference"]
        or digest(prior / "results.json") != cfg["traces"]
        or digest(grid / "catalog.json") != cfg["catalog"]
    ):
        raise ValueError("Changed prior or camera cache")
    audit(root / "euroc", root / "external/eth-imu")
    catalog = json.loads((grid / "catalog.json").read_bytes())
    if {k: v for k, v in catalog.items() if k != "records"} != manifest(root):
        raise ValueError("Changed camera selection")
    lock = json.loads((prior / "lock.json").read_bytes())
    _, encoder = initialize(root)
    if fingerprint(encoder) != lock["encoder"] or digest(REFERENCE) != lock["policy"]:
        raise ValueError("Changed encoder or training policy")
    head = heads(root, prior, lock)["trained"]
    axis = calibrate([(t.velocity, t.attitude) for t in euroc(root, TRAIN).values()])
    bank, visual = cohort(root, grid, catalog, TRAIN, axis)
    arms, meta = train(out, bank, visual, encoder, head, policy)
    datasets = {
        k: cohort(root, grid, catalog, keys, axis)
        for k, keys in (("euroc", TEST), ("development", VALIDATION))
    }
    previous = json.loads((prior / "results.json").read_bytes())
    result = replay(root, out, encoder, arms, datasets, previous)
    if (
        meta["encoder"] != fingerprint(encoder)
        or meta["head"] != fingerprint(head)
        or meta["policy"] != digest(policy)
        or meta != json.loads((out / "lock.json").read_bytes())
        or any(meta["hashes"][k] != fingerprint(m) for k, m in arms.items())
        or any(meta["models"][k]["sha"] != digest(out / k / "correction.pt") for k in MODES)
    ):
        raise ValueError("Changed study")
    if directional is not None:
        compare_geometry(result, json.loads((directional / "results.json").read_bytes()))
    save(out, "results", dict(**result, weights=meta, deployed=False))
    save(out, "progress", result["progress"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("root", "grid", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--directional", type=Path, help="Prior motion study for a transverse comparison"
    )
    args = cli.parse_args()
    torch.set_num_threads(2)
    study(args.root, args.grid, args.out, directional=args.directional)
