"""Train a sparse flight dynamics readout on simulator tracks, without changing dispatch."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .flight_orders import assess_orders, fit_orders

FIELDS = "t x y z yaw vx vy vz charge stage tx ty tz".split()
ACTIONS = ["hold", "east", "west", "climb", "descend", "south", "north"]
INPUTS = 66
HIDDEN = 64
OUTPUTS = 10


def directions(v: torch.Tensor) -> torch.Tensor:
    magnitude, axis = v.abs().max(1)
    sign = v.gather(1, axis[:, None]).flatten() < 0
    return torch.where(magnitude < 0.25, 0, 1 + 2 * axis + sign.long())


def examples(track: torch.Tensor, scale: float, sensors: torch.Tensor, *, motion_only: bool = False) -> tuple[torch.Tensor, ...]:
    """Use current and past telemetry only. Labels come from t+1."""
    if not 0 < scale <= 1 or track.ndim != 2 or track.size(1) != len(FIELDS) or len(track) < 3:
        raise ValueError("Invalid track dimensions or scale")
    if not track[:, :10].isfinite().all() or (track[:, 0].diff() - 1).abs().max() > 0.03:
        raise ValueError("Expected finite telemetry at one-second intervals")
    if sensors.shape != (len(track), 33) or not sensors.isfinite().all():
        raise ValueError("Missing instruments")
    if motion_only:
        track = track.clone()
        track[:, 8:10] = 0
        track[:, 10:] = torch.nan
        sensors = sensors.clone()
        sensors[:, 3:] = 0
    previous, current, future = track[:-2], track[1:-1], track[2:]
    pos = current[:, 1:4]
    velocity = current[:, 5:8] / scale
    goal = current[:, 10:13]
    known = goal.isfinite().all(1, keepdim=True)
    gap = torch.where(known, (goal - pos) / scale, 0.0)
    distance = gap.norm(dim=1, keepdim=True)
    # A short accelerometer window distinguishes cruising from the start of a turn.
    sample = sensors[1:-1]
    accel = (velocity - sample[:, :3] / scale) / 0.75
    horizontal = velocity[:, [0, 2]]
    horizontal_gap = gap[:, [0, 2]]
    speed = horizontal.norm(dim=1, keepdim=True)
    remaining = horizontal_gap.norm(dim=1, keepdim=True)
    closing = (horizontal * horizontal_gap).sum(dim=1, keepdim=True) / remaining.clamp_min(0.01)
    stopping_margin = remaining - speed.square() / 10
    vertical_margin = gap[:, 1:2].abs() - velocity[:, 1:2].square() / 10
    features = torch.cat(
        (
            velocity / 10,
            (current[:, 5:8] - previous[:, 5:8]) / (scale * 5),
            ((pos - previous[:, 1:4]) / scale - velocity) / 3,
            gap / distance.clamp_min(0.01),
            gap.sign() * gap.abs().log1p() / 6,
            (gap / 10).clamp(-1, 1),
            known.float(),
            (distance / 30).clamp_max(1),
            current[:, 2:3] / (scale * 100),
            current[:, 8:9] / 100,
            torch.full_like(distance, scale),
            (goal - previous[:, 10:13]).abs().gt(0.01).any(1, keepdim=True).float(),
            accel.clamp(-1, 1),
            sample[:, 3:7],
            velocity.abs() / 10,
            speed / 15,
            (remaining / 10).clamp_max(1),
            closing / 15,
            (stopping_margin / 5).clamp(-1, 1),
            (vertical_margin / 5).clamp(-1, 1),
            (remaining < 0.01).float(),
            sample[:, 7:9] / torch.tensor([3.0, 1.0]),
            sample[:, 9:],
        ),
        1,
    )
    if motion_only:
        features[:, 20] = 0  # No absolute altitude or site origin.
    target = (future[:, 1:4] - pos) / scale
    label = directions(future[:, 5:8] / scale)
    return features, velocity, target, label


def local_frame(
    x: torch.Tensor, velocity: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Share motion examples across compass headings, keeping altitude vertical."""
    planar = velocity[:, [0, 2]]
    fallback = torch.where(x[:, 49:50] > 0, x[:, [46, 48]], x[:, [9, 11]])
    heading = torch.where(planar.abs().amax(1, keepdim=True) >= 0.25, planar, fallback)
    flip = heading[:, 0].abs() < heading[:, 1].abs()
    axes = torch.stack(
        (flip.long() * 2, torch.ones_like(flip, dtype=torch.long), (~flip).long() * 2), 1
    )
    signs = torch.ones_like(velocity)
    signs[:, [0, 2]] = torch.where(heading < 0, -1.0, 1.0)
    signs = signs.gather(1, axes)
    rotated = x.clone()
    for start in (0, 3, 6, 9, 12, 15, 24, 31, 46):
        values = x[:, start : start + 3].gather(1, axes)
        rotated[:, start : start + 3] = values if start == 31 else values * signs
    return rotated, axes, signs


def local_actions(axes: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    positive = 1 + axes * 2
    actions = torch.stack((positive + (signs < 0).long(), positive + (signs > 0).long()), 2)
    return F.pad(actions.flatten(1), (1, 0))


def load(folder: Path, *, motion_only: bool = False) -> tuple[tuple[torch.Tensor, ...], dict[str, str], list[dict]]:
    tensors = []
    digests: dict[str, str] = {}
    audits = []
    for file in sorted(folder.glob("drone-*.json.gz")):
        data = json.loads(gzip.decompress(file.read_bytes()))
        meta = data["meta"]
        if meta["trackFields"] != FIELDS or meta["machine"] != "drone" or meta["sample"] != 1:
            raise ValueError("Bad flight schema")
        if "audit" in data:
            audits.append(
                {
                    **data["audit"],
                    "site": meta["city"] or meta["kind"],
                    "seed": meta["seed"],
                    "weather": meta["weather"],
                    "track_lengths": [len(row) for row in data["tracks"].values()],
                }
            )
        # Generated landscapes use metres. Only mapped cities scale motion.
        scale = meta["metresToWorld"]
        key = f"{meta['city'] or meta['kind']}/{meta['seed']}"
        digest = sha256(json.dumps(data["tracks"], sort_keys=True).encode()).hexdigest()
        if key in digests or digest in digests.values():
            raise ValueError("Duplicate flight")
        digests[key] = digest
        if not data["tracks"] or data["tracks"].keys() != data["instruments"].keys():
            raise ValueError("Mismatched drone identifiers")
        readings = torch.tensor(list(data["instruments"].values()), dtype=torch.float32)
        if readings.ndim != 3 or readings.size(-1) != 29:
            raise ValueError("Invalid flight instruments")
        # Count elapsed idle samples, including the current one. A drone that has
        # finished scanning is more likely to leave than one that just arrived.
        active = readings[:, :, 4].amax(0)
        elapsed = torch.arange(len(active))
        idle = elapsed - (elapsed * active).cummax(0).values + (active.cumsum(0) == 0).float()
        fleet = torch.stack(
            (
                idle.clamp_max(6) / 6,
                readings[:, :, 5].mean(0),
                readings[:, :, 3].amax(0),
                readings[:, :, 3].amin(0),
            ),
            dim=1,
        )
        for drone, track in data["tracks"].items():
            personal = torch.tensor(data["instruments"][drone], dtype=torch.float32)
            sensors = torch.cat((personal[:, :9], fleet, personal[:, 9:]), 1)
            tensors.append(
                examples(torch.from_numpy(np.asarray(track, dtype=np.float32)), scale, sensors, motion_only=motion_only)
            )
    if not tensors:
        raise ValueError(f"No tracks in {folder}")
    return tuple(torch.cat(z) for z in zip(*tensors)), digests, audits


def expert() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(INPUTS, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, OUTPUTS),
    )


def routes(v: torch.Tensor) -> list[torch.Tensor]:
    moving = v.abs().amax(1) >= 0.25
    return [(~moving).nonzero().flatten(), moving.nonzero().flatten()]


@torch.no_grad()
def evaluate(nets: nn.ModuleList, batch: tuple[torch.Tensor, ...]) -> dict:
    x, v, target, label = batch
    x, axes, signs = local_frame(x, v)
    pred = torch.empty(len(x), OUTPUTS)
    for net, ids in zip(nets, routes(v), strict=True):
        pred[ids] = net(x[ids])
    action = local_actions(axes, signs).gather(1, pred[:, :7].argmax(1, keepdim=True)).flatten()
    displacement = torch.zeros_like(v).scatter(1, axes, pred[:, 7:] * signs) + v
    same = directions(v)
    groups = {
        "all": torch.ones_like(label, dtype=torch.bool),
        "moving": label != 0,
        "changed": label != same,
        "hold": label == 0,
        "starting": (label != 0) & (same == 0),
        "stopping": (label == 0) & (same != 0),
        "turning": (label != same) & (same != 0) & (label != 0),
    }
    groups.update({name: label == i for i, name in enumerate(ACTIONS)})
    result: dict = {}
    for group, mask in groups.items():
        if not mask.any():
            continue

        def score(choice: torch.Tensor, movement: torch.Tensor) -> dict:
            error = (movement[mask] - target[mask]).norm(dim=1)
            return {
                "action": float((choice[mask] == label[mask]).double().mean()),
                "within_metre": float((error <= 1).double().mean()),
                "mean_metres": float(error.mean()),
            }

        result[group] = {
            "count": int(mask.sum()),
            "constant_velocity": score(same, v),
            "learned": score(action, displacement),
        }
    result["confusion"] = torch.bincount(label * 7 + action, minlength=49).reshape(7, 7).tolist()
    return result


def run(root: Path, epochs: int, output: Path, transition_weight: float = 3.25, motion_only: bool = False) -> None:
    if not 1 <= transition_weight <= 20:
        raise ValueError("Transition weight must be between 1 and 20")
    if not 1 <= epochs <= 200:
        raise ValueError("Invalid epoch count")
    torch.set_num_threads(2)
    torch.manual_seed(227)
    output.mkdir(parents=True, exist_ok=False)
    train, seen, _ = load(root / "train", motion_only=motion_only)
    valid, held, _ = load(root / "validation", motion_only=motion_only)
    fit_flight(root, output, epochs, train, valid, seen, held, transition_weight, motion_only)


def fit_flight(
    root: Path, output: Path, epochs: int, train: tuple[torch.Tensor, ...], valid: tuple[torch.Tensor, ...],
    seen: dict[str, str], held: dict[str, str], transition_weight: float, motion_only: bool, *, inertial: bool = False, balanced: bool = False,
) -> None:
    if seen.keys() & held.keys() or set(seen.values()) & set(held.values()):
        raise ValueError("Training and validation overlap")
    nets = nn.ModuleList([expert(), expert()])
    params = torch.optim.AdamW(nets.parameters(), lr=0.004)
    x, v, target, labels = train
    # Count classes before rotating labels into the local frame. Otherwise
    # heading normalization would make a common compass direction look rare.
    frequency = torch.bincount(labels, minlength=len(ACTIONS)).float().clamp_min(1)
    importance = frequency[labels].rsqrt() if balanced else torch.ones_like(labels, dtype=x.dtype)
    importance /= importance.mean()
    x, axes, signs = local_frame(x, v)
    labels = (local_actions(axes, signs) == labels[:, None]).long().argmax(1)
    v = v.gather(1, axes) * signs
    target = target.gather(1, axes) * signs
    domains = routes(v)
    best = -1.0
    history = []
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(params, T_max=epochs, eta_min=0.0003)
    print(
        json.dumps({"epoch": 0, "train": len(x), "validation": len(valid[0]), "epochs": epochs}),
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        for net, idx in zip(nets, domains, strict=True):
            if not len(idx):
                raise ValueError("Empty expert")
            for ids in idx[torch.randperm(len(idx))].split(2048):
                values = net(x[ids])
                classification = F.cross_entropy(values[:, :7], labels[ids], reduction="none")
                transition = labels[ids] != directions(v[ids])
                loss = (importance[ids] * classification * (1 + (transition_weight - 1) * transition.float())).mean()
                loss += 2 * F.smooth_l1_loss(values[:, 7:], target[ids] - v[ids], beta=0.2)
                params.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
                params.step()
        schedule.step()
        stats = evaluate(nets, valid)
        row = {
            "epoch": epoch,
            "epochs": epochs,
            **stats["moving"]["learned"],
            "starting": stats["starting"]["learned"]["action"],
            "changed": stats["changed"]["learned"]["action"],
        }
        objective = row["action"] + row["within_metre"] + row["changed"] * 0.8
        if balanced:
            cm = torch.tensor(stats["confusion"])
            macro = float((2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean())
            row["macro_f1"] = macro
            objective += macro
        history.append(row)
        print(json.dumps(row), flush=True)
        if objective > best:
            best, selected = objective, epoch
            weights = b"".join(
                p.detach().numpy().astype("<f4").tobytes() for p in nets.parameters()
            )
            torch.save(nets.state_dict(), output / "flight.pt")
            (output / "flight.bin").write_bytes(weights)
    nets.load_state_dict(torch.load(output / "flight.pt", weights_only=True))
    orders = None if motion_only else fit_orders(root / "train")
    report: dict = {
        "transition_weight": transition_weight,
        "balanced": balanced,
        "frame": "inertial-v1" if inertial else "motion-only-v1" if motion_only else "intent-v3",
        "orders": orders,
        "validation_orders": assess_orders(root / "validation", orders) if orders else None,
        "actions": ACTIONS,
        "selected": selected,
        "train": seen,
        "validation": held,
        "history": history,
        "sha256": sha256(weights).hexdigest(),
        "validation_metrics": evaluate(nets, valid),
    }
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"selected": selected, "after": report["validation_metrics"]["moving"]["learned"]}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--transition-weight", type=float, default=3.25)
    parser.add_argument("--motion-only", action="store_true", help="Use only past and current kinematics")
    options = parser.parse_args()
    run(options.root, options.epochs, options.output, options.transition_weight, options.motion_only)
