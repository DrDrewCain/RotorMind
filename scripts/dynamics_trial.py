"""How much flight state is recoverable and how much motion can be predicted?"""

from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple
import argparse
import json
import numpy as np
import torch
from torch import Tensor
from src.world.jepa import ema_update, frozen_copy, effective_rank
from .axis_flight import AxisForecast, OFFSETS
from .flight_dynamics import Dynamics, loss, observed_actions, probe, velocity_metrics
from .flight_recall import report
from .inertial_replay import audit as audit_eth
from .px4_trial import audit, clock, verify_windows
from .recorded_eval import TRAIN, VALIDATION, TEST, rotation_matrix
from .recorded_words import digest
from .sequence_trial import references
from .swarm_field import restore, MODELS
from .tilt_trial import euroc
from .tilt_flight import calibrate, px4_normal
from .train_flight import directions
from .turn_trial import save
from .world_adapter import fingerprint
from .diagnose_recorded import summary

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/dynamics-policy.json"
SEED = 8311


class Bank(NamedTuple):
    series: Tensor
    command: Tensor
    flights: list[str]


def pack(parts: dict[str, tuple[Tensor, Tensor]]) -> Bank:
    return Bank(
        torch.cat([x[0] for x in parts.values()]),
        torch.cat([x[1] for x in parts.values()]),
        [k for k, (x, _) in parts.items() for _ in range(len(x))],
    )


def eth(root: Path, keys: tuple[str, ...], axis: Tensor) -> Bank:
    parts = {}
    for key, t in euroc(root, keys).items():
        v = t.velocity
        up = (t.attitude @ axis)[:, [0, 2, 1]] * v.new_tensor([1, 1, -1])
        ids = torch.arange(200, len(v) - 200, 10 if keys == TRAIN else 200)
        series = torch.cat([v, up], 1)[ids[:, None] + torch.arange(-20, 21) * 10]
        parts[key] = (series, v.new_zeros(len(series), 4, 25))
    return pack(parts)


def px(folder: Path, keys: dict[str, np.ndarray]) -> Bank:
    parts = {}
    for key, a in keys.items():
        with np.load(folder / "data/flights" / (key + ".npz"), allow_pickle=False) as f:
            v, t, _ = clock(f["velocity_timestamp_us"], f["velocity_value"], a)
            qt, q = f["attitude_timestamp_us"], f["attitude_value"]
            n, valid = px4_normal(qt, q, a[:, None] + np.arange(-20, 21) * 50000)
            history = v[t[:, None] + torch.arange(-20, 21) * 10]
            thrust, torque = [
                observed_actions(f[k + "_timestamp_us"], f[k + "_value"], a)
                for k in ("thrust", "torque")
            ]
            # Project logged torque using only the issue orientation, never future attitude.
            rot = rotation_matrix(
                torch.tensor(q[qt.searchsorted(a, side="right") - 1], dtype=torch.float32)
            )
            moment = (torque[:, :, :3] @ rot.transpose(1, 2))[:, :, [1, 2, 0]] * v.new_tensor(
                [1, -1, -1]
            )
            mask = (thrust[:, :, 3] * torque[:, :, 3] * valid[:, 20:21]).unsqueeze(2)
            u = torch.cat([moment * 10, thrust[:, :, 2:3] * 2, mask], 2) * mask
            parts[key] = (torch.cat([history, n], 2), u.reshape(len(a), 4, 25))
    return pack(parts)


def data(root: Path) -> tuple[list[Bank], list[Bank], list[Bank]]:
    folder = root / "external/px4forecast"
    groups = audit(folder)
    verify_windows(root, groups)
    audit_eth(root / "euroc", root / "external/eth-imu")
    axis = calibrate([(t.velocity, t.attitude) for t in euroc(root, TRAIN).values()])
    train = [eth(root, TRAIN, axis), px(folder, groups["train"])]
    dev = [eth(root, VALIDATION, axis), px(folder, groups["validation"])]
    test = [eth(root, TEST, axis), px(folder, groups["test"])]
    if [len(b.flights) for b in train + dev + test] != [13613, 18552, 200, 4940, 448, 3630]:
        raise ValueError("Changed flight splits")
    return train, dev, test


@torch.no_grad()
def dev_scores(model: Dynamics, b: Bank) -> tuple[float, dict]:
    v = b.series[:, 20::5, :3]
    preds = torch.cat([model(h) for h in b.series[:, :21].split(512)])
    relative = (preds - v[:, 1:]).square().sum() / (v[:, 1:] - v[:, :1]).square().sum()
    return float(relative), velocity_metrics(v[:, 0], v[:, -1], preds[:, -1])


def fit(train: list[Bank], dev: list[Bank]) -> tuple[Dynamics, int]:
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Dynamics()
    teacher = frozen_copy(model.encoder)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24 * 64)
    best = float("inf")
    report(
        epoch=0,
        arm="motion latent",
        seed=SEED,
        train=sum(len(b.flights) for b in train),
        validation=sum(len(b.flights) for b in dev),
    )
    for step in range(1, 25):
        model.train()
        for _ in range(64):
            pairs = []
            for b in train:
                idx = torch.randint(len(b.series), (96,), generator=rng)
                mask = torch.rand(96, 1, 1, generator=rng) < 0.5
                pairs.append((b.series[idx], b.command[idx] * mask))
            cost = loss(
                model, teacher, torch.cat([v for v, _ in pairs]), torch.cat([u for _, u in pairs])
            )
            opt.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            ema_update(teacher, model.encoder, 0.99)
        model.eval()
        values = [dev_scores(model, b) for b in dev]
        avg = sum(v for v, _ in values) / len(values)
        report(
            epoch=step,
            epochs=24,
            one_second=sum(m["accuracy"] for _, m in values) / 2,
            macro=sum(m["macroRecall"] for _, m in values) / 2,
            relative_error=avg,
            by_source=[(r, m["accuracy"]) for r, m in values],
        )
        if avg < best:
            best, selected, chosen = avg, step, deepcopy(model)
    report(selected=selected)
    return chosen, selected


def resample(flights: list[str], target: Tensor, current: Tensor, pred: Tensor) -> list[float]:
    """Percentile interval for reduction in squared error, sampling whole flights."""
    a = (current - target).square().sum(1).double().numpy()
    b = (pred - target).square().sum(1).double().numpy()
    _, ids = np.unique(flights, return_inverse=True)
    counts = np.column_stack([np.bincount(ids, weights=s) for s in (a, b)])
    if len(counts) < 2 or not a.sum():
        return []
    picks = np.random.default_rng(555).integers(len(counts), size=(5000, len(counts)))
    before, after = counts[picks].sum(1).T
    keep = before > 0
    return [float(x) for x in np.quantile(1 - after[keep] / before[keep], [0.025, 0.975])]


def rotate_actions(u: Tensor, flights: list[str]) -> Tensor:
    out = torch.empty_like(u)
    for name in sorted(set(flights)):
        ids = torch.tensor([i for i, k in enumerate(flights) if k == name])
        out[ids] = u[ids].roll(len(ids) // 2, 0)
    return out


def horizons(b: Bank, pred: Tensor) -> list[dict]:
    now = b.series[:, 20, :3]
    results = []
    for i, v in enumerate(pred.unbind(1)):
        y = b.series[:, 25 + 5 * i, :3]
        results.append(
            dict(
                ms=(i + 1) * 250,
                **velocity_metrics(now, y, v),
                skill_interval=resample(b.flights, y, now, v),
            )
        )
    return results


def state_features(s: Tensor) -> dict[str, Tensor]:
    v = s[:, 20, :3]
    a = (v - s[:, 16, :3]) * 5
    lateral = (v[:, 0] * a[:, 2] - v[:, 2] * a[:, 0]) / v[:, [0, 2]].norm(dim=1).clamp_min(0.25)
    return dict(
        velocity=v, acceleration=a, lateral=lateral[:, None], speed=v.norm(dim=1, keepdim=True)
    )


def state_probes(x: Tensor, q: Tensor, train: Bank, test: Bank) -> dict:
    ys = state_features(train.series)
    out = {}
    for k, y in state_features(test.series).items():
        p = probe(x, ys[k], q)
        error = (y - p).square().sum(1)
        stats = dict(
            r2=float(1 - error.sum() / (y - y.mean(0)).square().sum()),
            rmse=float(error.mean().sqrt()),
        )
        if k == "velocity":
            stats.update(summary(directions(y), directions(y), directions(p)))
        out[k] = stats
    return out


def latent(net: AxisForecast, bank: Bank) -> tuple[Tensor, Tensor, Tensor]:
    outputs = [net.forecast(h[:, [20 + i for i in OFFSETS], :3], 4) for h in bank.series.split(512)]
    return (
        torch.cat([o[0] for o in outputs]).flatten(1),
        torch.cat([o[1] for o in outputs]).flatten(2),
        torch.cat([o[2] for o in outputs]),
    )


def start(net: Dynamics, bank: Bank) -> Tensor:
    from .flight_dynamics import inputs

    return torch.cat([net.encoder(inputs(h[:, :21])) for h in bank.series.split(512)])


def confirm(root: Path, name: str, b: Bank, labels: Tensor) -> None:
    refs = references(root, name)
    counts: dict[str, int] = {}
    now = directions(b.series[:, 20, :3])
    y = directions(b.series[:, -1, :3])
    for i, key in enumerate(b.flights):
        tick = counts.get(key, 0)
        r = refs[key][tick]
        if (r["t"], r["now"], r["actual"], r["fixed"]) != (
            tick,
            int(now[i]),
            int(y[i]),
            int(labels[i]),
        ):
            raise ValueError("Benchmark or JEPA scores changed")
        counts[key] = tick + 1
    if counts != {k: len(v) for k, v in refs.items()}:
        raise ValueError("Missing forecast")


def score_paths(out: Path, name: str, b: Bank, net: Dynamics) -> tuple[dict, dict]:
    from .flight_dynamics import online

    h = b.series[:, :21]
    now = h[:, -1, :3]
    y = b.series[:, 25::5, :3]
    raw = net(h)
    preds = dict(
        persistence=now[:, None].expand_as(raw),
        route_free=raw,
        adaptive=online(now, y, raw, b.flights),
    )
    if not torch.equal(net(h), raw):
        raise ValueError("Nondeterministic replay")
    if name == "px4":
        preds["offline_actions"] = net.conditional(h, b.command)
        preds["offline_shifted"] = net.conditional(h, rotate_actions(b.command, b.flights))
    scores = {k: horizons(b, v) for k, v in preds.items()}
    for arm, stats in scores.items():
        a = stats[-1]
        report(dataset=f"{name} / {arm}", n=len(h), accuracy=a["accuracy"], changed=a["changed"])
    path = out / (name + ".npz")
    np.savez_compressed(
        path,
        flights=np.array(b.flights),
        now=now.numpy(),
        target=y.numpy(),
        **{k: v.numpy() for k, v in preds.items()},
    )
    return scores, dict(
        trace=digest(path),
        recordings=len(set(b.flights)),
        updates=len(b.flights) - len(set(b.flights)),
    )


@torch.no_grad()
def evaluate(root: Path, out: Path, train: list[Bank], test: list[Bank]) -> None:
    spec = json.loads((out / "selection.json").read_bytes())
    if spec["policy"] != digest(POLICY) or digest(out / "dynamics.pt") != spec["sha"]:
        raise ValueError("Selection changed")
    net = Dynamics().eval().requires_grad_(False)
    net.load_state_dict(torch.load(out / "dynamics.pt", weights_only=True, map_location="cpu"))
    base = restore(root)["natural"]
    torch.manual_seed(SEED)
    random = AxisForecast().eval()
    stats = {}
    for name, t, b in zip(["euroc", "px4"], train, test, strict=True):
        x, p, _ = latent(base, t)
        q, r, logits = latent(base, b)
        confirm(root, name, b, logits[:, -1].argmax(1))
        tests = {
            "jepa": (x, q),
            "random": (latent(random, t)[0], latent(random, b)[0]),
            "shifted": (x, rotate_actions(q, b.flights)),
            "dynamics": (start(net, t), start(net, b)),
        }
        readouts = {
            k: dict(rank=effective_rank(z), probes=state_probes(a, z, t, b))
            for k, (a, z) in tests.items()
        }
        scores, extra = score_paths(out, name, b, net)
        now = directions(b.series[:, 20, :3])
        scores["native"] = [
            summary(directions(b.series[:, 25 + i * 5, :3]), now, logits[:, i].argmax(1))
            for i in range(4)
        ]
        scores["forecast_probe"] = horizons(
            b,
            torch.stack(
                [probe(p[:, i], t.series[:, 25 + 5 * i, :3], r[:, i]) for i in range(4)], 1
            ),
        )
        if name == "px4":
            extra["action_availability"] = float(b.command[:, :, 4::5].mean())
            extra["action_effect_interval"] = resample(
                b.flights,
                b.series[:, -1, :3],
                net(b.series[:, :21])[:, -1],
                net.conditional(b.series[:, :21], b.command)[:, -1],
            )
        stats[name] = dict(scores=scores, state=readouts, **extra)
    if fingerprint(net) != spec["hash"] or fingerprint(base) != MODELS["natural"]:
        raise ValueError("Model changed")
    save(
        out,
        "results",
        dict(
            **spec,
            transfer=digest(POLICY.with_name("dynamics-transfer.json")),
            stats=stats,
            base=MODELS["natural"],
            deployed=False,
            confirmatory=False,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=["train", "score", "all"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(2)
    train, dev, test = data(args.root)
    out = args.out
    if args.mode != "score":
        out.mkdir(exist_ok=False)
        net, epoch = fit(train, dev)
        torch.save(net.state_dict(), out / "dynamics.pt")
        save(
            out,
            "selection",
            dict(
                epoch=epoch,
                policy=digest(POLICY),
                sha=digest(out / "dynamics.pt"),
                hash=fingerprint(net),
                parameters=sum(p.numel() for p in net.parameters()),
            ),
        )
    if args.mode != "train":
        evaluate(args.root, out, train, test)


if __name__ == "__main__":
    main()
