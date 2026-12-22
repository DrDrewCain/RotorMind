"""Paired JEPA training on real flights with and without additional measured climbs."""

from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Iterator
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from src.world.jepa import ema_update, frozen_copy
from .diagnose_recorded import summary
from .dronepropa import corpus
from .flight_jepa import Batch, MotionJEPA, load_shadow, observation, objective
from .flight_recall import HZ, report
from .freestyle_replay import CHECKPOINT
from .recall_logs import training, held
from .recorded_words import digest
from .train_flight import directions
from .world_adapter import fingerprint

ARMS = ("now", "jepa", "control", "control_online", "fixed", "adaptive")
EPOCHS = 40


def pairs(b: Tensor, stride: int) -> Batch:
    if (
        stride not in (1, HZ)
        or b.ndim != 2
        or b.size(1) != 6
        or len(b) <= 2 * HZ
        or not b.isfinite().all()
    ):
        raise ValueError("Need a complete position and velocity stream")
    i = torch.arange(HZ, len(b) - HZ, stride)

    def state(t: Tensor) -> Tensor:
        return torch.cat([b[t], b[(t - 3).clamp_min(0), 3:]], 1)

    a = state(i)
    return observation(state(i - HZ), a), observation(a, state(i + HZ))


def combine(items: list[Tensor], stride: int) -> Batch:
    data = [pairs(b, stride) for b in items]
    return torch.cat([x for x, _ in data]), torch.cat([y for _, y in data])


def train(groups: list[Batch], dev: Batch, extra: bool) -> tuple[MotionJEPA, int]:
    base, pilots, added = groups
    supplement = added if extra else base
    labels = directions(supplement[1][:, 0])
    rare = torch.where((labels == 3) | (labels == 4))[0]
    if len(rare) == 0:
        raise ValueError("No vertical flight examples")
    torch.manual_seed(1819)
    model = MotionJEPA()
    teacher = frozen_copy(model.encoder).eval()
    rng = torch.Generator().manual_seed(1819)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS * 48)
    high = -1.0
    selected = 0
    x, y = dev
    current, actual = directions(x[:, 0]), directions(y[:, 0])
    report(
        extra=extra,
        epoch=0,
        train=sum(len(t[0]) for t in groups[: 3 if extra else 2]),
        validation=len(x),
    )

    def draw(g: Batch, n: int) -> Tensor:
        return torch.randint(len(g[0]), (n,), generator=rng)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for _ in range(48):
            k = rare[torch.randint(len(rare), (24,), generator=rng)]
            a, b, c = draw(base, 96), draw(pilots, 48), torch.cat([draw(supplement, 24), k])
            u, v = (torch.cat([base[i][a], pilots[i][b], supplement[i][c]]) for i in range(2))
            optim.zero_grad(set_to_none=True)
            loss = objective(model, teacher, u, v, 0.2, True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optim.step()
            decay.step()
            ema_update(teacher, model.encoder, 0.99)
        model.eval()
        with torch.no_grad():
            d = summary(actual, current, model(x).argmax(1))
        change = d["changed"]["correct"] / d["changed"]["n"]
        rank = d["accuracy"] + 0.25 * (d["macroRecall"] + change)
        report(
            extra=extra,
            epoch=epoch,
            epochs=EPOCHS,
            one_second=d["accuracy"],
            changes=change,
            macro=d["macroRecall"],
            climb=[d["climbsCorrect"], d["climbs"]],
        )
        if rank > high:
            high, selected = rank, epoch
            state = deepcopy(model.state_dict())
    model.load_state_dict(state)
    report(selected=selected, extra=extra)
    return model.requires_grad_(False), selected


def online(net: MotionJEPA, x: Tensor, y: Tensor) -> Iterator[Tensor]:
    """A fresh readout copy for every flight, updated only after yielding."""
    if net.training or len(x) != len(y):
        raise ValueError("Expected evaluation mode and matched observations")
    heads = deepcopy(net.experts).requires_grad_(True)
    with torch.no_grad():
        future = net.forecast(x)[1]
    for i, h in enumerate(future):
        index = int(x[i, 0].abs().max() >= 0.25)
        layer = heads[index]
        layer.zero_grad(set_to_none=True)
        logits = layer(h)[:7]
        yield logits.detach().softmax(0)
        F.cross_entropy(logits[None], y[i : i + 1]).backward()
        nn.utils.clip_grad_norm_(layer.parameters(), 1.0, error_if_nonfinite=True)
        with torch.no_grad():
            for p in layer.parameters():
                if p.grad is None:
                    raise ValueError("Missing readout gradient")
                p.add_(p.grad, alpha=-0.02)


def predict(nets: list[MotionJEPA], track: Tensor, key: str) -> list[dict]:
    old, control, net = nets
    x, y = pairs(track, HZ)
    now, actual = directions(x[:, 0]), directions(y[:, 0])
    with torch.no_grad():
        jepa, ref, fixed = (m(x).argmax(1) for m in nets)
    rows = []
    for i, (a, b) in enumerate(
        zip(online(control, x, actual), online(net, x, actual), strict=True)
    ):
        rows.append(
            dict(
                file=key,
                t=i,
                now=int(now[i]),
                jepa=int(jepa[i]),
                control=int(ref[i]),
                fixed=int(fixed[i]),
                control_online=int(a.argmax()),
                adaptive=int(b.argmax()),
                probabilities=b.tolist(),
                actual=int(actual[i]),
            )
        )
    return rows


def assess(rows: list[dict]) -> dict:
    def col(k: str) -> Tensor:
        return torch.tensor([e[k] for e in rows])

    now, y = col("now"), col("actual")
    d: dict = {}
    for k in ARMS:
        r = summary(y, now, col(k))
        r["false_climbs"] = r["predictedClimbs"] - r["climbsCorrect"]
        d[k] = r

    def passed(m: dict) -> bool:
        c = m["changed"]
        return bool(
            m["accuracy"] >= 0.9
            and m["macroRecall"] >= 0.9
            and c["n"]
            and c["correct"] >= 0.9 * c["n"]
            and m["climbsCorrect"] >= 0.9 * m["climbs"]
        )

    n = d["adaptive"]
    d["metrics_passed"] = (
        passed(n)
        and passed(d["fixed"])
        and n["correct"] >= max(d[k]["correct"] for k in ("fixed", "now", "control_online"))
    )
    d["enough_support"] = (
        len({e["file"].split("/")[0] for e in rows}) >= 10
        and n["n"] >= 500
        and n["changed"]["n"] >= 100
        and n["climbs"] >= 30
    )
    return d


def run(root: Path, parent: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    if digest(parent) != CHECKPOINT:
        raise ValueError("Invalid comparison JEPA")
    known = torch.load(parent, weights_only=True, map_location="cpu")["hashes"]
    original = load_shadow(parent, root / "euroc")
    d1, unseen, manifest = corpus(root / "external/dronepropa")
    recordings, val = training(root, known)
    recordings.append(list(d1.values()))
    groups = [combine(flight, 1) for flight in recordings]
    dev = combine(val, HZ)
    control, c = train(groups, dev, False)
    model, m = train(groups, dev, True)
    nets = [original, control, model]
    signatures = list(map(fingerprint, nets))
    torch.save(
        dict(
            control=control.state_dict(),
            candidate=model.state_dict(),
            signatures=signatures,
            selected=[c, m],
        ),
        out / "models.pt",
    )
    sets, source = held(root, known)
    sets["dronepropa"] = unseen
    source.update(
        dronepropa=manifest,
        training_labels=[
            torch.bincount(directions(y[:, 0]), minlength=7).tolist() for _, y in groups
        ],
    )
    (out / "sources.json").write_text(json.dumps(source, indent=2))
    results = {}
    for name, group in sets.items():
        rows: list[dict] = []
        for k, b in group.items():
            r = predict(nets, b, k)
            if r != predict(nets, b, k):
                raise ValueError("Changed predictions")
            rows.extend(r)
        if (
            len(rows)
            != {"euroc": 448, "zurich": 590, "nus": 366, "blackbird": 149, "dronepropa": 729}[name]
        ):
            raise ValueError("Missing decisions")
        if signatures != list(map(fingerprint, nets)):
            raise ValueError("Fixed weights changed")
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(e, allow_nan=False) + "\n" for e in rows)
        )
        results[name] = assess(rows)
        a = results[name]["adaptive"]
        report(
            dataset=name,
            n=a["n"],
            accuracy=a["accuracy"],
            changed=a["changed"],
            climb=[a["climbsCorrect"], a["climbs"]],
        )
    passed = (
        all(r["metrics_passed"] for r in results.values())
        and results["dronepropa"]["enough_support"]
    )
    result = dict(
        scores=results,
        passed=passed,
        selected=[c, m],
        signatures=signatures,
        repeat_identical=True,
        deployed=False,
    )
    (out / "results.tmp").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "results.tmp").replace(out / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
