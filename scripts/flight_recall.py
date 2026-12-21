"""Delayed episodic memory for one-second motion forecasts on recorded flights.

Run with the original shadow checkpoint, a local data root as in recall_logs
(Blackbird loader requires h5py) and a new output directory. Observations
are relative. Only completed transitions can enter the memory readout.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .diagnose_recorded import summary
from .flight_jepa import MotionJEPA, load_shadow, observation
from .freestyle_replay import CHECKPOINT
from .pilot_transfer import relative
from .recall_logs import training, held
from .recorded_words import digest
from .train_flight import directions
from .world_adapter import fingerprint

HZ = 20
WINDOW = 120 * HZ
EPOCHS = 32
ARMS = ("now", "jepa", "direct", "sparse", "dense", "adaptive")


@dataclass
class Sample:
    plain: Tensor
    dense: Tensor
    sparse: Tensor
    jepa: Tensor
    now: Tensor
    actual: Tensor


def neighbors(rows: Tensor, t: Tensor, step: int) -> Tensor:
    """Match relative state, optionally emphasizing repeated positions.

    The newest key is one second old. Histories begin with an available
    state at offset zero. Padded entries never receive probability mass.
    """
    if (
        step not in (1, HZ)
        or t.ndim != 1
        or t.dtype != torch.long
        or not len(t)
        or t.min() < HZ
        or t.max() >= len(rows)
    ):
        raise ValueError("Invalid history or sampling step")
    p, v = rows[:, :3], rows[:, 3:]
    past = torch.arange(len(v))
    dv = v - v[(past - 3).clamp_min(0)]
    dv_long = v - v[(past - 12).clamp_min(0)]
    labels = F.one_hot(directions(v), 7).float()
    result = []
    for ids in t.split(128):
        # Each row compares only to completed transitions from its own prefix.
        q = ids[:, None]
        prev = q - torch.arange(HZ, WINDOW + 1, step)
        keys = prev.clamp_min(0)

        def dist(z: Tensor) -> Tensor:
            return (z[keys] - z[q]).square().sum(2)

        scale = 0.15 + 0.08 * v[q].square().sum(2)
        diff = dist(v) + 2 * dist(dv) + 0.25 * dist(dv_long)
        signals = []
        for cost in (diff, diff + 0.5 * dist(p)):
            x = (cost / scale).masked_fill(prev < 0, float("inf"))
            distance, index = x.topk(16, largest=False, sorted=True)
            end = keys.gather(1, index) + HZ
            weights = (-distance).softmax(1)
            mean = (weights[:, :, None] * v[end]).sum(1)
            vote = (weights[:, :, None] * labels[end]).sum(1)
            confidence = torch.stack([distance[:, 0].log1p(), weights[:, 0]], 1)
            signals.extend(
                [
                    relative(torch.stack([mean, v[end[:, 0]], mean - v[ids]], 1))[:, :, :-2],
                    vote.unsqueeze(2),
                    confidence[:, None].expand(-1, 7, -1),
                ]
            )
        result.append(torch.cat(signals, 2))
    return torch.cat(result)


@torch.no_grad()
def encode(net: MotionJEPA, rows: Tensor, stride: int) -> Sample:
    if (
        rows.ndim != 2
        or rows.size(1) != 6
        or len(rows) <= 2 * HZ
        or not rows.isfinite().all()
        or stride not in (1, HZ)
    ):
        raise ValueError("Expected finite 20 Hz position and velocity")
    p, v = rows[:, :3], rows[:, 3:]
    t = torch.arange(HZ, len(v) - HZ, stride)

    def state(idx: Tensor) -> Tensor:
        return torch.cat([rows[idx], v[(idx - 3).clamp_min(0)]], 1)

    obs = observation(state(t - HZ), state(t))
    out = net.forecast(obs)[2]
    prior = out[:, :7].softmax(1)
    now = directions(v[t])
    blocks = [obs, out[:, None, 7:]]
    for lag in (1, 3, 6, 12, 20):
        dv = v[t] - v[t - lag]
        blocks.append(
            torch.stack([dv, (p[t] - p[t - lag]) * (HZ / lag), v[t] + dv * (HZ / lag)], 1)
        )
    x = relative(torch.cat(blocks, 1))
    plain = torch.cat([x, prior[:, :, None], F.one_hot(now, 7).float()[:, :, None]], 2)
    return Sample(
        plain, neighbors(rows, t, 1), neighbors(rows, t, HZ), prior, now, directions(v[t + HZ])
    )


def join(parts: list[Sample]) -> Sample:
    return Sample(*(torch.cat([getattr(s, k) for s in parts]) for k in Sample.__annotations__))


def features(s: Sample, mode: str) -> Tensor:
    if mode == "direct":
        return s.plain
    if mode not in ("dense", "sparse"):
        raise ValueError("Unknown history mode")
    return torch.cat([s.plain, s.dense if mode == "dense" else s.sparse], 2)


def report(**kwargs: object) -> None:
    print(json.dumps(kwargs, allow_nan=False), flush=True)


def train(groups: list[Sample], dev: Sample, memory: bool) -> tuple[nn.Module, int]:
    torch.manual_seed(520)
    mode = "dense" if memory else "direct"
    xdev = features(dev, mode)
    model = nn.Sequential(
        nn.Linear(xdev.size(2), 80), nn.SiLU(), nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * 48)
    rng = torch.Generator().manual_seed(520)
    sample_rng = torch.Generator().manual_seed(521)
    best = -1.0
    selected = 0
    report(epoch=0, memory=memory, train=sum(len(s.now) for s in groups), validation=len(dev.now))
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for _ in range(48):
            x, y = [], []
            for s in groups:
                ix = torch.randint(len(s.now), (96,), generator=rng)
                a = s.plain[ix]
                if memory:
                    mask = torch.rand(96, 1, 1, generator=sample_rng) < 0.5
                    a = torch.cat([a, torch.where(mask, s.dense[ix], s.sparse[ix])], 2)
                x.append(a)
                y.append(s.actual[ix])
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(torch.cat(x)).squeeze(2), torch.cat(y))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            decay.step()
        model.eval()
        with torch.no_grad():
            stats = summary(dev.actual, dev.now, model(xdev).squeeze(2).argmax(1))
        change = stats["changed"]["correct"] / stats["changed"]["n"]
        score = stats["accuracy"] + 0.25 * (stats["macroRecall"] + change)
        report(
            memory=memory,
            epoch=epoch,
            epochs=EPOCHS,
            one_second=stats["accuracy"],
            macro=stats["macroRecall"],
            changes=change,
        )
        if score > best:
            best = score
            selected = epoch
            state = deepcopy(model.state_dict())
    model.load_state_dict(state)
    report(memory=memory, selected=selected)
    return model, selected


def replay(direct: nn.Module, memory: nn.Module, s: Sample) -> Iterator[dict]:
    """Expose the forecast before reading its outcome. Reset mixing weights per flight."""
    with torch.no_grad():

        def prob(net: nn.Module, mode: str) -> Tensor:
            scores: Tensor = net(features(s, mode))
            return scores.squeeze(2).softmax(1)

        plain = prob(direct, "direct")
        dense = prob(memory, "dense")
        sparse = prob(memory, "sparse")
        repeat = F.one_hot(s.now, 7).float() * 0.79 + 0.03
        pool = torch.stack([plain, s.jepa, dense, repeat], 1)
    logits = torch.zeros(4)
    for i, views in enumerate(pool):
        weights = logits.softmax(0)
        p = weights @ views
        yield dict(
            t=i,
            now=int(s.now[i]),
            jepa=int(s.jepa[i].argmax()),
            direct=int(plain[i].argmax()),
            sparse=int(sparse[i].argmax()),
            dense=int(dense[i].argmax()),
            adaptive=int(p.argmax()),
            weights=weights.tolist(),
            probabilities=p.tolist(),
        )
        logits = 0.94 * logits + 0.4 * views[:, s.actual[i]].clamp_min(1e-6).log()


def assess(events: list[dict]) -> dict:
    def col(k: str) -> Tensor:
        return torch.tensor([r[k] for r in events])

    d: dict = {k: summary(col("actual"), col("now"), col(k)) for k in ARMS}

    def ok(m: dict) -> bool:
        c = m["changed"]
        return bool(
            m["accuracy"] >= 0.9
            and m["macroRecall"] >= 0.9
            and c["n"]
            and c["correct"] >= 0.9 * c["n"]
        )

    d["metrics_passed"] = (
        ok(d["direct"])
        and ok(d["adaptive"])
        and d["adaptive"]["correct"] >= max(d[k]["correct"] for k in ("direct", "now"))
    )
    return d


def run(root: Path, parent: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    if digest(parent) != CHECKPOINT:
        raise ValueError("Different JEPA checkpoint")
    known = torch.load(parent, map_location="cpu", weights_only=True)["hashes"]
    net = load_shadow(parent, root / "euroc")
    recordings, val = training(root, known)
    groups = [join([encode(net, b, 1) for b in g]) for g in recordings]
    dev = join([encode(net, b, HZ) for b in val])
    direct, c = train(groups, dev, False)
    memory, m = train(groups, dev, True)
    signatures = [fingerprint(x) for x in (net, direct, memory)]
    torch.save(
        dict(
            parent=CHECKPOINT,
            direct=direct.state_dict(),
            memory=memory.state_dict(),
            signatures=signatures,
            selected=[c, m],
        ),
        out / "models.pt",
    )
    sets, source = held(root, known)
    source.update(train=[len(g.now) for g in groups], development=len(dev.now))
    (out / "sources.json").write_text(json.dumps(source, indent=2))
    results = {}
    for name, items in sets.items():
        rows: list[dict] = []
        for file, track in items.items():
            sample = encode(net, track, HZ)
            entries = list(replay(direct, memory, sample))
            if entries != list(replay(direct, memory, sample)):
                raise ValueError("Non-repeatable predictions")
            rows.extend(
                dict(**r, file=file, actual=int(sample.actual[i])) for i, r in enumerate(entries)
            )
        if len(rows) != {"euroc": 448, "zurich": 590, "nus": 366, "blackbird": 149}[name]:
            raise ValueError("Changed forecast count")
        if signatures != [fingerprint(x) for x in (net, direct, memory)]:
            raise ValueError("Model mutated")
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
        )
        results[name] = assess(rows)
        a = results[name]["adaptive"]
        report(dataset=name, n=a["n"], accuracy=a["accuracy"], changed=a["changed"])
    nus = results["nus"]["adaptive"]
    stress = len(sets["nus"]) >= 10 and nus["n"] >= 300 and nus["changed"]["n"] >= 50
    result = dict(
        scores=results,
        selected=[c, m],
        signatures=signatures,
        nus_support=stress,
        repeat_identical=True,
        independent_release_support=False,
        deployed=False,
    )
    (out / "results.tmp").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "results.tmp").replace(out / "results.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
