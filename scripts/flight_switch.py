"""Test explicit change probability and conditional direction given a change.

Use the same seven signed-axis scores, observations and update budget for
the categorical control and switch model. Operates only on recorded data.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .delivery_flight import corpus, features
from .diagnose_recorded import summary
from .flight_history import recorded
from .flight_jepa import load_shadow
from .freestyle_replay import CHECKPOINT
from .multirate_flight import Samples
from .pilot_transfer import pilot_rows, unseen
from .recorded_eval import EUROC, TEST, TRAIN, VALIDATION
from .recorded_words import digest
from .route_memory import archive
from .viral_replay import audit
from .world_adapter import fingerprint

EPOCHS = 32
WIDTH = 46
Tracks = dict[str, Samples]


def signals(s: Samples) -> Tensor:
    """Append margins to the hold threshold and side with the largest speed.

    The first 28 entries are history; the next is signed velocity along
    each candidate direction, from delivery_flight.features(context=True).
    No target or previous prediction is needed to construct these features.
    """
    x = s.features
    if x.shape != (len(s.now), 7, WIDTH) or not len(x) or not x.isfinite().all():
        raise ValueError("Expected finite history per candidate")
    velocity = x[:, :, 28].sinh()
    peak = velocity.amax(1, keepdim=True)
    margin = velocity - peak
    threshold = velocity - 0.25
    threshold[:, 0] = 0.25 - peak[:, 0]
    change = torch.cat([x.new_zeros(1), (s.now[1:] != s.now[:-1]).float()])
    count = change.cumsum(0)
    t = torch.arange(len(change))
    rates = torch.stack(
        [(count - count[(t - lag).clamp_min(0)]) / t.clamp(1, lag) for lag in (3, 8, 24)], 1
    )
    aux = torch.stack([margin, threshold, (threshold * 10).tanh(), peak.expand_as(velocity)], 2)
    data = torch.cat([x, aux, rates[:, None].expand(-1, 7, -1)], 2)
    if not data.isfinite().all():
        raise ValueError("Invalid speed margins")
    return data


def distribution(scores: Tensor, now: Tensor, switch: bool) -> Tensor:
    """Return normalized log probabilities. Current class gets 1 - P(change)."""
    if scores.shape != (len(now), 7):
        raise ValueError("Expected seven direction scores per tick")
    if not switch:
        return scores.log_softmax(1)
    stay = F.one_hot(now, 7).bool()
    logit = scores.gather(1, now[:, None])
    conditional = scores.masked_fill(stay, -torch.inf).log_softmax(1)
    return torch.where(stay, F.logsigmoid(-logit), F.logsigmoid(logit) + conditional)


class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(WIDTH + 7, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU()
        )
        self.scorer = nn.Sequential(
            nn.Linear(144, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 32), nn.SiLU()
        )
        self.output = nn.Linear(32, 1)

    def forward(self, x: Tensor, now: Tensor) -> Tensor:
        z = self.encoder(x)
        anchor = z[torch.arange(len(x)), now][:, None].expand_as(z)
        pool = z.amax(1, keepdim=True).expand_as(z)
        output: Tensor = self.scorer(torch.cat([z, anchor, pool], 2))
        return output


def merge(tracks: list[Samples]) -> tuple[Tensor, Tensor, Tensor]:
    return (
        torch.cat([signals(s) for s in tracks]),
        torch.cat([s.now for s in tracks]),
        torch.cat([s.actual for s in tracks]),
    )


def train(
    train_sets: list[list[Samples]], development: list[list[Samples]], switch: bool
) -> tuple[Head, int]:
    torch.manual_seed(922)
    groups = [merge(group) for group in train_sets]
    dev = [merge(group) for group in development]
    if len(groups) != 4 or len(dev) != 2:
        raise ValueError("Expected four training and two development sources")
    x, now, y = [torch.cat(list(v)) for v in zip(*groups, strict=True)]
    net = Head()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    counts = torch.stack(
        [torch.bincount(g[2], minlength=7).float() / len(g[2]) for g in groups]
    ).mean(0)
    weights = (counts.max() / counts.clamp_min(1.0e-6)).sqrt().clamp_max(3)
    print(
        json.dumps(
            dict(epoch=0, train=len(y), validation=sum(len(g[2]) for g in dev), switch=switch)
        ),
        flush=True,
    )
    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        net.train()
        start = 0
        draws = []
        for g, _, _ in groups:
            draws.append(torch.randint(len(g), (48, 48)) + start)
            start += len(g)
        for ids in torch.cat(draws, 1):
            opt.zero_grad(set_to_none=True)
            hidden = net(x[ids], now[ids])
            logp = distribution(net.output(hidden).squeeze(-1), now[ids], switch)
            w = weights[y[ids]]
            if switch:
                w = w * (1 + 0.75 * (y[ids] != now[ids]).float())
            loss = (w * F.nll_loss(logp, y[ids], reduction="none")).sum() / w.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        scheduler.step()
        net.eval()
        stats = []
        with torch.no_grad():
            for b, c, target in dev:
                z = net.output(net(b, c)).squeeze(-1)
                pred = distribution(z, c, switch).argmax(1)
                m = summary(target, c, pred)
                stats.append(
                    [m["accuracy"], m["macroRecall"], m["changed"]["correct"] / m["changed"]["n"]]
                )
        acc, macro, turns = torch.tensor(stats, dtype=torch.float64).mean(0).tolist()
        metric = acc + 0.25 * macro + 0.25 * turns
        if metric > best:
            best, selected, saved = metric, epoch, deepcopy(net.state_dict())
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    epochs=EPOCHS,
                    one_second=acc,
                    macro=macro,
                    changes=turns,
                    switch=switch,
                )
            ),
            flush=True,
        )
    net.load_state_dict(saved)
    print(json.dumps(dict(selected=selected, switch=switch)), flush=True)
    return net.eval().requires_grad_(False), selected


def replay(net: Head, s: Samples, switch: bool) -> Iterator[dict]:
    """Reset a disposable output layer per track. Resolve labels only after issuing."""
    if len(s.actual) != len(s.now) or net.training:
        raise ValueError("Expected complete track and fixed evaluation mode")
    with torch.no_grad():
        z = net(signals(s), s.now)
        fixed = distribution(net.output(z).squeeze(-1), s.now, switch)
    readout = deepcopy(net.output).requires_grad_(True)
    for i, h in enumerate(z):
        readout.zero_grad(set_to_none=True)
        logits = readout(h).reshape(1, 7)
        lp = distribution(logits, s.now[i : i + 1], switch)
        before = lp.detach()[0]
        event = dict(
            t=i,
            now=int(s.now[i]),
            fixed=int(fixed[i].argmax()),
            adaptive=int(before.argmax()),
            jepa=int(s.jepa[i]),
            probabilities=before.exp().tolist(),
        )
        yield event
        loss = -lp[0, s.actual[i]]
        loss.backward()
        nn.utils.clip_grad_norm_(readout.parameters(), 1.0, error_if_nonfinite=True)
        with torch.no_grad():
            for p in readout.parameters():
                if p.grad is None:
                    raise ValueError("Missing readout gradient")
                p.add_(p.grad, alpha=-0.02)


def measure(events: list[dict]) -> dict:
    def col(key: str) -> Tensor:
        return torch.tensor([row[key] for row in events])

    truth, now = col("actual"), col("now")
    result: dict = {}
    for name in ("now", "jepa", "control", "control_online", "fixed", "adaptive"):
        pred = col(name)
        r = summary(truth, now, pred)
        r["called_change"] = int((pred != now).sum())
        r["detected_change"] = int(((pred != now) & (truth != now)).sum())
        result[name] = r

    def ok(r: dict) -> bool:
        c = r["changed"]
        return bool(
            r["accuracy"] >= 0.9
            and r["macroRecall"] >= 0.9
            and c["n"]
            and c["correct"] / c["n"] >= 0.9
        )

    result["passed"] = (
        ok(result["fixed"])
        and ok(result["adaptive"])
        and result["adaptive"]["correct"] >= result["fixed"]["correct"]
    )
    return result


def events(control: Head, net: Head, tracks: Tracks) -> Iterator[dict]:
    for name, s in tracks.items():
        both = zip(replay(control, s, False), replay(net, s, True), strict=True)
        for i, (a, b) in enumerate(both):
            if a["t"] != i or b["t"] != i or a["now"] != b["now"]:
                raise ValueError("Inconsistent replay")
            yield dict(
                **b,
                file=name,
                actual=int(s.actual[i]),
                control=a["fixed"],
                control_online=a["adaptive"],
            )


def load_data(
    root: Path, parent: Path
) -> tuple[list[list[Samples]], list[list[Samples]], dict[str, Tracks], dict, dict]:
    local = root / "external"
    if digest(parent) != CHECKPOINT:
        raise ValueError("Unrecognized JEPA parent")
    net = load_shadow(parent, root / "euroc")
    hashes = torch.load(parent, map_location="cpu", weights_only=True)["hashes"]
    if any(digest(root / "euroc" / (k + ".csv")) != hashes[k] for k in EUROC):
        raise ValueError("EuRoC inputs changed")

    def describe(rows: Tensor) -> Samples:
        return features(net, rows, True)

    parts, logs = archive(local / "UAV_and_mocap_data_20220214_to_20221027.zip")
    known = set(hashes.values())
    if known.intersection(m["digest"] for m in logs.values()):
        raise ValueError("Duplicate indoor files")
    known.update(m["digest"] for m in logs.values())
    zurich, receipts = unseen(local / "uzh-tracks", known)
    known.update(receipts.values())
    delivery, _, manifest = corpus(local / "cmu", net, known, True)
    known.update(m[k] for m in manifest for k in ("hash", "positions"))
    fresh, ntu = audit(local / "ntu-viral", known)
    sets = [
        [describe(r) for r in recorded(root / "euroc", TRAIN, 10)],
        [describe(r) for _, _, r in parts["train"]],
        [describe(r) for r in pilot_rows(local / "piloted", hashes)],
        list(delivery["train"].values()),
    ]
    dev = [
        [describe(r) for r in recorded(root / "euroc", VALIDATION, 200)],
        list(delivery["dev"].values()),
    ]
    probes = {
        "euroc": {
            k: describe(r) for k, r in zip(TEST, recorded(root / "euroc", TEST, 200), strict=True)
        },
        "zurich": {k: describe(r) for k, _, r in zurich},
        "delivery": {
            k: s for subset in ("novel", "repeat", "hover") for k, s in delivery[subset].items()
        },
        "indoor": {
            f"{k}/{i}": describe(r) for subset in ("novel", "familiar") for k, i, r in parts[subset]
        },
        "ntu": {k: describe(r) for k, (r, dt) in fresh.items()},
    }
    expected = dict(euroc=448, zurich=590, delivery=9577, indoor=4406, ntu=5693)
    if any(
        sum(len(s.now) for s in tracks.values()) != expected[key] for key, tracks in probes.items()
    ):
        raise ValueError("Forecast count differs from the registered recordings")
    source = dict(
        parent=CHECKPOINT,
        train=[sum(len(s.now) for s in g) for g in sets],
        dev=[sum(len(s.now) for s in g) for g in dev],
        known=hashes,
        indoor=logs,
        delivery=manifest,
        zurich=receipts,
        ntu=ntu,
    )
    return sets, dev, probes, source, {k: v[1] for k, v in fresh.items()}


def run(root: Path, parent: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    sets, dev, probes, source, dt = load_data(root, parent)
    (out / "sources.json").write_text(json.dumps(source, indent=2))
    control, c = train(sets, dev, False)
    net, e = train(sets, dev, True)
    signatures = [fingerprint(control), fingerprint(net)]
    torch.save(
        dict(
            control=control.state_dict(),
            candidate=net.state_dict(),
            parent=CHECKPOINT,
            signatures=signatures,
            selected=[c, e],
        ),
        out / "models.pt",
    )
    results = {}
    for name, tracks in probes.items():
        path = out / (name + ".jsonl")
        with path.open("x") as file:
            for row in events(control, net, tracks):
                if name == "ntu":
                    row["seconds"] = float(dt[row["file"]][row["t"]])
                file.write(json.dumps(row, allow_nan=False) + "\n")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for saved, repeat in zip(rows, events(control, net, tracks), strict=True):
            if repeat != {k: v for k, v in saved.items() if k != "seconds"}:
                raise ValueError("Unrepeatable adaptive decisions")
        results[name] = measure(rows)
        if name == "ntu":
            results["ntu_30ms"] = measure(
                [r for r in rows if abs(r["seconds"] - 1.0) <= 0.03000001]
            )
        if signatures != [fingerprint(control), fingerprint(net)]:
            raise ValueError("Changed fixed weights")
        m = results[name]["adaptive"]
        print(
            json.dumps(dict(dataset=name, n=m["n"], accuracy=m["accuracy"], changed=m["changed"])),
            flush=True,
        )
    test = results["ntu"]["adaptive"]
    passed = (
        all(g["passed"] for g in results.values())
        and test["n"] >= 500
        and test["changed"]["n"] >= 100
    )
    report = dict(
        scores=results,
        passed=passed,
        selected=[c, e],
        signatures=signatures,
        repeat_identical=True,
        sources=sha256((out / "sources.json").read_bytes()).hexdigest(),
        deployed=False,
    )
    (out / "results.tmp").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "results.tmp").replace(out / "results.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
