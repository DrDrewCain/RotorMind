"""One-second forecasts with bounded recall of completed movement intervals.

Paired experiment on track data from EuRoC and Zenodo 7814818. No flight
plans, GPS origins, absolute clocks, pilot inputs or target labels at inference.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn, Tensor
from torch.nn import functional as F

from .diagnose_recorded import summary
from .flight_history import recorded
from .flight_jepa import MotionJEPA, load_shadow, observation
from .mocap_replay import tracks
from .recorded_eval import TEST, TRAIN, VALIDATION
from .train_flight import directions
from .world_adapter import fingerprint

PREFIXES = ("20220516_", "20220614_", "20220722_", "20220830_", "20220901_utilization")
MEMBERS = "a2c4d1447514ae30591780c32a87130ef243e3ec3ab561420f8b964aec3a11bb"
WINDOW = 128
Batch = tuple[Tensor, Tensor, Tensor, Tensor]
Segment = tuple[str, int, Tensor]


def subset(key: str) -> str:
    if not key.startswith(PREFIXES):
        raise ValueError("Unknown flight")
    if key.startswith(PREFIXES[:3]):
        return "train"
    # Both later sessions start with five flights on the new lawnmower pattern.
    index = int(Path(key).name.removeprefix("test").removesuffix("_bbg.csv"))
    return "novel" if index < 5 else "familiar"


def archive(path: Path) -> tuple[dict[str, list[Segment]], dict]:
    parts: dict[str, list[Segment]] = {"train": [], "novel": [], "familiar": []}
    logs: dict[str, dict] = {}
    with ZipFile(path) as z:
        for info in z.infolist():
            k = info.filename
            if not (k.startswith(PREFIXES) and "/flight_data/" in k and k.endswith("_bbg.csv")):
                continue
            if k in logs or len(logs) >= 81 or not 0 < info.file_size <= 64_000_000:
                raise ValueError("Repeated or oversized recording")
            blob = z.read(info)
            header = blob.split(b"\n", 1)[0].decode().strip().split(", ")
            cols = (14, 2, 3, 4, 9)
            if len(header) < 15 or [header[i] for i in cols] != [
                "time_Since_Epoch_us",
                "x",
                "y",
                "z",
                "trackingValid",
            ]:
                raise ValueError("Unknown reference schema")
            data = np.loadtxt(BytesIO(blob), skiprows=1, delimiter=",", usecols=cols)
            rows = list(tracks(data))
            name = subset(k)
            parts[name].extend((k, i, r) for i, r in enumerate(rows))
            logs[k] = dict(
                digest=sha256(blob).hexdigest(),
                samples=len(data),
                group=name,
                segments=len(rows),
                forecasts=sum(len(r) - 2 for r in rows),
            )
    hashes = {k: v["digest"] for k, v in logs.items()}
    if (
        len(set(hashes.values())) != 81
        or sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != MEMBERS
    ):
        raise ValueError("Unrecognized, missing or repeated recording")
    return parts, logs


def recall(history: Tensor) -> Tensor:
    """One vector per decision, each based only on the prefix ending at that row.

    Retrieve completed transitions by velocity similarity, with a second
    estimate emphasizing revisits to the same part of the observed space.
    """
    if (
        history.ndim != 2
        or history.size(1) != 9
        or len(history) < 2
        or not history.isfinite().all()
    ):
        raise ValueError("Need consecutive measured states")
    index = torch.arange(1, len(history))[:, None]
    past = index - torch.arange(1, WINDOW + 1)
    ids = past.clamp_min(0)
    position = history[:, :3]
    v = history[:, 3:6]
    accel = v - history[:, 6:9]
    delta = position[ids] - position[index]
    prior = v[ids] - v[index]
    dv = accel[ids] - accel[index]
    # Mask padded slots before weighting. The destination is never after 'index'.
    dest = v[ids + 1]
    dist = (prior.square() + 3 * dv.square()).sum(2)
    results: list[Tensor] = []
    for cost in (dist, dist + 0.35 * delta.square().sum(2)):
        cost = cost.masked_fill(past < 0, float("inf"))
        weights = (-cost * 5).softmax(1)
        mean = (weights[:, :, None] * dest).sum(1)
        spread = (weights[:, :, None] * (dest - mean[:, None]).square()).sum(1)
        results.extend((mean, spread, cost.amin(1, keepdim=True), weights.amax(1, keepdim=True)))
    recent = torch.cat([delta[:, :4], v[ids[:, :4]], accel[ids[:, :4]]], dim=2)
    results.extend((recent.flatten(1), delta.amin(1), delta.amax(1)))
    return torch.cat(results, 1).asinh()


@torch.no_grad()
def encode(base: MotionJEPA, rows: Tensor) -> Batch:
    if len(rows) < 3:
        raise ValueError("Empty forecast segment")
    x = observation(rows[:-2], rows[1:-1])
    _, latent, out = base.forecast(x)
    z = torch.cat([latent, x.flatten(1).asinh(), recall(rows[:-1])], 1)
    return z, out[:, :7], directions(x[:, 0]), directions(rows[2:, 3:6])


def merge(items: list[Batch]) -> Batch:
    a, b, c, d = zip(*items, strict=True)
    return torch.cat(a), torch.cat(b), torch.cat(c), torch.cat(d)


def fit(train: Batch, extra: Batch, dev: Batch) -> tuple[nn.Sequential, dict]:
    torch.manual_seed(371)
    features, prior, current, labels = dev
    n = len(train[0])
    joint = train is not extra
    z, initial, _, target = merge([train, extra])
    head = nn.Sequential(
        nn.Linear(features.size(1), 96),
        nn.SiLU(),
        nn.Dropout(0.22),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Linear(48, 7),
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.02)
    score = -1.0
    best = None
    selected = {}
    print(
        json.dumps(
            dict(
                epoch=0,
                train=n + (len(extra[0]) if joint else 0),
                validation=len(features),
                joint=joint,
            )
        ),
        flush=True,
    )
    for epoch in range(1, 33):
        head.train()
        for _ in range(56):
            ix = torch.cat([torch.randint(n, (96,)), n + torch.randint(len(extra[0]), (96,))])
            pred = initial[ix] + head(z[ix])
            loss = F.cross_entropy(pred, target[ix], weight=z.new_tensor([1, 1, 1, 1.8, 1.8, 1, 1]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            result = summary(labels, current, (prior + head.eval()(features)).argmax(1))
        value = result["accuracy"] + 0.25 * result["macroRecall"]
        metrics = dict(
            epoch=epoch,
            epochs=32,
            joint=joint,
            one_second=result["accuracy"],
            macro=result["macroRecall"],
        )
        if value > score:
            best, score, selected = deepcopy(head), value, metrics
        print(json.dumps(metrics), flush=True)
    if best is None:
        raise ValueError("Missing finite development result")
    return best, selected


def replay(head: nn.Sequential, control: nn.Sequential, batch: Batch) -> list[dict]:
    # Every invocation starts a different contiguous segment with fresh weights.
    z, prior, current, y = batch
    online = deepcopy(head).eval().requires_grad_(False)
    last = online[-1]
    if not isinstance(last, nn.Linear):
        raise ValueError("Expected a linear readout")
    last.requires_grad_(True)
    optimizer = torch.optim.SGD(last.parameters(), lr=0.005)
    events = []
    with torch.no_grad():
        fixed = (prior + head(z)).argmax(1)
        reference = (prior + control(z)).argmax(1)
    for i in range(len(z)):
        scores = prior[i : i + 1] + online(z[i : i + 1])
        guess = int(scores.detach().argmax(1))
        # The actual next velocity is revealed only after the guess, at t+1.
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(scores, y[i : i + 1]).backward()
        torch.nn.utils.clip_grad_norm_(last.parameters(), 1.0, error_if_nonfinite=True)
        before = last.weight.detach().clone()
        optimizer.step()
        events.append(
            dict(
                issued=i + 1,
                feedback=i + 2,
                jepa=int(prior[i].argmax()),
                control=int(reference[i]),
                fixed=int(fixed[i]),
                adaptive=guess,
                current=int(current[i]),
                actual=int(y[i]),
                updated=not torch.equal(before, last.weight),
            )
        )
    return events


def passed(result: dict) -> bool:
    c = result["changed"]
    return bool(
        result["accuracy"] >= 0.9
        and result["macroRecall"] >= 0.9
        and c["n"]
        and 10 * c["correct"] >= 9 * c["n"]
    )


def evaluate(events: list[dict], original: bool) -> dict:
    def field(k: str) -> Tensor:
        return torch.tensor([e[k] for e in events])

    scores = {
        k: summary(field("actual"), field("current"), field(k))
        for k in ("jepa", "control", "fixed", "adaptive")
    }
    a, b = scores["fixed"], scores["adaptive"]
    enough = len(events) == 448 if original else len(events) >= 500
    return dict(
        n=len(events),
        updates=sum(e["updated"] for e in events),
        scores=scores,
        passed=enough and passed(a) and passed(b) and b["correct"] >= a["correct"],
    )


def run(euroc: Path, initial: Path, source: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    base = load_shadow(initial, euroc)
    parts, logs = archive(source)
    training = merge([encode(base, r) for r in recorded(euroc, TRAIN, 10)])
    dev = merge([encode(base, r) for r in recorded(euroc, VALIDATION, 200)])
    extra = merge([encode(base, r) for _, _, r in parts.pop("train")])
    control, c = fit(training, training, dev)
    head, h = fit(training, extra, dev)
    saved = fingerprint(head)
    torch.save(
        dict(
            weights=head.state_dict(),
            control=control.state_dict(),
            base=fingerprint(base),
            digest=saved,
            bank=MEMBERS,
            selected=h,
        ),
        out / "memory.pt",
    )
    parts["euroc"] = [
        (name, 0, r) for name, r in zip(TEST, recorded(euroc, TEST, 200), strict=True)
    ]
    groups = {}
    with (out / "events.jsonl").open("x") as file:
        for group, segments in parts.items():
            events = []
            for key, part, rows in segments:
                stream = replay(head, control, encode(base, rows))
                for row in stream:
                    print(
                        json.dumps(
                            dict(group=group, source=key, part=part, **row), allow_nan=False
                        ),
                        file=file,
                    )
                events.extend(stream)
                file.flush()
            groups[group] = evaluate(events, group == "euroc")
    if fingerprint(head) != saved:
        raise ValueError("Changed frozen control")
    result = dict(
        groups=groups,
        logs=logs,
        selected=h,
        control=c,
        train=len(training[0]),
        added=len(extra[0]),
        dev=len(dev[0]),
        digest=saved,
        passed=all(g["passed"] for g in groups.values()),
        deployed=False,
    )
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("euroc", "initial", "source", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.euroc, args.initial, args.source, args.out)
