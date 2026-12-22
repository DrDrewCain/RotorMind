"""Cross-site one-second direction forecasts, using a shared scorer per axis.

Evaluation corpus: UZH-FPV, Delmerico et al., ICRA 2019, doi:10.1109/ICRA.2019.8793887.
Provide one groundtruth.txt for each public Snapdragon track as <sequence>.txt.
No second camera copies, route instructions, steering channels or target metadata.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .diagnose_recorded import summary
from .flight_history import recorded
from .flight_jepa import MotionJEPA, load_shadow, observation
from .forecast_transfer import read_flight
from .recorded_eval import TEST, TRAIN, VALIDATION
from .route_memory import Batch, Segment, archive, evaluate, merge, recall, replay
from .train_flight import directions
from .world_adapter import fingerprint

BANK = "1528dff82c8ebf4e9a4c1e2fddd535f50787029914d8497275e45995c6bfa990"


def positions(raw: bytes) -> Tensor:
    if raw.split(b"\n", 1)[0].strip().split() != b"# timestamp tx ty tz qx qy qz qw".split():
        raise ValueError("Expected UZH-FPV poses")
    data = np.loadtxt(BytesIO(raw), skiprows=1, ndmin=2)
    if (
        data.shape[1] != 8
        or len(data) < 1151
        or not np.isfinite(data).all()
        or np.max(np.abs(np.diff(data[:, 0]) - 0.002)) > 1e-6
    ):
        raise ValueError("Invalid 500 Hz reference poses")
    xyz = data[:, [1, 3, 2]] * np.array([1.0, 1.0, -1.0])
    t = np.arange(150, len(data), 500)

    def velocity(i: np.ndarray) -> np.ndarray:
        return np.asarray((xyz[i] - xyz[i - 75]) / (data[i, 0] - data[i - 75, 0])[:, None])

    return torch.tensor(np.c_[xyz[t], velocity(t), velocity(t - 75)], dtype=torch.float32)


def unseen(folder: Path, known: set[str]) -> tuple[list[Segment], dict[str, str]]:
    paths = sorted(folder.glob("*.txt"))
    if len(paths) != 16 or any(p.stat().st_size > 8_000_000 for p in paths):
        raise ValueError("Expected 16 distinct Snapdragon flights")
    rows = {p.stem: p.read_bytes() for p in paths}
    hashes = {k: sha256(raw).hexdigest() for k, raw in rows.items()}
    values = set(hashes.values())
    if (
        len(values) != 16
        or values & known
        or sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != BANK
    ):
        raise ValueError("Repeated or unverified evaluation tracks")
    return [(k, 0, positions(raw)) for k, raw in rows.items()], hashes


def pilot_rows(folder: Path, hashes: dict[str, str]) -> Iterator[Tensor]:
    names = sorted(k for k in hashes if k.startswith("piloted/"))
    files = sorted(folder.glob("*_500hz_freq_sync.csv"))
    if len(names) != 18 or ["piloted/" + p.name for p in files] != names:
        raise ValueError("Missing pilot measurements")
    for k, path in zip(names, files, strict=True):
        if sha256(path.read_bytes()).hexdigest() != hashes[k]:
            raise ValueError("Changed pilot measurement")
        v = read_flight(path)
        p = (v.double().cumsum(0) / 200).float()
        for offset in range(0, 200, 20):
            t = torch.arange(offset, len(v), 200)
            if len(t) >= 3:
                yield torch.cat([p[t], v[t], v[(t - 30).clamp_min(0)]], 1)


def relative(vectors: Tensor) -> Tensor:
    """Project each measured vector along and across each signed direction."""
    basis = torch.eye(3, dtype=vectors.dtype, device=vectors.device)
    axes = torch.cat((vectors.new_zeros(1, 3), torch.stack([basis, -basis], 1).reshape(6, 3)))
    parallel = axes @ vectors.transpose(1, 2)
    normal = (vectors.square().sum(2)[:, None] - parallel.square()).clamp_min(0).sqrt()
    identity = torch.stack([axes[:, 1], axes.abs().sum(1)], 1)[None].expand(len(vectors), -1, -1)
    return torch.cat([parallel.asinh(), normal.asinh(), identity], 2)


@torch.no_grad()
def describe(base: MotionJEPA, rows: Tensor) -> Batch:
    x = observation(rows[:-2], rows[1:-1])
    prior = base(x)
    memory = recall(rows[:-1]).sinh()
    # Two conditional means, four prior displacements and velocities, bounds.
    history = memory[:, 16:52].reshape(len(x), 12, 3)
    bounds = memory[:, 52:].reshape(len(x), 2, 3)
    means = torch.stack([memory[:, :3], memory[:, 8:11]], 1)
    vectors = torch.cat((x, means, history), 1)
    toward = bounds[:, 1]
    away = -bounds[:, 0]
    distance = torch.stack([toward, away], 2).flatten(1)
    border = torch.cat([distance.new_zeros(len(distance), 1), distance], 1)
    now = directions(x[:, 0])
    more = torch.stack(
        [prior.log_softmax(1).clamp_min(-16) * 0.2, F.one_hot(now, 7).float(), border.asinh()], 2
    )
    features = torch.cat([relative(vectors), more], 2)
    return features, prior * 0.2, now, directions(rows[2:, 3:6])


class Scores(nn.Sequential):
    def forward(self, x: Tensor) -> Tensor:
        logits: Tensor = super().forward(x)
        return logits.squeeze(-1)


def train(first: Batch, second: Batch, third: Batch, dev: Batch) -> tuple[Scores, dict]:
    torch.manual_seed(341)
    additional = third is not first
    x, prior, current, labels = dev
    z, initial, _, y = merge([first, second, third])
    head = Scores(
        nn.Linear(z.size(2), 64),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    counts = torch.bincount(y, minlength=7).float().clamp_min(1)
    weights = (counts.max() / counts).sqrt().clamp_max(4)
    lengths = [len(b[0]) for b in [first, second, third]]
    a, b, c = lengths
    best = -1.0
    selected = {}
    snapshot = None
    print(
        json.dumps(
            dict(
                epoch=0,
                train=a + b + (c if additional else 0),
                validation=len(labels),
                joint=additional,
            )
        ),
        flush=True,
    )
    for epoch in range(1, 29):
        head.train()
        for _ in range(48):
            ix = torch.cat(
                [
                    torch.randint(a, (80,)),
                    a + torch.randint(b, (80,)),
                    a + b + torch.randint(c, (32,)),
                ]
            )
            pred = initial[ix] + head(z[ix])
            loss = F.cross_entropy(pred, y[ix], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            result = summary(labels, current, (prior + head.eval()(x)).argmax(1))
        value = result["accuracy"] + 0.25 * result["macroRecall"]
        row = dict(
            epoch=epoch,
            epochs=28,
            joint=additional,
            one_second=result["accuracy"],
            macro=result["macroRecall"],
        )
        if value > best:
            best, snapshot, selected = value, deepcopy(head), row
        print(json.dumps(row), flush=True)
    if snapshot is None:
        raise ValueError("Nonfinite training run")
    return snapshot, dict(**selected, counts=counts.tolist(), weights=weights.tolist())


def run(euroc: Path, initial: Path, source: Path, pilots: Path, held: Path, out: Path) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    base = load_shadow(initial, euroc)
    hashes = torch.load(initial, map_location="cpu", weights_only=True)["hashes"]
    parts, logs = archive(source)
    known = list(hashes.values()) + [item["digest"] for item in logs.values()]
    if len(set(known)) != len(known):
        raise ValueError("Repeated recordings")
    parts["uzh"], receipts = unseen(held, set(known))
    first = merge([describe(base, r) for r in recorded(euroc, TRAIN, 10)])
    second = merge([describe(base, r) for _, _, r in parts.pop("train")])
    third = merge([describe(base, r) for r in pilot_rows(pilots, hashes)])
    dev = merge([describe(base, r) for r in recorded(euroc, VALIDATION, 200)])
    control, c = train(first, second, first, dev)
    candidate, h = train(first, second, third, dev)
    saved = fingerprint(candidate)
    torch.save(
        dict(
            weights=candidate.state_dict(),
            control=control.state_dict(),
            base=fingerprint(base),
            digest=saved,
            selected=h,
        ),
        out / "scores.pt",
    )
    parts["euroc"] = [
        (name, 0, r) for name, r in zip(TEST, recorded(euroc, TEST, 200), strict=True)
    ]
    groups = {}
    with (out / "events.jsonl").open("x") as file:
        for group, segments in parts.items():
            events = []
            for key, part, rows in segments:
                for row in replay(candidate, control, describe(base, rows)):
                    print(
                        json.dumps(
                            dict(group=group, source=key, part=part, **row), allow_nan=False
                        ),
                        file=file,
                    )
                    events.append(row)
                file.flush()
            groups[group] = evaluate(events, group == "euroc")
    if saved != fingerprint(candidate):
        raise ValueError("Changed fixed candidate")
    ok = (
        all(g["passed"] for g in groups.values())
        and groups["novel"]["n"] + groups["familiar"]["n"] == 4406
    )
    result = dict(
        groups=groups,
        receipts=receipts,
        prior_files=len(known),
        selected=h,
        control=c,
        training=[len(b[0]) for b in [first, second, third]],
        digest=saved,
        passed=ok,
        deployed=False,
    )
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("euroc", "initial", "source", "pilots", "held", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.euroc, args.initial, args.source, args.pilots, args.held, args.out)
