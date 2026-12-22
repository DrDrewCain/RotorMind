"""Compare sealed motion forecasts with later PX4 requests, without training."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .envelope_trial import aligned
from .flight_request import classify, requests
from .flight_update import segments
from .public_flight import read_tracks, track_windows
from .recorded_words import digest
from .request_trial import SPEC, px4_requests
from .train_flight import directions
from .turn_trial import save


def difference(ref: Tensor, missed: Tensor, flights: list[str]) -> dict:
    """Errors per forecast, resampling whole aircraft including all their segments."""
    if (
        ref.shape != (len(flights), 21)
        or missed.shape != (len(flights),)
        or missed.dtype != torch.bool
    ):
        raise ValueError("Expected aligned request samples and decisions")
    valid = (ref >= 0).all(1)
    changed = (ref != ref[:, :1]).any(1)
    groups: dict[str, int] = {}
    ix = torch.tensor([groups.setdefault(f.split("/")[0], len(groups)) for f in flights])
    keys = {"switched": valid & changed, "constant": valid & ~changed, "missing": ~valid}
    bins = []
    for mask in keys.values():
        bins.extend([torch.bincount(ix[m], minlength=len(groups)) for m in (mask & missed, mask)])
    table = torch.stack(bins, 1).numpy()
    totals = table.sum(0).reshape(3, 2)
    data = dict(zip(keys, totals.tolist(), strict=True))
    common = dict(**data, groups=len(groups))
    (a, n), (b, m), _ = totals
    if not (n and m):
        return dict(**common, delta=None, interval=None, replicates=0)
    delta = float(a / n - b / m)
    ids = np.random.default_rng(7152).integers(len(groups), size=(10000, len(groups)))
    sampled = table[ids].sum(1)
    ok = (sampled[:, 1] > 0) & (sampled[:, 3] > 0)
    x, y, w, z = sampled[ok, :4].T
    ci = (
        np.quantile(x / y - w / z, [0.025, 0.975]).tolist()
        if len(groups) > 1 and len(x) >= 9500
        else None
    )
    return dict(**common, delta=delta, interval=ci, replicates=len(x))


def field(path: Path, rows: list[dict], ledger: dict, offsets: np.ndarray) -> Tensor:
    out = []
    for a, z in segments([r["file"] for r in rows]):
        key, segment = rows[a]["file"].split("/")
        if key not in ledger or not key.isalnum() or not segment.isdigit():
            raise ValueError("Unexpected flight identifier")
        file = path / "transfer" / (key + ".npz")
        receipt = file.with_suffix(".json")
        if digest(receipt) != ledger[key]["receipt"] or digest(file) != ledger[key]["payload"]:
            raise ValueError("Changed flight record")
        anchors, window = track_windows(*read_tracks(file)[int(segment)])
        if (
            len(anchors) != z - a
            or directions(window[:, 20, :3]).tolist() != [r["now"] for r in rows[a:z]]
            or directions(window[:, -1, :3]).tolist() != [r["actual"] for r in rows[a:z]]
        ):
            raise ValueError("Wrong transfer clocks")
        expected = json.loads(receipt.read_bytes()).get("reference")
        src = path / "references" / file.name
        if not expected:
            out.append(torch.full((z - a, len(offsets)), -1, dtype=torch.long))
            continue
        if digest(src) != expected:
            raise ValueError("Changed request stream")
        with np.load(src, allow_pickle=False) as data:
            times = anchors[:, None] + offsets
            out.append(requests(data["t"], data["v"], times.flatten()).reshape(times.shape))
    return torch.cat(out)


def summarize(rows: list[dict], ref: Tensor) -> dict:
    now, y, pred, fixed = [
        torch.tensor([r[k] for r in rows]) for k in ("now", "actual", "adaptive", "fixed")
    ]
    groups = classify(ref, now, y)
    breakdown = {}
    for k, mask in groups.items():
        starts = mask & (y == 3) & (now != 3)
        breakdown[k] = dict(
            n=int(mask.sum()),
            changes=int((mask & (now != y)).sum()),
            correct=int((mask & (pred == y)).sum()),
            fixed=int((mask & (fixed == y)).sum()),
            starts=int(starts.sum()),
            startsCorrect=int((starts & (pred == y)).sum()),
        )
    if sum(v["n"] for v in breakdown.values()) != len(rows):
        raise ValueError("Incomplete diagnostic")
    return dict(
        n=len(rows),
        timing=breakdown,
        errors=difference(ref, pred != y, [r["file"] for r in rows]),
        requestHash=sha256(ref.numpy().tobytes()).hexdigest(),
    )


def audit(root: Path, out: Path) -> None:
    torch.set_num_threads(2)
    file = out / "results.json"
    seal = digest(file)
    result = json.loads(file.read_bytes())
    state = result["progress"]
    if (
        result["weights"]["policy"] != digest(SPEC)
        or state["stage"] != "Complete"
        or not state["realtime"]
        or state["n"] != state["total"]
    ):
        raise ValueError("Only complete, scored replays are eligible")
    ext = root / "external/switch39"
    policy = json.loads(SPEC.read_bytes())
    if (
        digest(ext / "selection.json") != policy["selection"]
        or digest(out / "switch39.json") != result["receipts"]["switch39"]
    ):
        raise ValueError("Changed source plan")
    offsets = np.arange(21, dtype=np.int64) * 50000
    report = {}
    for name in ("px4", "transfer"):
        score = state["scores"][name]["aligned"]
        rows = aligned(out / "aligned" / (name + "-attention.jsonl"), score["trace"])
        if len(rows) != score["adaptive"]["n"]:
            raise ValueError("Incomplete forecast trace")
        if name == "px4":
            ledger = json.loads((root / "intent27-01/results.json").read_bytes())
            aligned(
                root / "intent27-01/aligned/px4-attention.jsonl",
                ledger["progress"]["scores"]["px4"]["aligned"]["trace"],
                rows,
            )
            ref = px4_requests(root, [r["file"] for r in rows], "test", offsets)
        else:
            ref = field(ext, rows, json.loads((out / "switch39.json").read_bytes()), offsets)
        report[name] = summarize(rows, ref)
    if digest(file) != seal:
        raise ValueError("Scores changed during audit")
    save(out, "requests", dict(results=seal, groups=report))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.root, args.out)
