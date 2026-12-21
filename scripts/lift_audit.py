"""Post-score audit of liftoff labels and changes in the sampling clock."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import numpy as np

from .envelope_trial import aligned
from .public_flight import read_tracks, track_windows
from .recorded_words import digest
from .turn_trial import save


def phases(flags: np.ndarray, landed: np.ndarray, issue: np.ndarray) -> list[str]:
    """Use landing flags over the full two seconds for reporting only."""
    if (
        flags.ndim != 1
        or flags.shape != landed.shape
        or issue.ndim != 1
        or not len(flags)
        or not (flags[1:] > flags[:-1]).all()
        or not np.isin(landed, [0, 1]).all()
    ):
        raise ValueError("Invalid landing timeline")
    edges = issue.astype(np.int64)[:, None] + np.array([-1000000, 0, 1000000])
    indices = flags.searchsorted(edges, side="right") - 1
    if (indices < 0).any():
        raise ValueError("Missing landing history")
    changes = np.r_[0, (landed[1:] != landed[:-1]).cumsum()]
    labels = []
    for a, t, z in indices:
        if changes[z] - changes[a] > 1:
            labels.append("multiple")
        elif landed[a] == landed[z]:
            labels.append("ground" if landed[t] else "airborne")
        else:
            when = "before" if landed[t] == landed[a] else "after"
            labels.append(when + ("_liftoff" if landed[a] else "_landing"))
    return labels


def timeline(folder: Path, ledger: dict) -> tuple[dict, dict[tuple[str, int], str]]:
    audit: Counter[str] = Counter()
    index = {}
    for key, row in ledger.items():
        if not re.fullmatch("[a-f0-9]{16}", key):
            raise ValueError("Unexpected flight key")
        if not row["n"]:
            continue
        path = folder / (key + ".npz")
        if digest(path) != row["payload"]:
            raise ValueError("Unexpected measured payload")
        with np.load(path, allow_pickle=False) as archive:
            flags, landed = archive["2_timestamp"], archive["2_landed"]
        air = {t for ts, s in read_tracks(path) for t in track_windows(ts, s)[0]}
        for segment, (ts, s) in enumerate(read_tracks(path, include_ground=True)):
            times = track_windows(ts, s)[0]
            for tick, (time, phase) in enumerate(
                zip(times, phases(flags, landed, times), strict=True)
            ):
                audit[phase] += 1
                audit["matched_issue"] += int(time in air)
                index[(f"{key}/{segment}", tick)] = phase
        audit["airborne_total"] += len(air)
    if len(index) != sum(v["n"] for v in ledger.values()):
        raise ValueError("Unexpected armed clock")
    return dict(audit, armed_total=len(index)), index


def audit(root: Path, out: Path) -> dict:
    study = json.loads((out / "results.json").read_bytes())

    def read(key: str) -> dict:
        path = out / (key + ".json")
        if digest(path) != study["receipts"][key]:
            raise ValueError("Changed flight manifest")
        return dict(json.loads(path.read_bytes()))

    ext = root / "external"
    training = {}
    for folder in ("px4open23", "vibration26", "lift41"):
        training[folder], _ = timeline(ext / folder / "train", read("armed-" + folder))
    transfer, clock = timeline(ext / "lift41/transfer", read("departures"))
    groups = {}
    ref = None
    for arm, score in study["progress"]["scores"]["departures"].items():
        trace = aligned(out / arm / "departures-attention.jsonl", score["trace"], ref)
        ref = trace
        if len(trace) != len(clock) or {(r["file"], r["t"]) for r in trace} != set(clock):
            raise ValueError("Unmatched flight clocks")
        by_phase: dict[str, dict] = {}
        for row in trace:
            name = clock[row["file"], row["t"]]
            g = by_phase.setdefault(
                name, dict(n=0, starts=0, fixed=0, adaptive=0, detected=0, falseAlarms=0)
            )
            g["n"] += 1
            for mode in ("fixed", "adaptive"):
                g[mode] += int(row[mode] == row["actual"])
            if row["now"] != 3:
                g["starts"] += int(row["actual"] == 3)
                g["detected"] += int(row["adaptive"] == row["actual"] == 3)
                g["falseAlarms"] += int(row["adaptive"] == 3 and row["actual"] != 3)
        groups[arm] = by_phase
    return dict(
        trial=digest(out / "results.json"), training=training, transfer=transfer, groups=groups
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    save(args.out, "landing-audit", audit(args.root, args.out))
