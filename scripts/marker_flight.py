"""Independent indoor flight replay on the physical DPJAIT sequences.

Source: J. Rosner et al., Multimodal dataset for indoor 3D drone tracking,
Scientific Data (2025), doi:10.1038/s41597-025-04521-y. DPJAIT, CC BY 4.0,
https://zenodo.org/records/14748573. Uses ezc3d and XGBoost locally.
Positions are marker centroids in metres. Velocities use only trailing frames.
Neither simulated paths nor reconstructed drone videos are inputs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Iterator
import zlib

import numpy as np
import torch
from torch import Tensor

from .climb_transfer import assess
from .dronepropa import check_overlap, corpus
from .flight_jepa import load_shadow
from .flight_recall import HZ
from .freestyle_replay import CHECKPOINT
from .recall_logs import from_positions, training
from .recorded_words import digest
from .temporal_flight import decisions, features, matrix
from .world_adapter import fingerprint

ENCODER = "ece157ebefbd6c0a85a5ab9a5b5ba01b2779bb3eac10f4127cc4afdb2faa0cfa"
HEADS = {
    "short": "fce621a4a2b2caba3e049eacf6afb67278b52ed03bdc8867c408e3d6d051c002",
    "long": "f86347ef14163f7c6bb318ff2b7ac1f5b5c1d050f79cdf378a93a53d1c7ff4ca",
}
# Size and CRC from the public 7z directory. Only physical files are eligible.
MEMBERS = {
    "Real_Data/R01_D2/R01_D2.c3d": (14214960, 518703363),
    "Real_Data/R02_D1/R02_D1.c3d": (11049376, 3932110535),
    "Real_Data/R03_D1/R03_D1.c3d": (11029312, 3180824379),
    "Real_Data/R04_D2/R04_D2.c3d": (72337920, 419102739),
    "Real_Data/R05_D1/R05_D1.c3d": (73570256, 37033373),
    "Real_Data/R06_D1/R06_D1.c3d": (11016656, 2523873039),
    "Real_Data/R07_D1/R07_D1.c3d": (10857056, 3445401500),
    "Real_Data/R08_D1/R08_D1.c3d": (7325456, 2939527329),
    "Real_Data/R09_D1/R09_D1.c3d": (2739056, 1648608176),
    "Real_Data/R10_D1/R10_D1.c3d": (12437456, 2461185119),
    "Real_Data/R11_D1/R11_D1.c3d": (39107456, 2165797737),
    "Real_Data/R12_D4/R12_D4.c3d": (21198816, 3720908948),
    "Real_Data/R13_D3/R13_D3.c3d": (49909312, 250324233),
    "Real_Data/R14_D3/R14_D3.c3d": (32441472, 3802002249),
    "Real_Data/R15_D3/R15_D3.c3d": (2760832, 2808914772),
    "Real_Data/R16_D1_A/R16_D1.c3d": (14100928, 2136264370),
    "Real_Data/R17_D1_A/R17_D1.c3d": (13584736, 1141669923),
    "Real_Data/R18_D1_A/R18_D1.c3d": (9854656, 2000539156),
}


def verify_member(name: str, path: Path) -> None:
    if name not in MEMBERS:
        raise ValueError("Expected a real DPJAIT sequence")
    size, checksum = MEMBERS[name]
    if path.stat().st_size != size or zlib.crc32(path.read_bytes()) != checksum:
        raise ValueError("Unverified motion capture")


def marker_groups(labels: list[str], drones: int) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    if not labels or len(set(labels)) != len(labels) or drones < 1:
        raise ValueError("Missing or duplicated marker names")
    for i, label in enumerate(labels):
        if label.startswith("*"):
            continue  # Vicon's unidentified reflections are not attached markers.
        name, sep, _ = label.partition(":")
        groups[name if sep else "single"].append(i)
    if len(groups) != drones or any(len(ids) not in (4, 5) for ids in groups.values()):
        raise ValueError(f"Unresolved drone identity for {drones} aircraft: {labels[:20]}")
    return dict(groups)


def segments(points: np.ndarray, rate: int) -> Iterator[tuple[int, Tensor]]:
    """Input shape is frames by markers by 3. Never bridge a missing marker."""
    if (
        points.ndim != 3
        or points.shape[2] != 3
        or points.shape[1] not in (4, 5)
        or rate < HZ
        or rate % HZ
        or not len(points)
    ):
        raise ValueError("Invalid optical data")
    valid = np.isfinite(points).all((1, 2))
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    step = rate // HZ
    for start, stop in boundaries.reshape(-1, 2):
        if stop - start <= 2 * rate + 3 * step:
            continue
        measured = points[start:stop].mean(1)
        xyz = measured[:, [0, 2, 1]] * np.array([0.001, 0.001, -0.001])
        t = np.arange(len(xyz)) / rate
        yield int(start), from_positions(xyz, t, step, 3 * step)


def read_capture(folder: Path, name: str) -> tuple[dict[str, Tensor], dict]:
    import ezc3d

    path = folder / name
    verify_member(name, path)
    match = re.fullmatch(r"(R\d\d_D([1-4]))", path.stem)
    if match is None:
        raise ValueError("Unknown capture")
    capture = ezc3d.c3d(str(path))
    params = capture["parameters"]["POINT"]
    if params["UNITS"]["value"] != ["mm"] or list(params["RATE"]["value"]) != [100]:
        raise ValueError("Unrecognized marker scale or sampling rate")
    labels = params["LABELS"]["value"]
    groups = marker_groups(labels, int(match[2]))
    xyz = capture["data"]["points"][:3].transpose(2, 1, 0)
    if xyz.shape[1] != len(labels):
        raise ValueError("Misaligned optical identifiers")
    tracks = {}
    sources = []
    for i, (group, ids) in enumerate(groups.items()):
        points = xyz[:, ids]
        count = 0
        for start, b in segments(points, 100):
            tracks[f"{path.stem}/{i}/{start}"] = b
            count += len(range(HZ, len(b) - HZ, HZ))
        sources.append(
            dict(
                group=group,
                markers=len(ids),
                missing=int((~np.isfinite(points).all((1, 2))).sum()),
                forecasts=count,
            )
        )
    if not tracks:
        raise ValueError("No complete measurement windows")
    return tracks, dict(sha256=digest(path), frames=len(xyz), drones=sources)


def confidence(events: list[dict]) -> list[float]:
    """Resample entire sessions, including all simultaneously observed drones."""
    sessions: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in events:
        pair = sessions[row["file"].split("/")[0]]
        pair[0] += int(row["actual"] == row["adaptive"])
        pair[1] += 1
    if len(sessions) < 2:
        return []
    counts = np.array(list(sessions.values()))
    picks = np.random.default_rng(555).integers(len(counts), size=(5000, len(counts)))
    good, total = counts[picks].sum(axis=1).T
    return [float(x) for x in np.quantile(good / total, [0.025, 0.975])]


def qualify(scores: dict, manifest: dict) -> bool:
    return (
        set(manifest) == set(MEMBERS)
        and all(d["forecasts"] > 0 for row in manifest.values() for d in row["drones"])
        and scores["enough_support"]
        and scores["metrics_passed"]
    )


@torch.no_grad()
def run(root: Path, folder: Path, out: Path, *, partial: bool = False) -> None:
    import xgboost as xgb

    torch.set_num_threads(1)
    parent = root / "centered-run-183/motion.pt"
    if digest(parent) != CHECKPOINT:
        raise ValueError("Changed reference")
    known = torch.load(parent, weights_only=True, map_location="cpu")["hashes"]
    model = load_shadow(parent, root / "euroc")
    raw = torch.load(root / "climb-01/models.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(raw["candidate"])
    model.eval()
    if fingerprint(model) != ENCODER:
        raise ValueError("Changed JEPA")
    heads = []
    for key, signature in HEADS.items():
        path = root / "tempo-02" / (key + ".ubj")
        if digest(path) != signature:
            raise ValueError("Changed temporal readout")
        head = xgb.Booster(params={"nthread": 1})
        head.load_model(path)
        head.set_param("nthread", "1")
        heads.append(head)
    reference, dev = training(root, known)
    healthy, _, _ = corpus(root / "external/dronepropa")
    seen = [b for group in reference for b in group] + dev + list(healthy.values())
    sources: dict[str, dict] = {}
    tracks: dict[str, Tensor] = {}
    for name in MEMBERS:
        if partial and not (folder / name).exists():
            continue
        additions, sources[name] = read_capture(folder, name)
        check_overlap(list(tracks.values()), list(additions.values()))
        tracks.update(additions)
    if not tracks:
        raise ValueError("No completed sequences")
    check_overlap(seen, list(tracks.values()))
    out.mkdir(exist_ok=False)
    events = []
    with (out / "events.jsonl").open("x") as f:
        for key, track in tracks.items():
            b = features(model, track, HZ)
            logits = [
                torch.from_numpy(h.inplace_predict(matrix(b, bool(j)), predict_type="margin"))
                for j, h in enumerate(heads)
            ]
            rows = decisions(key, logits, b)
            if rows != decisions(key, logits, b):
                raise ValueError("Replay changed")
            events.extend(rows)
            for row in rows:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            progress = assess(events)["adaptive"]
            print(json.dumps(dict(track=key, n=progress["n"], accuracy=progress["accuracy"])), flush=True)
    scores = assess(events)
    if fingerprint(model) != ENCODER:
        raise ValueError("Changed evaluation model")
    result = dict(
        sources=sources,
        models=HEADS,
        encoder=ENCODER,
        scores=scores,
        interval=confidence(events),
        complete=set(sources) == set(MEMBERS),
        passed=qualify(scores, sources),
        deployed=False,
    )
    (out / "results.tmp").write_text(json.dumps(result, allow_nan=False, indent=2))
    (out / "results.tmp").replace(out / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    run(args.root, args.folder, args.out, partial=args.partial)
