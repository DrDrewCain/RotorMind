"""Build stereo_flight banks from the original EuRoC sequence ZIPs.

Use python -m scripts.prepare_stereo ROOT ARCHIVES BANK with ROOT/euroc/NAME.csv
and ARCHIVES/NAME.zip for each EuRoC flight. No network or archived paths are used
for writing files. Only the image pairs required for replay are retained.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from .recorded_eval import EUROC, TRAIN
from .recorded_words import digest
from .stereo_flight import extract, image_indices


def resize(raw: bytes) -> bytes:
    import cv2

    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != (480, 752) or image.dtype != np.uint8:
        raise ValueError("Invalid EuRoC grayscale frame")
    small = cv2.resize(image, (376, 240), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("Cannot encode stereo frame")
    return png.tobytes()


def prepare(root: Path, name: str, archive: Path) -> dict:
    if name not in EUROC:
        raise ValueError("Unknown flight")
    ref = root / "euroc" / (name + ".csv")
    dest = root / "external/vision-eth" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as src, TemporaryDirectory(dir=dest.parent) as stage:
        out = Path(stage)
        if (
            len(src.namelist()) != len(set(src.namelist()))
            or src.read("mav0/state_groundtruth_estimate0/data.csv") != ref.read_bytes()
        ):
            raise ValueError("Duplicate ZIP entry or wrong reference")
        stamps = np.loadtxt(ref, delimiter=",", skiprows=1, dtype=np.int64, usecols=0)
        cameras = []
        times = []
        for cam in ("cam0", "cam1"):
            base = f"mav0/{cam}/"
            calib = src.read(base + "sensor.yaml")
            (out / (cam + ".yaml")).write_bytes(calib)
            ticks = sorted(int(Path(p).stem) for p in src.namelist() if re.fullmatch(base + r"data/[0-9]+\.png", p))
            cameras.append(dict(calib=sha256(calib).hexdigest(), images=len(ticks)))
            times.append(ticks)
        points = image_indices(stamps, times[0], times[1], train=name in TRAIN)
        frames = []
        with ZipFile(out / "pair.zip", "w") as dst:
            for tick, stamp in points.items():
                hashes = []
                for cid in (0, 1):
                    raw = src.read(f"mav0/cam{cid}/data/{stamp}.png")
                    resized = resize(raw)
                    dst.writestr(f"{tick}-{cid}.png", resized)
                    hashes.append([sha256(raw).hexdigest(), sha256(resized).hexdigest()])
                frames.append([tick, stamp, int(stamps[tick]), *hashes])
        record = dict(
            sha256=digest(archive), reference=digest(ref), cameras=cameras, frames=frames,
            unpaired=len(set(times[0]) ^ set(times[1])), sha_pairs=digest(out / "pair.zip"),
        )
        (out / "meta.json").write_text(json.dumps(record))
        out.rename(dest)
        return record


def build(root: Path, archives: Path, bank: Path, name: str) -> None:
    if name not in EUROC:
        raise ValueError("Unknown flight")
    archive = archives / (name + ".zip")
    manifest = root / "external/vision-eth" / name / "meta.json"
    if not manifest.exists():
        prepare(root, name, archive)
    elif archive.exists() and json.loads(manifest.read_bytes())["sha256"] != digest(archive):
        raise ValueError("Original archive changed")
    data = extract(root, name)
    bank.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=bank) as folder:
        path = Path(folder) / (name + ".pt")
        torch.save(data, path)
        audit = dict(**data["audit"], sha=digest(path))
        meta = path.with_suffix(".json")
        meta.write_text(json.dumps(audit, allow_nan=False))
        path.replace(bank / path.name)
        meta.replace(bank / meta.name)
        print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    import cv2

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archives", "bank"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--flight", choices=EUROC)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    for flight in (args.flight,) if args.flight else EUROC:
        build(args.root, args.archives, args.bank, flight)
