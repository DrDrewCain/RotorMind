"""Lock a photographer-disjoint real-panorama stream before inference.

Source: LiteCalib/CommonsPano, Kocur et al., CC BY 4.0 metadata.
Keep the original attribution.csv, photographer, licence and modifications
with the local source files. The manifest contains no image pixels.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

import numpy as np
from PIL import Image
import torch
from torch import Tensor

from .aerial_replay import selection, verify
from .recorded_words import digest
from .seam_transfer import project

POLICY = Path(__file__).resolve().parents[1] / "configs/replay/photo-stream.json"


def identity(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", value.casefold()) if c.isalnum())


def contacts(row: dict) -> set[str]:
    return {identity(row["author"]), identity(row["uploader"])}


def similarity(grid: Tensor) -> Tensor:
    """Normalized RGB correlation maximized over every cyclic longitude shift."""
    if grid.ndim != 4 or grid.shape[1:] != (16, 32, 3) or not grid.isfinite().all():
        raise ValueError("Invalid thumbnail")
    x = grid.float().permute(0, 1, 3, 2).flatten(1, 2)
    x = x - x.mean((1, 2), keepdim=True)
    norm = x.norm(dim=(1, 2), keepdim=True)
    if (norm < 1e-6).any():
        raise ValueError("Flat panorama")
    z = torch.fft.rfft(x / norm, dim=2).permute(2, 0, 1)
    rows = []
    for group in z.split(64, dim=1):
        cross = group @ z.mH
        rows.append(torch.fft.irfft(cross, n=32, dim=0).amax(0))
    return torch.cat(rows)


def pixels(path: Path) -> tuple[Tensor, Tensor]:
    with Image.open(path) as im:
        if im.width != 2 * im.height or im.width > 16384:
            raise ValueError("Invalid original panorama")
        im.draft("RGB", (768, 384))
        rgb = im.convert("RGB").resize((1024, 512), Image.Resampling.LANCZOS)
        cube = project(torch.from_numpy(np.array(rgb)))
        grid = torch.from_numpy(np.array(rgb.resize((32, 16), Image.Resampling.LANCZOS)))
    return cube, grid


def projected(x: Tensor) -> str:
    return sha256(x.numpy().tobytes()).hexdigest()


def read(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def screen(root: Path, review: Path, out: Path) -> None:
    """Perform all eligibility decisions without loading the candidate model."""
    torch.set_num_threads(2)
    external = root / "external"
    folder = external / "commons-field"
    policy = read(POLICY)
    table = external / "commons-attribution.csv"
    if digest(table) != policy["table"] or digest(folder / "plan.json") != policy["plan"]:
        raise ValueError("Modified source selection")
    aerial = selection(table)
    prior_files = verify(external / "commons-aerial", aerial)
    with table.open(encoding="utf8", newline="") as src:
        catalog = {r["pageid"]: r for r in csv.DictReader(src)}
    old = read(root / "panorama-192-paired.json")["projected"]
    training = torch.load(root / "seam-photos/seam.pt", map_location="cpu", weights_only=True)["photos"]
    prior = {**old, **training, **read(root / "aerial-final.json")["projected"]}
    if len(prior) != 384 or len(set(prior.values())) != 384:
        raise ValueError("Incomplete previous banks")
    info = read(external / "all-hdri.json")
    forbidden = {""}.union(*(contacts(r) for r in aerial))
    raw: set[str] = set()
    hashes: set[str] = set()
    grids: list[Tensor] = []
    for group in ("photos", "real-eval", "fresh-photo", "commons-aerial"):
        for path in sorted((external / group).glob("*.jpg")):
            cube, grid = pixels(path)
            value = projected(cube)
            original = digest(path)
            if prior.get(path.name) != value or (
                group == "commons-aerial" and prior_files[path.name] != original
            ):
                raise ValueError("Changed previous photo")
            hashes.add(value)
            raw.add(original)
            grids.append(grid)
            if group != "commons-aerial":
                forbidden.update(identity(k) for k in info[path.stem]["authors"])
    if len(raw) != 384 or len(hashes) != 384 or len(grids) != 384:
        raise ValueError("Missing prior images")
    plan = read(folder / "plan.json")
    excluded = read(review)
    candidates = []
    for role in ("test", "train"):
        for row in plan[role]:
            key = row["pageid"]
            if key in excluded:
                continue
            if (
                not key.isdigit()
                or row != catalog[key]
                or contacts(row) & forbidden
                or row["commons_restrictions"]
                or not row["license_name"].startswith(("CC BY", "CC0"))
            ):
                raise ValueError("Ineligible source or reused photographer")
            path = folder / ("commons_" + key + ".jpg")
            meta = read(path.with_suffix(".jpg.json"))
            checksum = digest(path)
            if meta != dict(**row, revision=policy["revision"], sha256=checksum):
                raise ValueError("Image or identity changed since acquisition")
            cube, grid = pixels(path)
            value = projected(cube)
            if checksum in raw or value in hashes:
                excluded[key] = "Exact duplicate"
                continue
            hashes.add(value)
            raw.add(checksum)
            grids.append(grid)
            candidates.append(dict(role=role, pageid=key, sha256=checksum, projected=value))
    corr = similarity(torch.stack(grids))
    selected: list[dict] = []
    counts = {"test": 0, "train": 0}
    maxima = []
    for i, r in enumerate(candidates, 384):
        role = r["role"]
        if counts[role] >= dict(test=192, train=128)[role]:
            continue
        peak = float(corr[i, :i].max())
        if peak >= 0.985:
            excluded[r["pageid"]] = "Near duplicate"
            continue
        if role == "test":
            people = contacts(catalog[r["pageid"]])
            if people & forbidden:
                raise ValueError("Repeated test identity")
            forbidden.update(people)
        elif contacts(catalog[r["pageid"]]) & forbidden:
            raise ValueError("Test creator in update bank")
        selected.append(r)
        counts[role] += 1
        maxima.append(peak)
    if counts != {"test": 192, "train": 128}:
        raise ValueError(f"Insufficient eligible photographs {counts}")
    lock = dict(
        policy=digest(POLICY),
        review=digest(review),
        prior=384,
        selected=selected,
        excluded=excluded,
        maximum_correlation=max(maxima),
        counts=counts,
    )
    with out.open("x") as f:
        json.dump(lock, f, indent=2, allow_nan=False)
    print(counts, lock["maximum_correlation"], digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    screen(args.root, args.review, args.out)
