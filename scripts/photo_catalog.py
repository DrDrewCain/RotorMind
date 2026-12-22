"""Recreate the pre-inference CommonsPano plan and optionally fetch its JPEGs.

Place the pinned attribution.csv in ROOT/external/commons-attribution.csv.
Run python -m scripts.photo_catalog ROOT [--fetch] before scripts.photo_screen.
Preserve the original metadata and per-photograph license terms.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import time

from PIL import Image

from .aerial_replay import selection
from .photo_screen import POLICY, contacts, identity, read
from .recorded_words import digest


def topic(row: dict) -> str:
    return identity(
        re.sub(r"[0-9]+|File:|\.jpg|panorama|equirectangular|view", "", row["title"], flags=re.I)
    )


def eligible(row: dict, prior: set[str]) -> bool:
    reject = (
        r"synth|model|render|3d\b|mars |unreal|virtual|blender|simulat|illustration|celestia|"
        r"planetarium|drawing|video game|fake|ai.generated|minecraft|texture|artificial|"
        r"cartoon|panoramic view of earth"
    )
    return (
        not contacts(row) & prior
        and int(row["width"]) == 2 * int(row["height"])
        and row["license_name"].startswith(("CC0", "CC BY"))
        and not row["commons_restrictions"]
        and not re.search(reject, row["title"], re.I)
        and len(topic(row)) > 4
        and bool(re.fullmatch(r"by(?:-sa)?/(?:train|validation)/commons_[0-9]+\.jpg", row["file_name"]))
    )


def plan(external: Path) -> dict:
    table = external / "commons-attribution.csv"
    if digest(table) != read(POLICY)["table"]:
        raise ValueError("Different CommonsPano release")
    prior = {""}.union(*(contacts(row) for row in selection(table)))
    info = read(external / "all-hdri.json")
    for group in ("photos", "real-eval", "fresh-photo"):
        for path in (external / group).glob("*.jpg"):
            prior.update(identity(k) for k in info[path.stem]["authors"])
    with table.open(encoding="utf8", newline="") as src:
        rows = [row for row in csv.DictReader(src) if eligible(row, prior)]
    rows.sort(key=lambda r: sha256(("field-07/" + r["pageid"]).encode()).hexdigest())
    # Reserve frequent contributors for training, capping repeats in each round.
    totals = Counter(identity(r["uploader"]) for r in rows)
    used: Counter[str] = Counter()
    seen: set[str] = set()
    train: list[dict] = []
    for limit in range(1, 6):
        for row in rows:
            if (
                totals[identity(row["uploader"])] < 20
                or topic(row) in seen
                or max(used[k] for k in contacts(row)) >= limit
            ):
                continue
            train.append(row)
            used.update(contacts(row))
            seen.add(topic(row))
            if len(train) == 144:
                break
        if len(train) == 144:
            break
    test = []
    for row in rows:
        if contacts(row) & used.keys() or topic(row) in seen:
            continue
        test.append(row)
        used.update(contacts(row))
        seen.add(topic(row))
        if len(test) == 212:
            break
    return dict(test=test, train=train)


def fetch(folder: Path, row: dict, revision: str) -> None:
    import requests

    path = folder / Path(row["file_name"]).name
    sidecar = path.with_suffix(".jpg.json")
    if (
        path.exists()
        and sidecar.exists()
        and read(sidecar) == dict(**row, revision=revision, sha256=digest(path))
    ):
        return
    time.sleep(0.5)
    url = (
        "https://huggingface.co/datasets/LiteCalib/CommonsPano/resolve/"
        + revision
        + "/"
        + row["file_name"]
    )
    with requests.get(url, stream=True, timeout=(10, 30)) as response:
        response.raise_for_status()
        expected = next(
            (
                r.headers["x-linked-etag"].strip('"')
                for r in response.history
                if "x-linked-etag" in r.headers
            ),
            None,
        )
        raw = response.raw.read(32_000_001)
    if len(raw) > 32_000_000 or sha256(raw).hexdigest() != expected:
        raise ValueError("Unverified CommonsPano object")
    with Image.open(io.BytesIO(raw)) as im:
        if im.format != "JPEG" or im.size != (int(row["width"]), int(row["height"])):
            raise ValueError("Unexpected JPEG")
        im.verify()
    path.write_bytes(raw)
    sidecar.write_text(json.dumps(dict(**row, revision=revision, sha256=expected), indent=2))


def prepare(root: Path, download: bool) -> None:
    external = root / "external"
    folder = external / "commons-field"
    policy = read(POLICY)
    rows = plan(external)
    payload = json.dumps(rows, indent=2).encode()
    if sha256(payload).hexdigest() != policy["plan"]:
        raise ValueError("Candidate selection changed")
    folder.mkdir(exist_ok=True)
    (folder / "plan.json").write_bytes(payload)
    if download:
        for row in rows["test"] + rows["train"]:
            fetch(folder, row, policy["revision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    prepare(args.root, args.fetch)
