"""Strict 64-way test on a separate bank of aerial photographic panoramas.

LiteCalib/CommonsPano (Kocur et al.) on Hugging Face, Wikimedia Commons sources.
Place the original JPGs flat in a directory named after the bank. Keep source,
photographer, license and modification entries from attribution.csv per photo.
No model feedback from this bank. No claim about individual camera altitudes.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import torch
from torch import Tensor, nn

from .live_world import initialize
from .photo_audit import count_unique, verified_training
from .seam_transfer import photos
from .world_batches import Inputs

REVISION = "365cb46c375c3119722c3755e1b950b943fb1a39"
BANK = "e021e87e60dda447e79ffa89c57522f1b6c603da902a44c3911c1f07e132ca43"


def selection(table: Path) -> list[dict]:
    with table.open(encoding="utf8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if re.search("aerial|drone|luftbild|luftaufnahme", r["title"], re.I)
            and r["author"]
            and not r["commons_restrictions"]
            and r["license_name"].startswith(("CC0", "CC BY"))
            and int(r["width"]) == 2 * int(r["height"])
            and int(r["width"]) <= 16384
        ]
    rows.sort(key=lambda r: sha256(r["pageid"].encode()).hexdigest())
    chosen: list[dict] = []
    groups: set[str] = set()
    for row in rows:
        title = re.sub("[^a-z]+", "", re.sub(r"\d+ of \d+", "", row["title"].lower()))
        if title in groups:
            continue
        if not re.fullmatch(
            r"by(?:-sa)?/(?:train|validation)/commons_[0-9]+\.jpg", row["file_name"]
        ):
            raise ValueError("Unexpected source name")
        chosen.append(row)
        groups.add(title)
        if len(chosen) == 64:
            return chosen
    raise ValueError("Need 64 distinct photo titles")


def verify(folder: Path, selected: list[dict]) -> dict[str, str]:
    files = sorted(folder.glob("*.jpg"))
    if len(files) != 64 or {p.name for p in files} != {Path(r["file_name"]).name for r in selected}:
        raise ValueError("Unexpected aerial corpus")
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    if (
        len(set(hashes.values())) != 64
        or sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != BANK
    ):
        raise ValueError("Repeated or modified aerial photograph")
    return hashes


@torch.no_grad()
def measure(net: nn.Module, x: Tensor) -> dict:
    plain = net({"panorama": x})["panorama"]
    correct = count_unique(plain, torch.arange(64))
    for seed in (139, 164, 348):
        order = torch.randperm(64, generator=torch.Generator().manual_seed(seed))
        logits = net({"panorama": x[:, :, order]})["panorama"]
        if not torch.equal(correct, count_unique(logits, order)):
            raise ValueError("Order-dependent match")
        torch.testing.assert_close(logits, plain[:, order], rtol=1e-4, atol=1e-4)
    return dict(
        correct=int(correct.sum()), n=correct.numel(), faces=correct.sum(1).tolist(), permutations=3
    )


def run(
    root: Path, initial: Path, seam: Path, training: Path, previous: Path, folder: Path, table: Path
) -> dict:
    torch.set_num_threads(2)
    torch.manual_seed(834)
    selected = selection(table)
    originals = verify(folder, selected)
    train_hashes = torch.load(seam, map_location="cpu", weights_only=True)["photos"]
    past = json.loads(previous.read_bytes())["projected"]
    held, projected = photos(folder)
    known = set(train_hashes.values()) | set(past.values())
    if (
        len(train_hashes) != 128
        or len(past) != 192
        or len(known) != 320
        or known & set(projected.values())
    ):
        raise ValueError("Incomplete or overlapping panorama banks")
    print(json.dumps(dict(epoch=0, train=128, validation=64)), flush=True)
    train = verified_training(training, train_hashes)
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, initial, None)
    if not src.seam or not src.plane:
        raise ValueError("Expected full panorama path")
    src.train_cities.append("photo_training")
    src.test_cities.append("aerial")
    src.maps["aerial"] = held
    x = src.panorama("aerial", torch.Generator().manual_seed(9483), 1.0, 0.0)

    def probe(i: int) -> dict:
        result = measure(online.model.eval(), x)
        print(
            json.dumps(
                dict(
                    epoch=i,
                    epochs=2,
                    top1=result["correct"] / 384,
                    weakest=min(result["faces"]) / 64,
                )
            ),
            flush=True,
        )
        return result

    noisy = src.panorama("aerial", torch.Generator().manual_seed(9483), 0.85, 9.0)
    before = probe(1)
    stress_before = measure(online.model.eval(), noisy)
    events = []
    for part in train.split(64):
        src.maps["photo_training"] = part
        b = src.panorama("photo_training", torch.Generator().manual_seed(0), 1.0, 0.0)
        record = online.update({"panorama": b})
        events.append(record)
        print(
            json.dumps(
                dict(
                    stream="training",
                    step=record["step"],
                    pre_update=record["counts"]["panorama"],
                    changes=record["changes"],
                )
            ),
            flush=True,
        )
    after = probe(2)
    stress_after = measure(online.model.eval(), noisy)
    return dict(
        source=source,
        training_replay=events,
        frozen=before,
        after=after,
        synthetic_corruption=dict(
            gain=0.85,
            sigma=9.0,
            seed=9483,
            frozen=stress_before,
            after=stress_after,
            passed=stress_after["correct"] >= stress_before["correct"] >= 0.9 * 384,
        ),
        original=originals,
        projected=projected,
        revision=REVISION,
        attribution=selected,
        threshold=0.9,
        passed=after["correct"] >= before["correct"] >= 0.9 * 384,
        deployed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "initial", "seam", "training", "previous", "folder", "table", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = run(
        args.root, args.initial, args.seam, args.training, args.previous, args.folder, args.table
    )
    with args.out.open("x") as target:
        json.dump(data, target, indent=2, allow_nan=False)
