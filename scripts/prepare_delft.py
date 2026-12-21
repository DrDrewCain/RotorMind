"""Prepare external/flight45 from the inner dataset ZIP of 4TU 14214236.v1."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo


def selection(entries: list[ZipInfo]) -> tuple[bytes, list[ZipInfo]]:
    poses = [f for f in entries if re.fullmatch(r"dataset/[0-9]+/optitrack\.csv", f.filename)]
    chosen = sorted(poses, key=lambda f: f.header_offset)[:192]
    config = Path(__file__).resolve().parents[1] / "configs/replay/flight-delft.json"
    spec = json.loads(config.read_bytes())
    manifest = dict(
        source=spec["source"],
        url="https://data.4tu.nl/file/b74ea8f4-b20e-4b3e-9399-826a7953475d/a1cd3fba-09c4-4c84-a3e4-2daf502b18e4",
        purpose=(
            "Training only. Trial 1 used to inspect format. First 192 OptiTrack CSVs in physical archive order. "
            "Disclose any unavailable files and invalid segments, no substitutions. "
            "No training from earlier validation, previous external tests or development. "
            "Do not report this archive as independent validation."
        ),
        roster=[
            dict(trial=int(f.filename.split("/")[1]), size=f.file_size, crc=f.CRC) for f in chosen
        ],
    )
    raw = json.dumps(manifest, indent=2).encode()
    if sha256(raw).hexdigest() != spec["selection"]:
        raise ValueError("Unexpected Delft selection")
    return raw, chosen


def prepare(archive: Path, out: Path) -> None:
    with ZipFile(archive) as z:
        raw, chosen = selection(z.infolist())
        out.mkdir(parents=True, exist_ok=False)
        folder = out / "oda"
        folder.mkdir()
        for info in chosen:
            trial = int(info.filename.split("/")[1])
            (folder / f"{trial}.csv").write_bytes(z.read(info))
        (out / "selection.json").write_bytes(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.out)
