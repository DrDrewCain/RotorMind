"""Download only the MSWC English shards needed for the 17-word experiment.

Run explicitly with a local output folder. Transfers about 10.7 GB, discards
each compressed audio archive after checking it and retaining the matched words.
Source: MLCommons/ml_spoken_words. No credentials or uploaded data.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import requests

from .field_vocabulary import INDEX_HASH, REVISION, WORDS, SELECTION, provenance
from .recorded_words import digest

BASE = "https://huggingface.co/datasets/MLCommons/ml_spoken_words/resolve/" + REVISION + "/"
TREE = "https://huggingface.co/api/datasets/MLCommons/ml_spoken_words/tree/" + REVISION + "/"
SHARDS = "1af8687c7f9e4001015eb2ffd3f20072f24b019f79dce5052b7a8dbf7b6d6d85"


def download(name: str, path: Path, expected: str) -> None:
    if path.exists():
        if digest(path) != expected:
            raise ValueError("Local archive checksum failed")
        return
    with TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "archive"
        with (
            requests.get(BASE + name, stream=True, timeout=(15, 90)) as response,
            part.open("xb") as target,
        ):
            response.raise_for_status()
            for chunk in response.iter_content(262144):
                target.write(chunk)
                if target.tell() > 512_000_000:
                    raise ValueError("Unexpected archive size")
        if digest(part) != expected:
            raise ValueError("Unexpected audio archive")
        part.replace(path)


def select(index: Path) -> dict[str, dict[str, dict]]:
    wanted = {w.encode() for w in WORDS}
    groups: dict[str, dict[str, dict]] = defaultdict(dict)
    with tarfile.open(index, "r|gz") as data:
        for member in data:
            if member.name not in ("train.csv", "dev.csv", "test.csv"):
                continue
            fold = member.name.split(".")[0]
            lines = data.extractfile(member)
            assert lines is not None
            next(lines)
            for i, line in enumerate(lines):
                if line.split(b"/", 1)[0] not in wanted:
                    continue
                link, word, valid, speaker, _ = line.decode().strip().split(",")
                if valid != "True":
                    continue
                name = f"data/opus/en/{fold}/audio/{i//60000}.tar.gz"
                key = link.replace("/", "_")
                groups[name][key] = dict(
                    key=key,
                    word=word,
                    fold=fold,
                    archive=name,
                    speaker=sha256(speaker.encode()).hexdigest(),
                )
    return groups


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "splits.tar.gz"
    download("data/splits/en/splits.tar.gz", index, INDEX_HASH)
    targets = select(index)
    hashes = {}
    for fold in ("train", "dev", "test"):
        reply = requests.get(TREE + "data/opus/en/" + fold + "/audio", timeout=30)
        reply.raise_for_status()
        hashes.update({f["path"]: f["lfs"]["oid"] for f in reply.json() if "lfs" in f})
    signature = "".join(k + ":" + hashes[k] + "\n" for k in sorted(targets))
    if sha256(signature.encode()).hexdigest() != SHARDS:
        raise ValueError("Unverified corpus shards")
    files = folder / "spoken"
    files.mkdir(exist_ok=True)
    rows = []
    for n, (name, keys) in enumerate(sorted(targets.items()), 1):
        group = name.split("/")[3] + "-" + Path(name).name.split(".")[0]
        meta = files / (group + ".json")
        if meta.exists():
            rows.extend(json.loads(meta.read_bytes()))
            continue
        entries = []
        with TemporaryDirectory(dir=folder) as tmp:
            archive = Path(tmp) / "audio"
            download(name, archive, hashes[name])
            with tarfile.open(archive, "r|gz") as data:
                for item in data:
                    if item.name not in keys:
                        continue
                    if not item.isfile() or not 0 < item.size <= 100000:
                        raise ValueError("Unexpected speech file")
                    stream = data.extractfile(item)
                    assert stream is not None
                    raw = stream.read()
                    key = sha256(raw).hexdigest()
                    (files / (key + ".opus")).write_bytes(raw)
                    entries.append(dict(keys[item.name], sha256=key))
        if len(entries) != len(keys):
            raise ValueError("Missing recordings")
        meta.write_text(json.dumps(entries))
        rows.extend(entries)
        print(n, len(targets), name, len(entries), flush=True)
    if provenance(rows) != SELECTION:
        raise ValueError("Unverified selection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    fetch(parser.parse_args().folder)
