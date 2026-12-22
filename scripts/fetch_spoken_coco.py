"""Fetch human captions for scripts.spoken_coco with local checksum verification.

Run python -m scripts.fetch_spoken_coco ROOT. Requires Requests, PyArrow and
SoundFile. Roughly 6 GB of downloads. Only the validation prefix is streamed
from MIT, with overlapping retrieval audio stored once. No archive extraction.

Spoken captions by Wei-Ning Hsu, David Harwath, Christopher Song and James
Glass, 2020, MIT SpokenCOCO (CC BY-SA). Text annotations by Lin et al., ECCV
2014. Source audio is preserved bit for bit using lossless local compression.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BufferedReader, BytesIO, RawIOBase
import json
from pathlib import Path
import tarfile
import tempfile
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer
    import requests

from .spoken_coco import LABELS, TRAIN, SHARDS, digest, read_pcm, OFFICIAL

MIT = "https://data.csail.mit.edu/placesaudio/SpokenCOCO.tar.gz"
MIRROR = (
    "https://huggingface.co/datasets/whybe-choi/SpokenCOCOA2IRetrieval/resolve/"
    "72731c49562b73ea7e1cbd296c40f3924a4e5fad/"
)
SIZE = 67_782_419_442
BLOCK = 32 * 1024 * 1024


def check_range(status: int, span: str, start: int, length: int, total: int) -> None:
    if status != 206 or span != f"bytes {start}-{start + length - 1}/{total}":
        raise ValueError("Incomplete or misaligned source range")


class Archive(RawIOBase):
    def __init__(self, session: requests.Session):
        super().__init__()
        self.offset = 0
        self.part = BytesIO()
        self.session = session

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: WriteableBuffer, /) -> int:
        view = memoryview(buffer).cast("B")
        data = self.read(len(view))
        view[:len(data)] = data
        return len(data)

    def read(self, n: int | None = -1, /) -> bytes:
        if n is None or n < 0:
            raise ValueError("Only bounded tar streams are supported")
        buf = self.part.read(n)
        if buf or n == 0:
            return buf
        if self.offset >= 4_400_000_000:
            raise ValueError("Missing validation archive members")
        headers = {"Range": f"bytes={self.offset}-{self.offset+BLOCK-1}"}
        with self.session.get(MIT, headers=headers, timeout=75, stream=True) as response:
            check_range(response.status_code, response.headers.get("Content-Range", ""),
                        self.offset, BLOCK, SIZE)
            data = response.raw.read(BLOCK + 1)
            if len(data) != BLOCK:
                raise ValueError("Incomplete archive block")
            self.part = BytesIO(data)
            self.offset += BLOCK
        return self.part.read(n)


def store(folder: Path, x: np.ndarray) -> None:
    import soundfile as sf

    path = folder / (sha256(x.astype("<i2", copy=False).tobytes()).hexdigest() + ".flac")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp) / path.name
            sf.write(temp, x, 16000, subtype="PCM_16")
            temp.replace(path)
    restored, rate = sf.read(path, dtype="int16")
    if rate != 16000 or not np.array_equal(restored, x):
        raise ValueError("Lossless audio verification failed")


def shards(folder: Path, session: requests.Session) -> set[str]:
    import pyarrow.parquet as pq

    for name, checksum in SHARDS.items():
        dest = folder / name
        if not dest.is_file():
            url = MIRROR + name.replace("-", "/", 1)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                temp = Path(tmp) / name
                with session.get(url, stream=True, timeout=90) as r, temp.open("wb") as out:
                    r.raise_for_status()
                    for chunk in r.iter_content(1 << 20):
                        if out.write(chunk) != len(chunk) or out.tell() > 512_000_000:
                            raise ValueError("Invalid mirror shard")
                if digest(temp) != checksum:
                    raise ValueError("Checksum mismatch")
                temp.replace(dest)
        if digest(dest) != checksum:
            raise ValueError("Unexpected cached audio")
    return set(pq.read_table(folder / "qrels-test-00000-of-00001.parquet")["query-id"].to_pylist())


def fetch(root: Path) -> None:
    import requests

    folder = root / "external/spoken-coco"
    val = folder / "val"
    val.mkdir(exist_ok=True, parents=True)
    metadata = {"SpokenCOCO_val.json": LABELS, "SpokenCOCO_train.json": TRAIN}
    manifest: dict[str, str] = {}
    expected: dict[str, str] = {}
    with requests.Session() as session:
        mirror = shards(folder, session)
        with tarfile.open(fileobj=BufferedReader(Archive(session)), mode="r|gz", bufsize=262144) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if member.name.startswith("SpokenCOCO/wavs/val/") and name.endswith(".wav"):
                    if member.size > 2**22 or name[:-4] not in expected:
                        raise ValueError("Unexpected recording")
                    key = name[:-4]
                    if expected.pop(key) != member.name:
                        raise ValueError("Audio identity mismatch")
                    raw = tar.extractfile(member)
                    if raw is None:
                        raise ValueError("Missing audio member")
                    pcm = read_pcm(key, dict(path=name, bytes=raw.read()))
                    manifest[key] = sha256(pcm).hexdigest()
                    if key not in mirror:
                        store(val, np.frombuffer(pcm, dtype="<i2"))
                    if not expected:
                        break
                elif member.name == "SpokenCOCO/" + name and name in metadata:
                    raw = tar.extractfile(member)
                    if raw is None or member.size > 200_000_000:
                        raise ValueError("Unexpected transcript member")
                    text = raw.read()
                    if sha256(text).hexdigest() != metadata.pop(name):
                        raise ValueError("Transcript checksum mismatch")
                    (folder / name).write_bytes(text)
                    if name == "SpokenCOCO_val.json":
                        expected = {r["uttid"]: "SpokenCOCO/" + r["wav"]
                                    for item in json.loads(text)["data"] for r in item["captions"]}
    data = json.dumps(manifest, sort_keys=True).encode()
    if metadata or expected or sha256(data).hexdigest() != OFFICIAL:
        raise ValueError("Incomplete or changed MIT audio inventory")
    (folder / "mit-pcm.json").write_bytes(data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    fetch(cli.parse_args().root)
