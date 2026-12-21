"""Reproduce the LibriSpeech word and context selection for utterance_context.

Run 'python -m scripts.fetch_paired_speech ROOT' with the original local Fluent
archive in ROOT/external/human-intents/fluent.tar.gz. Only its PCM exclusion
hashes are used. No data is uploaded. The public downloads read transcript
columns, then only row groups containing resume or survey. Requires PyArrow
and SoundFile. Sources and changes documented in paired_speech.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import requests
import torch

from .endpoint_audio import register
from .paired_speech import PRIORITY, REVISION, records
from .recorded_words import digest

REPO = "gilkeyio/librispeech-alignments"
ORIGIN = "https://huggingface.co/datasets/" + REPO + "/resolve/" + REVISION + "/"
ARCHIVE = "c9fd67f2efa078daa84daddcad2de937eb96581c140e3131ed8cd06fbae9ba1b"
SHARDS = "cefbe360f48acceebea2fe94f1514765b8e95dd65363beb2e578f652c9716b84"


def fluent(root: Path) -> None:
    import soundfile as sf

    path = root / "external/human-intents/fluent.tar.gz"
    if digest(path) != ARCHIVE:
        raise ValueError("Expected original Fluent archive")
    hashes: set[str] = set()
    with tarfile.open(path, "r|gz") as file:
        for item in file:
            if not item.name.endswith(".wav"):
                continue
            data = file.extractfile(item) if item.isfile() else None
            if data is None or item.size > 1500000:
                raise ValueError("Unexpected audio member")
            pcm, rate = sf.read(io.BytesIO(data.read()), dtype="float32")
            if rate != 16000 or pcm.ndim != 1:
                raise ValueError("Expected 16 kHz mono recording")
            keys: set[str] = set()
            register(torch.from_numpy(pcm), keys)
            hashes.update(keys)
    save(root / "fluent-pcm.json", sorted(hashes))


def save(path: Path, value: object) -> None:
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


class Remote(io.RawIOBase):
    """Bounded random reads with a single cached row group."""

    def __init__(self, name: str, size: int) -> None:
        super().__init__()
        self.url = ORIGIN + name
        self.size = size
        self.pos = self.offset = 0
        self.cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        value = (0, self.pos, self.size)[whence] + offset
        if not 0 <= value <= self.size:
            raise ValueError("Invalid location")
        self.pos = value
        return value

    def read(self, size: int = -1) -> bytes:
        n = min(size, self.size - self.pos)
        if n == 0:
            return b""
        if not 0 < n <= 48_000_000:
            raise ValueError("Unexpected range length")
        low = self.pos - self.offset
        span = f"{self.pos}-{self.pos+n-1}"
        if 0 <= low and low+n <= len(self.cache):
            data = self.cache[low:low+n]
        else:
            headers = {"Range": "bytes=" + span}
            with requests.get(self.url, headers=headers, timeout=(10, 45), stream=True) as res:
                res.raise_for_status()
                if res.status_code != 206 or res.headers.get("Content-Range") != f"bytes {span}/{self.size}":
                    raise ValueError("Server did not honor range")
                data = res.raw.read(n+1)
            if len(data) != n:
                raise ValueError("Truncated or oversized response")
        self.pos += n
        return data


def aligned(row: dict, text: str) -> list[list]:
    import soundfile as sf

    if row["transcript"].lower().strip() != text:
        raise ValueError("Text and audio indexes disagree")
    audio = sf.info(io.BytesIO(row["audio"]["bytes"]))
    if audio.channels != 1 or audio.samplerate != 16000:
        raise ValueError("Unexpected sample rate or channels")
    spans = []
    for entry in row["words"]:
        w = entry["word"].strip().lower()
        if w not in PRIORITY or w not in text.split():
            continue
        a, b = [round(entry[k] * 16000) for k in ("start", "end")]
        if 0 <= a < b <= audio.frames and 1800 <= b-a <= 24000:
            spans.append([w, a, b])
    return spans


def fetch(folder: Path, i: int, name: str, size: int) -> None:
    import pyarrow.parquet as pq

    index = folder / f"empirical-{i:03d}.json"
    target = folder / f"extract-{i:03d}.json"
    if index.exists() and target.exists():
        return
    src = Remote(name, size)
    file = pq.ParquetFile(src)
    transcripts = file.read(columns=["transcript"]).column(0).to_pylist()
    counts: Counter[str] = Counter()
    labels = {}
    for j, line in enumerate(transcripts):
        text = line.strip().lower()
        matches = set(PRIORITY).intersection(text.split())
        if matches:
            labels[j] = text
            counts.update(matches)
    save(index, dict(index=i, shard=name, counts=counts, labels=labels, size=len(transcripts)))
    start = 0
    selected = []
    for k in range(file.num_row_groups):
        group = file.metadata.row_group(k)
        offset, start = start, start + group.num_rows
        positions = [j for j in range(offset, start) if j in labels]
        if not any({"resume", "survey"}.intersection(labels[j].split()) for j in positions):
            continue
        first, last = group.column(0), group.column(group.num_columns - 1)
        begin = first.dictionary_page_offset or first.data_page_offset
        end = (last.dictionary_page_offset or last.data_page_offset) + last.total_compressed_size
        src.seek(begin)
        src.cache = src.read(end-begin)
        src.offset = begin
        block = file.read_row_group(k, columns=["audio", "words", "id", "transcript", "subset"],
                                    use_threads=False)
        for j in positions:
            row = block.slice(j-offset, 1).to_pylist()[0]
            spans = aligned(row, labels[j])
            if not spans:
                continue
            raw = row["audio"]["bytes"]
            key = sha256(raw).hexdigest()
            (folder / "words" / key).write_bytes(raw)
            selected.append(dict(index=j, source=row["id"], sha256=key, labels=spans,
                                 subset=row["subset"], speaker=row["id"].split("-")[0],
                                 shard=REVISION, text=labels[j]))
    if start != len(transcripts):
        raise ValueError("Missing row group")
    save(target, selected)


def run(root: Path) -> None:
    folder = root / "external/libriscan"
    (folder / "words").mkdir(parents=True, exist_ok=True)
    info = folder / "gilkeyio-librispeech-alignments.json"
    if not info.exists():
        response = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}",
                                params={"blobs": "true"}, timeout=30)
        response.raise_for_status()
        save(info, response.json())
    data = json.loads(info.read_bytes())
    names = [(r["rfilename"], r["size"]) for r in data["siblings"] if "/train_" in r["rfilename"]]
    if data["sha"] != REVISION or sha256(json.dumps(names).encode()).hexdigest() != SHARDS:
        raise ValueError("Unrecognized release")
    for i, (name, size) in enumerate(names):
        fetch(folder, i, name, size)
        print(i + 1, len(names), flush=True)
    print("Verified recordings", len(list(records(folder))))
    if not (root / "fluent-pcm.json").exists():
        fluent(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
