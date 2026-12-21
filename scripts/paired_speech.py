"""Acoustic pairs from contiguous human speech, for research only.

LibriSpeech, Panayotov et al., https://www.openslr.org/12/ (CC BY 4.0).
Montreal Forced Aligner timestamps from gilkeyio/librispeech-alignments on Hugging Face.
A word cut from a book is acoustic supervision, never a verified command.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

from .endpoint_audio import WORD_TARGETS, register
from .recorded_words import digest
from .voice_experiment import encode, microphone
from .voice_transfer import SpeechFeatures

REVISION = "0daa1eb43dda38ee6ce752e785555380e5628f5c"
RECORDS = "092a1d3e6714c1921f66225baf23d76ff9fbccdbc86458e8bd294b5644f1db3e"
FLUENT = "5b3a2d8c50754317a9468fedaece4456beee7728ab9d7736e4e0562fcebf6b0a"
PRIORITY = "resume survey stop pause home fly red green yellow blue purple orange parcel".split()
POSSESSIVE = set("a an the this his her my your our".split())


def choose(record: dict, samples: int) -> tuple[str, int, int] | None:
    text = record["text"].lower().split()
    if len(text) < 4:
        return None
    allowed = []
    for word, start, end in record["labels"]:
        if (
            word not in PRIORITY
            or word not in text
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= samples
        ):
            raise ValueError("Invalid alignment")
        if text.count(word) != 1 or not 1800 <= end - start <= 24000:
            continue
        i = text.index(word)
        if word == "resume" and (
            (i > 0 and text[i - 1] in POSSESSIVE) or text[i + 1 : i + 2] == ["of"]
        ):
            continue
        allowed.append((PRIORITY.index(word), start, end))
    if not allowed:
        return None
    rank, a, b = min(allowed)
    return PRIORITY[rank], a, b


def crop(wave: Tensor, a: int, b: int) -> tuple[Tensor, Tensor] | None:
    if wave.ndim != 1 or not 0 <= a < b <= len(wave) or not wave.isfinite().all():
        raise ValueError("Invalid source")
    word = wave[max(0, a - 400) : b + 400]
    margin = min(32000, (80000 - (b - a)) // 2)
    if margin <= 0:
        return None
    context = wave[max(0, a - margin) : b + margin]
    if len(context) - len(word) < 16000:
        return None
    return word, context


def trim(wave: Tensor) -> Tensor:
    """Use energy only, irrespective of the transcription or proposed intent."""
    if wave.ndim != 1 or len(wave) < 256 or not wave.isfinite().all():
        raise ValueError("Invalid window")
    if len(wave) < 320:
        return wave
    power = wave.unfold(0, 320, 160).square().mean(1)
    threshold = max(1e-12, float(torch.quantile(power, 0.98)) * 10 ** -3.5)
    active = (power > threshold).nonzero().flatten()
    if not len(active):
        return wave
    return wave[max(0, int(active[0]) * 160 - 1600) : int(active[-1]) * 160 + 1920]


def records(folder: Path) -> Iterator[dict]:
    release = json.loads((folder / "gilkeyio-librispeech-alignments.json").read_bytes())
    if release["sha"] != REVISION:
        raise ValueError("Unrecognized alignment release")
    files = [e["rfilename"] for e in release["siblings"] if "/train_" in e["rfilename"]]
    if len(files) != 129:
        raise ValueError("Incomplete train split")
    seen = set()
    selected = []
    for i, name in enumerate(files):
        ref = json.loads((folder / f"empirical-{i:03d}.json").read_bytes())
        if ref["shard"] != name or ref["index"] != i:
            raise ValueError("Shard mismatch")
        for r in json.loads((folder / f"extract-{i:03d}.json").read_bytes()):
            if (
                r["source"] in seen
                or r["speaker"] != r["source"].split("-")[0]
                or r["shard"] != REVISION
                or not name.startswith("data/" + r["subset"].replace("-", "_") + "-")
                or r["text"] != ref["labels"][str(r["index"])]
            ):
                raise ValueError("Unverified recording")
            seen.add(r["source"])
            selected.append(r)
    if sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest() != RECORDS:
        raise ValueError("Selection checksum failed")
    yield from selected


def prepare(root: Path, device: str) -> dict:
    import soundfile as sf

    folder = root / "external/libriscan"
    exclusions = root / "media-input.pt"
    fluent = root / "fluent-pcm.json"
    known = set(torch.load(exclusions, map_location="cpu", weights_only=True)["hashes"])
    if digest(fluent) != FLUENT:
        raise ValueError("Changed evaluation exclusion set")
    hashes = set(json.loads(fluent.read_bytes()))
    if len(hashes) < 30042 or known & hashes:
        raise ValueError("Missing or overlapping test audio")
    known.update(hashes)
    x: list[Tensor] = []
    labels = []
    sources = set()
    speakers = set()
    per_word: dict[str, set[str]] = {}
    files = []
    for row in records(folder):
        key = row["sha256"]
        if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
            raise ValueError("Invalid content address")
        binary = (folder / "words" / key).read_bytes()
        if sha256(binary).hexdigest() != key:
            raise ValueError("Changed source")
        audio, rate = sf.read(BytesIO(binary), dtype="float32")
        if rate != 16000 or audio.ndim != 1 or not np.isfinite(audio).all():
            raise ValueError("Expected finite mono audio at 16 kHz")
        wave = torch.from_numpy(audio)
        selected = choose(row, len(wave))
        if selected is None:
            continue
        label, a, b = selected
        pair = crop(wave, a, b)
        if pair is None:
            continue
        register(wave, known)
        for part in pair:
            if len(part) != len(wave):
                register(part, known)
        x.extend(pair)
        labels.append(label)
        speakers.add(row["speaker"])
        per_word.setdefault(label, set()).add(row["speaker"])
        sources.add(row["source"])
        files.append(key)
    if not labels or len(sources) != len(labels):
        raise ValueError("Expected one pair per recording")
    encoder = SpeechFeatures(root / "external/voice-audit-weights/base.en.pt", device)
    features = torch.cat([encode(encoder, microphone(x[i:i+64])) for i in range(0, len(x), 64)])
    return dict(
        singles=features[::2].contiguous(), context=features[1::2].contiguous(),
        y=torch.tensor([WORD_TARGETS.get(k, 0) for k in labels]),
        details=dict(counts=dict(Counter(labels)), speakers=len(speakers), pairs=len(labels),
                     word_speakers={k:len(v) for k,v in per_word.items()},
                     release=REVISION, prior=digest(exclusions), fluent=digest(fluent),
                     recordings=sha256("".join(files).encode()).hexdigest()),
    )
