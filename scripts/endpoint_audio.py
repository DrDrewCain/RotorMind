"""Prepare human utterances for an offline endpoint experiment. No generated audio.

Household commands by Adam Jones (CC BY 4.0), filtered to one microphone:
https://huggingface.co/datasets/domdomegg/home-voice-commands
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Iterator
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from src.speech.audio import pcm_bytes
from src.speech.command_encoder import MAX_SAMPLES
from . import field_vocabulary as mswc
from .home_transfer import partition, recordings
from .human_projection import words
from .industrial_voice import decode, observations
from .recorded_words import digest
from .robot_voice_replay import existing, label, read_bank, speaker_groups
from .voice_experiment import encode, microphone
from .voice_transfer import SpeechFeatures

ASSISTANT_TEST = "5bcece89a22e55e98e6a736daff510d98fe899a43cd8ee76f2873ec3a469dc6a"
WORD_TARGETS = {"stop": 1, "pause": 1, "resume": 2, "survey": 4}
Example = tuple[int, Tensor]


def windows(wave: Tensor) -> list[Tensor]:
    """Crop only quiet margins at utterance end. Keep interior gaps, including negations."""
    if (
        wave.ndim != 1
        or not 256 <= len(wave) <= 30 * 16000
        or not wave.is_floating_point()
        or not wave.isfinite().all()
    ):
        raise ValueError("Expected finite mono 16 kHz audio up to 30 seconds")
    if len(wave) <= 16000:
        return [wave]
    signal = wave[1:] - 0.97 * wave[:-1]
    energy = signal.unfold(0, 320, 160).square().mean(1)
    floor, high = torch.quantile(energy.float(), torch.tensor([0.15, 0.98]))
    threshold = max(4 * float(floor), 0.0032 * float(high), 1e-12)
    sustained = (energy > threshold).unfold(0, 5, 1).sum(1) >= 3
    active = sustained.nonzero().flatten()
    if active.numel():
        start = max(0, int(active[0]) * 160 - 2400)
        end = (int(active[-1]) + 6) * 160 + 2400
        wave = wave[start:end]
    if len(wave) <= MAX_SAMPLES:
        return [wave]
    span = len(wave) - MAX_SAMPLES
    steps = (span + 63999) // 64000
    return [wave[i : i + MAX_SAMPLES] for i in (j * span // steps for j in range(steps + 1))]


def assistant(path: Path) -> Iterator[tuple[str, Tensor]]:
    """Adam Jones, domdomegg/home-voice-commands on Hugging Face, CC BY 4.0.
    Test split revision 57e2e217768c2f80cb70a2f377d4cd41bbe1578c. Decode one mic per phrase.
    """
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    if digest(path) != ASSISTANT_TEST:
        raise ValueError("Wrong test release")
    seen = set()
    columns = ["phrase_id", "subset", "sample_rate", "is_best_mic", "audio"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
        for row in batch.to_pylist():
            if not row["is_best_mic"]:
                continue
            if row["phrase_id"] in seen or row["subset"] not in ("live", "guided"):
                raise ValueError("Repeated request or unknown source")
            seen.add(row["phrase_id"])
            x, rate = sf.read(BytesIO(row["audio"]["bytes"]), dtype="float32")
            if rate != row["sample_rate"] or rate not in (16000, 48000) or x.ndim != 1:
                raise ValueError("Invalid microphone data")
            if rate == 48000:
                x = resample_poly(x, 1, 3)
            yield row["subset"], torch.from_numpy(np.ascontiguousarray(x))
    if len(seen) != 916:
        raise ValueError("Incomplete test release")


def register(wave: Tensor, seen: set[str]) -> None:
    raw = wave.numpy()
    keys = {
        sha256(pcm_bytes(raw)).hexdigest(),
        sha256(np.clip(np.rint(raw * 32768), -32768, 32767).astype("<i2").tobytes()).hexdigest(),
    }
    if keys & seen:
        raise ValueError("Overlapping PCM")
    seen.update(keys)


def prepare(root: Path, out: Path, device: str) -> None:
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    ext = root / "external"
    enc = SpeechFeatures(ext / "voice-audit-weights/base.en.pt", device)
    index: dict[str, dict] = {}

    def store(name: str, items: list[Example], meta: list[dict] | None = None) -> None:
        clips = [windows(w) for _, w in items]
        chunks = [w for parts in clips for w in parts]
        features = torch.cat(
            [encode(enc, microphone(chunks[i : i + 40])) for i in range(0, len(chunks), 40)]
        )
        path = out / (name + ".pt")
        torch.save(
            dict(
                x=features,
                y=torch.tensor([t for t, _ in items]),
                lengths=torch.tensor([len(w) for _, w in items]),
                counts=torch.tensor(list(map(len, clips))),
                meta=meta,
            ),
            path,
        )
        index[name] = dict(
            sha256=digest(path),
            clips=len(items),
            windows=len(chunks),
            cropped=sum(
                len(ws) == 1 and len(ws[0]) < len(w)
                for (_, w), ws in zip(items, clips, strict=True)
            ),
            targets=Counter(t for t, _ in items),
        )
        print(json.dumps({name: index[name]}), flush=True)

    known = existing(root)
    robot, audio = read_bank(ext / "vocub.tar.gz", known)
    for wave in audio:
        register(wave, known)
    for fold, ids in speaker_groups(robot).items():
        store(
            "robot-" + fold,
            [(label(robot[i]["phrase"]), audio[i]) for i in ids],
            [robot[i] for i in ids],
        )
    del audio
    groups = partition(recordings(ext / "mivia-source", set()))
    for fold, rows in groups.items():
        store("home-" + fold, [(3 if t == 6 else 0, w) for _, _, t, w in rows])
    factory = ext / "testset.zip"
    _, details = observations(factory, set())
    with ZipFile(factory) as z:
        store("factory", [(3 * int(r["home"]), decode(z.read(r["file"]))) for r in details])

    files = ext / "mswc/spoken"
    manifest = [r for p in sorted(files.glob("*.json")) for r in json.loads(p.read_bytes())]
    if mswc.provenance(manifest) != mswc.SELECTION:
        raise ValueError("Unexpected labels, speakers or audio")
    for fold, word_rows in mswc.disjoint(manifest).items():
        items = []
        for row in word_rows:
            key = row["sha256"]
            w = mswc.waveform(files / (key + ".opus"), key)
            register(w, known)
            items.append((WORD_TARGETS.get(row["word"], 0), w))
        store("words-" + fold, items)
    requests = list(assistant(ext / "voice-home-test.parquet"))
    for _, w in requests:
        register(w, known)
    for group in ("guided", "live"):
        store("assistant-" + group, [(0, w) for subset, w in requests if subset == group])
    google = words(ext / "speech02.tgz", ext / "words", set())
    for fold, items in google.items():
        if fold == "train":
            negatives = [r for r in items if r[0] == 0]
            items = [r for r in items if r[0] == 1] + negatives[::8]
        store("google-" + fold, items)
    (out / "index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    prepare(args.root, args.out, args.device)
