"""Local noncommercial speech audit on a pinned English Tatoeba selection.

Use the per-recording metadata from https://tatoeba.org/en/downloads and retain
the source, attribution and license fields locally. No audio is redistributed.
No microphone, transcription service or connection to the controller.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import torch
from torch import Tensor

from src.speech.audio import pcm_bytes
from src.speech.command_encoder import THRESHOLD, sample_frames, spectrum
from .command_audio import phrases
from .endpoint_audio import register
from .endpoint_voice import INTENT_TENSOR_SHA256, TRAIN, decide, read
from .live_world import initialize
from .recorded_words import digest
from .spoken_coco import ANCHOR, FLICKR, PRIOR
from .utterance_trial import BLOCK, Utterance, blocks, complete_windows, replay, summary
from .voice_experiment import encode, microphone
from .voice_transfer import Projection, SpeechFeatures
from .world_adapter import fingerprint
from .world_batches import Inputs

SELECTION = "69fcba64c195455bd64ffc6d05d211e2103ef661bcb6c8ecb447d07f8a295775"
POLICY = "2052382f6719e18c43b50dd1de59d7b1b805170fcbfb79e4d5416b88bb456fd0"
INDEX = "b3b574ea0b421e101af1b4067a7a391bbff0170c4d23e833749c6cbcc96ee649"
SOURCES = {
    "eng_sentences.tsv.bz2": "3de4dfae557e97f78f579501f465af0623981aa51bcc56254277196c7258c347",
    "sentences_with_audio.tar.bz2": "a99a4d6a0386f4ad98c2879c5ca5d7edfe2f45d1e0250b048a6053380538d95e",
}


def inventory(root: Path) -> set[str]:
    if (
        digest(root / "external/captions/previous.json") != PRIOR
        or digest(root / "color-01/bank.pt") != FLICKR
    ):
        raise ValueError("Earlier audio bank changed")
    old = torch.load(root / "color-01/bank.pt", mmap=True, map_location="cpu", weights_only=True)
    known = {r["pcm"] for values in old.values() for r in values["rows"]}
    for name in ("external/captions/previous.json", "fluent-guard.json", "fluent-pcm.json"):
        known.update(json.loads((root / name).read_bytes()))
    known.update(r["pcm"] for r in json.loads((root / "coco-01/inventory.json").read_bytes()))
    for name in ("combined-voice-events.jsonl", "youtube-events.jsonl"):
        with (root / name).open() as file:
            known.update(json.loads(line)["pcm"] for line in file)
    return known


def normalize(text: str) -> str:
    return " ".join(re.findall("[a-z]+", text.lower()))


def catalog(folder: Path) -> list[dict]:
    if digest(folder / "selected.json") != SELECTION:
        raise ValueError("Frozen selection changed")
    for filename, expected in SOURCES.items():
        if digest(folder / filename) != expected:
            raise ValueError("Tatoeba source changed")
    selected = json.loads((folder / "selected.json").read_bytes())
    rows: list[dict] = json.loads((folder / "audio.json").read_bytes())
    if [{k: v for k, v in row.items() if k != "sha"} for row in rows] != selected:
        raise ValueError("Missing, reordered or relabeled recording")
    commands = {normalize(text): label for label, text in phrases()}
    for row in rows:
        phrase = normalize(row["text"])
        if (
            not row["license"]
            or not row["speaker"]
            or not re.fullmatch("[0-9]+", row["aid"])
            or (phrase in commands) != (row["tag"] == "exact")
            or commands.get(phrase, 0) != row["label"]
        ):
            raise ValueError("Invalid source metadata or transcript match")
    return rows


def audio(path: Path, checksum: str, known: set[str]) -> tuple[Tensor, str]:
    import soundfile as sf
    from scipy.signal import resample_poly

    if digest(path) != checksum or checksum in known:
        raise ValueError("Changed or reused source recording")
    with sf.SoundFile(path) as f:
        if (
            f.format != "MP3"
            or f.channels not in (1, 2)
            or not 8000 <= f.samplerate <= 96000
            or not 0 < f.frames <= f.samplerate * 30
        ):
            raise ValueError("Unexpected audio format or duration")
        rate, channels = f.samplerate, f.channels
    # MP3 frame estimates can include encoder delay. Decode to EOF, never pad to that estimate.
    decoded = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-f",
            "mp3",
            "-i",
            str(path),
            "-vn",
            "-f",
            "s16le",
            "-",
        ],
        check=True,
        capture_output=True,
        timeout=30,
    ).stdout
    raw = np.frombuffer(decoded, dtype="<i2").reshape(-1, channels)
    if not 0 < len(raw) <= rate * 30 or not raw.any():
        raise ValueError("Empty, invalid or silent recording")
    native = sha256(decoded).hexdigest()
    if native in known:
        raise ValueError("Reused native PCM")
    mono = raw.astype(np.float32).mean(1) / 32768.0
    x = torch.from_numpy(resample_poly(mono, 16000, rate))
    register(x, known)
    known.update((native, checksum))
    return x, native


def run(root: Path, output: Path, device: str) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(721)
    folder = root / "external/tatoeba"
    if (
        digest(Path(__file__).resolve().parents[1] / "configs/replay/tato-policy.json") != POLICY
        or digest(root / "end-01/index.json") != INDEX
    ):
        raise ValueError("Changed release criteria or external training data")
    items = catalog(folder)
    total = len(items)

    def notify(stage: str, n: int, updates: int = 0) -> None:
        print(json.dumps(dict(stage=stage, n=n, updates=updates, total=total)), flush=True)

    notify("Checking sources", 0)
    known = inventory(root)
    prior = len(known)
    rows, samples = [], {}
    for i, item in enumerate(items, 1):
        key = item["aid"]
        x, native = audio(folder / (key + ".mp3"), item["sha"], known)
        samples[key] = complete_windows(x)
        negative = item["tag"] == "exact" and normalize(item["text"]).startswith("don t ")
        rows.append(
            Utterance(
                key,
                item["speaker"],
                item["tag"],
                item["label"],
                len(x),
                native,
                sha256(pcm_bytes(x.numpy())).hexdigest(),
                negative,
            )
        )
        if i % BLOCK == 0 or i == total:
            notify("Checking sources", i)
    plan = list(blocks(rows))
    src = Inputs(root, root / "world-frames")
    parent, identity = initialize(src, root / "world-run-05/candidate.pt", None)
    world = parent.model.eval()
    shift_file = root / "world-run-06/shift-680.pt"
    shift = torch.load(shift_file, map_location="cpu", weights_only=True)
    raw = torch.load(root / "voice-full/projection.pt", map_location="cpu", weights_only=True)
    projection = Projection().eval()
    projection.load_state_dict(raw["model"])
    proof = json.loads((root / "joint-680-proof.json").read_bytes())
    if (
        THRESHOLD != 0.8
        or identity != proof["source"]
        or fingerprint(projection) != ANCHOR
        or digest(shift_file) != proof["shift"]
        or proof["projection"] != ANCHOR
        or sha256(raw["keys"].numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256
    ):
        raise ValueError("Unrecognized checkpoint or command thresholds")
    train = [read(root / "end-01", k) for k in TRAIN]
    features = torch.cat([b.pooled() for b in train])
    labels = torch.cat([b.y for b in train])
    encoder = SpeechFeatures(root / "external/voice-audit-weights/base.en.pt", device)
    cache: dict[tuple[str, ...], tuple[Tensor, Tensor, Tensor]] = {}

    def infer(ids: list[str], online: Projection) -> list[list[int]]:
        index = tuple(ids)
        if index not in cache:
            parts = [w for k in ids for w in samples[k]]
            signals = [spectrum(w) for w in parts]
            cache[index] = (
                torch.stack([s[sample_frames(s)] for s in signals]),
                encode(encoder, microphone(parts)),
                torch.tensor([len(samples[k]) for k in ids]),
            )
        spectra, encoded, counts = cache[index]
        inputs = dict(speech=spectra, key_shift=shift)
        logits = [
            world(inputs)["speech"],
            world(inputs, audio_prior=projection(encoded))["speech"],
            world(inputs, audio_prior=online(encoded))["speech"],
        ]
        return torch.stack([decide(z, counts) for z in logits], 1).tolist()

    def evaluate(stage: str) -> tuple[list[dict], int]:
        return replay(
            rows,
            projection,
            raw["keys"],
            features,
            labels,
            infer,
            lambda n, updates: notify(stage, n, updates),
        )

    events, updates = evaluate("Scoring before updates")
    if (
        len(cache) != len(plan)
        or (events, updates) != evaluate("Replaying cached features")
        or fingerprint(world) != identity["digest"]
        or fingerprint(projection) != ANCHOR
    ):
        raise ValueError("Replay drift or frozen model changed")
    scores = summary(events)
    output.mkdir(parents=True, exist_ok=True)
    trace = output / "events.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in events))
    result = dict(
        **scores,
        prior_hashes=prior,
        overlap=0,
        replay_identical=True,
        updates=updates,
        training_examples=BLOCK * updates,
        model=identity,
        projection=ANCHOR,
        source="https://tatoeba.org/en/downloads",
        credits=dict(Counter(r["speaker"] + " · " + r["license"] for r in items)),
        deployed=False,
        selection=SELECTION,
        manifest=digest(folder / "audio.json"),
        policy=POLICY,
        trace=digest(trace),
        training_index=INDEX,
    )
    p = output / "results.json"
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2))
    temp.replace(p)
    notify("Replay verified", total, updates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    run(args.root, args.output, args.device)
