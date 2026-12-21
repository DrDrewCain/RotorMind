"""Prepare a speaker-disjoint transfer run and compare on the identical held-out utterances."""

import argparse
import io
import json
import wave
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import torch

from .recorded_eval import SPEECH_SHA, WORDS
from src.speech.command_encoder import AudioInput, prototypes
from .train_audio_input import clips, evaluate


def partition(speaker: str) -> str:
    bucket = int(sha256(speaker.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 65 else "validation" if bucket < 80 else "test"


def prepare(archive: Path, existing: Path, out: Path) -> None:
    if sha256(archive.read_bytes()).hexdigest() != SPEECH_SHA:
        raise ValueError("Unexpected speech archive")
    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads((existing / "index.json").read_bytes())
    for row in rows:
        name = row["sha256"]
        if len(name) != 64 or not all(c in "0123456789abcdef" for c in name):
            raise ValueError("Invalid PCM key")
        raw = (existing / (name + ".pcm")).read_bytes()
        if sha256(raw).hexdigest() != name:
            raise ValueError("Changed PCM")
        (out / (name + ".pcm")).write_bytes(raw)
    original = {row["sha256"] for row in rows}
    duplicates = set()
    with ZipFile(archive) as files:
        for entry in sorted(files.infolist(), key=lambda f: f.filename):
            parts = entry.filename.split("/")
            if len(parts) != 3 or parts[0] != "mini_speech_commands" or not parts[2].endswith(".wav"):
                continue
            word = parts[1]
            speaker = parts[2].split("_nohash_")[0]
            if word not in WORDS or not speaker or entry.file_size > 33000:
                raise ValueError("Invalid clip")
            with wave.open(io.BytesIO(files.read(entry))) as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                    raise ValueError("Unexpected encoding")
                raw = wav.readframes(wav.getnframes())
            key = sha256(raw).hexdigest()
            if key in original:
                raise ValueError("Overlap with existing speech")
            if (out / (key + ".pcm")).exists():
                duplicates.add(key)
                continue
            with (out / (key + ".pcm")).open("xb") as dest:
                dest.write(raw)
            rows.append(
                dict(
                    sha256=key,
                    split=partition(speaker),
                    speaker="mini-" + speaker,
                    text=word,
                    label=int(word == "stop"),
                    source="mini_speech_commands",
                )
            )
    rows = [row for row in rows if row["sha256"] not in duplicates]
    (out / "index.json").write_text(json.dumps(rows))


def compare(folder: Path, states: Path, before: Path, after: Path) -> dict:
    torch.set_num_threads(2)
    index = json.loads((folder / "index.json").read_bytes())
    identity = json.loads(states.read_bytes())
    if identity["intents"][1] != "Stop":
        raise ValueError("Incompatible label index")
    keys = prototypes(torch.tensor(identity["states"]))
    results: dict = {}
    for source, subset in [("recorded", True), ("original", False)]:
        selected = [r for r in index if (r["source"] == "mini_speech_commands") == subset]
        test = clips(folder, "test", selected, 429)
        results[source] = {"test_speakers": len({r["speaker"] for r in selected if r["split"] == "test"})}
        for name, model in [("before", before), ("after", after)]:
            net = AudioInput()
            net.load_state_dict(torch.load(model / "input.pt", map_location="cpu", weights_only=True))
            results[source][name] = evaluate(net, keys, test)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "compare"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    if args.mode == "prepare":
        archive_path, existing_path = args.paths
        prepare(archive_path, existing_path, args.folder)
    else:
        states_file, original, candidate = args.paths
        print(json.dumps(compare(args.folder, states_file, original, candidate), indent=2, allow_nan=False))
