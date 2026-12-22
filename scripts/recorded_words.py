"""Prepare original, speaker-disjoint Speech Commands v2 clips for stop/reject tests."""

import argparse
import io
import json
import tarfile
import wave
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import torch

from src.speech.audio import from_pcm
from src.speech.command_encoder import sample_frames, spectrum
from .recorded_eval import SPEECH_SHA

V2 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pcm(data: bytes) -> bytes:
    with wave.open(io.BytesIO(data)) as w:
        if (w.getnchannels(), w.getframerate(), w.getsampwidth()) != (1, 16000, 2):
            raise ValueError("Expected mono 16 kHz PCM16")
        raw: bytes = w.readframes(w.getnframes())
        if not 512 <= len(raw) <= 32000 or len(raw) != 2 * w.getnframes():
            raise ValueError("Missing or invalid PCM frames")
        return raw


def speaker(name: str) -> str:
    return name.split("/")[-1].split("_nohash_")[0]


def prepare(archive: Path, mini: Path, original: Path, out: Path) -> None:
    """Preserve official folds, removing all legacy speakers and repeated audio."""
    if digest(archive) != V2 or digest(mini) != SPEECH_SHA:
        raise ValueError("Unexpected input archive")
    out.mkdir(exist_ok=False)
    legacy = {r["sha256"] for r in json.loads(original.read_bytes())}
    seen: set[str] = set()
    with ZipFile(mini) as files:
        for name in files.namelist():
            if name.startswith("mini_speech_commands/") and name.endswith(".wav"):
                legacy.add(sha256(pcm(files.read(name))).hexdigest())
                seen.add(speaker(name))

    manifest: dict[str, str] = {}
    rows = []
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            name = item.name.removeprefix("./")
            if not item.isfile() or name.startswith("_background_noise_/"):
                continue
            if name.endswith("_list.txt"):
                f = tar.extractfile(item)
                assert f is not None
                split = {"validation_list.txt": "validation", "testing_list.txt": "test"}[name]
                for line in f.read().decode().splitlines():
                    if manifest.setdefault(speaker(line), split) != split:
                        raise ValueError("Official speaker overlap")
                continue
            if not name.endswith(".wav") or speaker(name) in seen:
                continue
            if item.size > 33000 or "_nohash_" not in name:
                raise ValueError("Invalid sample")
            stream = tar.extractfile(item)
            assert stream is not None
            raw = pcm(stream.read())
            h = sha256(raw).hexdigest()
            if h not in legacy:
                rows.append((name, h, raw))
    if set(manifest.values()) != {"validation", "test"}:
        raise ValueError("Missing official folds")
    counts = Counter(h for _, h, _ in rows)
    summary: dict[str, dict] = {}
    for split in ("train", "validation", "test"):
        index = []
        powers = []
        for name, h, raw in rows:
            if counts[h] != 1 or manifest.get(speaker(name), "train") != split:
                continue
            power = spectrum(torch.from_numpy(from_pcm(raw)))
            powers.append(power[sample_frames(power)])
            index.append(dict(clip=name, speaker=speaker(name), sha256=h, word=name.split("/")[0]))
        if not index:
            raise ValueError("Empty split")
        tensor = torch.stack(powers)
        path = out / (split + ".pt")
        torch.save(tensor, path)
        summary[split] = dict(
            total=len(index),
            speakers=len({r["speaker"] for r in index}),
            clips=Counter(r["word"] for r in index),
            tensor=digest(path),
        )
        (out / (split + ".json")).write_text(json.dumps(index))
        summary[split]["index"] = digest(out / (split + ".json"))
        print(
            split,
            len(index),
            summary[split]["speakers"],
            summary[split]["clips"]["stop"],
            flush=True,
        )
    (out / "source.json").write_text(
        json.dumps(dict(archive=V2, url=URL, legacy_speakers=len(seen), folds=summary))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "mini", "original", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.archive, args.mini, args.original, args.out)
