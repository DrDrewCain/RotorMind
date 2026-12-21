"""Prepare Flickr8k color supervision for scripts.spoken_colors, with no caption text as input.

Use MIT's original flickr_audio.tar.gz and the original Flickr8k.token.txt.
Harwath & Glass (2015), https://sls.csail.mit.edu/downloads/flickraudio/
Hodosh, Young & Hockenmaier (2013), Flickr8k text caption corpus.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import wave
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from src.speech.command_encoder import TEMPERATURE
from .endpoint_audio import assistant, windows, register
from . import field_vocabulary as mswc
from .robot_voice_replay import existing, read_bank
from .endpoint_voice import decide, INTENT_TENSOR_SHA256
from .recorded_words import digest
from .spoken_colors import CLASSES, group, target
from .voice_experiment import encode, microphone
from .voice_transfer import SpeechFeatures, Projection
from .world_adapter import fingerprint

TEXT_RELEASE = "4992ddc8110e9aa49da5bf698522b0c8f11c448814a488584ee6bf040e5137e7"
NEGATIVE_CONTROL = "12d5f93e9dbdf1caf9c13e0557ec0a32104485a4c56500f941b744fa70090abd"


def audio(path: Path) -> bytes:
    with wave.open(str(path), "rb") as f:
        n = f.getnframes()
        if (
            f.getnchannels() != 1
            or f.getframerate() != 16000
            or f.getsampwidth() != 2
            or not 256 <= n <= 5_176_108
        ):
            raise ValueError("Expected 16 kHz mono PCM")
        raw = f.readframes(n)
        if len(raw) != n * 2:
            raise ValueError("Truncated caption")
        return raw


def selected(key: str, text: str) -> bool:
    y = target(text)
    return y is not None and (y != 0 or int(sha256(key.encode()).hexdigest(), 16) % 8 == 0)


def metadata(folder: Path) -> list[dict]:
    if digest(folder / "text.zip") != TEXT_RELEASE:
        raise ValueError("Unexpected text archive")
    with ZipFile(folder / "text.zip") as z:
        captions = dict(
            line.split("\t", 1) for line in z.read("Flickr8k.token.txt").decode().splitlines()
        )
    root = folder / "raw"
    speakers = dict(line.split() for line in (root / "wav2spk.txt").read_text().splitlines())
    mapping = [line.split() for line in (root / "wav2capt.txt").read_text().splitlines()]
    if len(speakers) != 40000 or len(mapping) != 40000 or {v[0] for v in mapping} != set(speakers):
        raise ValueError("Missing speaker or reference")
    rows = []
    for name, image, idx in mapping:
        idx = idx.removeprefix("#")
        if (
            not re.fullmatch(r"[0-9a-z_]+\.wav", name)
            or name != image.removesuffix(".jpg") + "_" + idx + ".wav"
        ):
            raise ValueError("Unexpected filename or caption mapping")
        key = image + "#" + idx
        text = captions[key]
        if not selected(key, text):
            continue
        data = audio(root / name)
        normalized = " ".join(re.findall("[a-z0-9]+", text.lower()))
        rows.append(
            dict(
                key=name,
                image=image,
                speaker=speakers[name],
                samples=len(data) // 2,
                text=sha256(normalized.encode()).hexdigest(),
                pcm=sha256(data).hexdigest(),
                y=target(text),
            )
        )
    return rows


def pool_frames(hidden: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
    """Pool each 100 ms block of five frames without encoder padding."""
    if (
        hidden.ndim != 3
        or hidden.shape[1] % 5
        or lengths.shape != (len(hidden),)
        or (lengths <= 0).any()
        or (lengths > 320 * hidden.size(1)).any()
    ):
        raise ValueError("Invalid frame lengths")
    mask = torch.arange(hidden.size(1), device=hidden.device)[None, :] * 320 < lengths[:, None]
    counts = mask.reshape(len(hidden), -1, 5).sum(2)
    valid = hidden.masked_fill(~mask[:, :, None], 0).reshape(len(hidden), -1, 5, hidden.size(-1))
    return valid.sum(2) / counts.clamp_min(1)[:, :, None], counts > 0


@torch.no_grad()
def features(enc: SpeechFeatures, clips: list[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    layers = []
    network = enc.encoder

    def capture(_module: object, _inputs: object, out: Tensor) -> None:
        layers.append(network.ln_post(out))

    handles = [network.blocks[i].register_forward_hook(capture) for i in (3, 5)]
    try:
        batch = microphone(clips)
        whole = encode(enc, batch)
    finally:
        for h in handles:
            h.remove()
    local, mask = pool_frames(torch.cat(layers, -1), batch["samples"].to(enc.device))
    return whole, local.half().cpu(), mask.cpu()


def previous_audio(root: Path) -> set[str]:
    ext = root / "external"
    known = existing(root)
    _, audio = read_bank(ext / "vocub.tar.gz", known)
    for clip in audio:
        register(clip, known)
    del audio
    files = ext / "mswc/spoken"
    manifest = [r for p in sorted(files.glob("*.json")) for r in json.loads(p.read_bytes())]
    if mswc.provenance(manifest) != mswc.SELECTION:
        raise ValueError("Unexpected recorded words")
    for rows in mswc.disjoint(manifest).values():
        for row in rows:
            key = row["sha256"]
            register(mswc.waveform(files / (key + ".opus"), key), known)
    for _, clip in assistant(ext / "voice-home-test.parquet"):
        register(clip, known)
    return known


def prepare(folder: Path, parent: Path, control: Path, out: Path, device: str) -> None:
    torch.set_num_threads(2)
    cache = folder / "previous.json"
    if not cache.exists():
        previous = previous_audio(folder.parent.parent)
        cache.write_text(json.dumps(sorted(previous)))
    if digest(cache) != PREVIOUS:
        raise ValueError("Unexpected prior recordings")
    previous = set(json.loads(cache.read_bytes()))
    rows = metadata(folder)
    selection = sha256(
        json.dumps(sorted(rows, key=lambda r: r["key"]), sort_keys=True).encode()
    ).hexdigest()
    if selection != SELECTION:
        raise ValueError("Unverified speech, labels or overlap index")
    parts, drops = group(rows, previous)
    info: dict = dict(
        records=len(rows), exclusions=drops, selection=selection, previous=len(previous), splits={}
    )
    for name, entries in parts.items():
        counts = Counter(CLASSES[r["y"]] for r in entries)
        info["splits"][name] = dict(
            n=len(entries), speakers=len({r["speaker"] for r in entries}), counts=counts
        )
    print(json.dumps(info), flush=True)
    enc = SpeechFeatures(parent, device)
    raw = torch.load(control, weights_only=True, map_location="cpu")
    if sha256(raw["keys"].numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256:
        raise ValueError("Unexpected control intent tensor")
    anchor = Projection().eval()
    anchor.load_state_dict(raw["model"])
    if fingerprint(anchor) != NEGATIVE_CONTROL:
        raise ValueError("Wrong control head")
    out.mkdir(exist_ok=False)
    banks = {}
    for name, entries in parts.items():
        global_parts, local_parts, mask_parts, decisions = [], [], [], []
        for offset in range(0, len(entries), 32):
            clips = []
            n = []
            for r in entries[offset : offset + 32]:
                pcm = audio(folder / "raw" / r["key"])
                if sha256(pcm).hexdigest() != r["pcm"]:
                    raise ValueError("Changed samples")
                samples = torch.from_numpy(
                    np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
                )
                # One five-minute recording exceeds the 30 s input limit. Retain it as
                # a miss in all scores and give it no weight during online adaptation.
                if len(samples) > 480000 and name != "test":
                    raise ValueError("Unexpected overlong training caption")
                pieces = windows(samples) if len(samples) <= 480000 else []
                clips.extend(pieces)
                n.append(len(pieces))
            whole, local, mask = features(enc, clips)
            with torch.no_grad():
                if name == "test":
                    lengths = torch.tensor(n)
                    pred = decide(TEMPERATURE * anchor(whole) @ raw["keys"].T, lengths[lengths > 0])
                    decisions.extend(pred.tolist())
            for w, l, m in zip(whole.split(n), local.split(n), mask.split(n), strict=True):
                if not len(w):
                    global_parts.append(torch.zeros(whole.shape[-1]))
                    local_parts.append(torch.zeros_like(local[0, :1]))
                    mask_parts.append(torch.ones(1, dtype=torch.bool))
                    continue
                global_parts.append(w.mean(0))
                local_parts.append(l.flatten(0, 1)[m.flatten()])
                mask_parts.append(torch.ones(int(m.sum()), dtype=torch.bool))
            if offset % 512 == 0:
                print(name, offset, len(entries), flush=True)
        if name == "test":
            info["command_rejections"] = [decisions.count(0), len(entries)]
            info["unscorable"] = len(entries) - len(decisions)
        banks[name] = dict(
            rows=entries,
            global_features=torch.stack(global_parts),
            local=pad_sequence(local_parts, batch_first=True),
            mask=pad_sequence(mask_parts, batch_first=True),
        )
    torch.save(banks, out / "bank.pt")
    info["bank"] = digest(out / "bank.pt")
    (out / "index.json").write_text(json.dumps(info, indent=2))


SELECTION = "c4289b48b277bee2bac01c3a8c6d6781828c4ec60a291149f105b3938086d2b4"
PREVIOUS = "f12fafecf2e0333590706cd1fb7c515a8d6e60a6eabd33e2116a0c14994b1eb2"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "encoder", "control", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = p.parse_args()
    prepare(args.folder, args.encoder, args.control, args.output, args.device)
