"""Optional frozen WavLM acoustic comparison for the spoken home expert."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import Tensor
from torch.nn import functional as F

from src.speech.command_encoder import MAX_SAMPLES
from .endpoint_audio import assistant, windows, register
from .home_transfer import partition, recordings
from .industrial_voice import observations, decode
from .recorded_words import digest
from .robot_voice_replay import existing, label, read_bank, speaker_groups

ACOUSTICS = "136a3e720c04f2c77bf7a4dc6a3868b14d5a2c145a988114b733cb1a8428be98"
WIDTH = 3072


def pool(hidden: Tensor, length: Tensor) -> Tensor:
    # The effective receptive field is 400 samples at a stride of 320.
    mask = (torch.arange(hidden.size(1)) * 320 + 400 <= length[:, None])[:, :, None]
    if not mask.any(1).all():
        raise ValueError("No valid audio frames")
    h = F.layer_norm(hidden, (hidden.size(-1),))
    return torch.cat([(h * mask).sum(1) / mask.sum(1), h.masked_fill(~mask, -torch.inf).amax(1)], 1)


def waveform(w: Tensor) -> Tensor:
    if not 400 <= len(w) <= MAX_SAMPLES or w.ndim != 1 or not w.isfinite().all():
        raise ValueError("Expected a finite acoustic window")
    x = w - w.mean()
    return F.pad(x * (0.1 / x.square().mean().sqrt().clamp_min(1.0e-4)), (0, MAX_SAMPLES - len(w)))


def build(root: Path, out: Path, device: str) -> None:
    from torchaudio.models import wavlm_base

    torch.set_num_threads(2)
    ext = root / "external"
    path = ext / "voice-audit-weights/wavlm_base_plus.pth"
    if digest(path) != ACOUSTICS:
        raise ValueError("Expected verified TorchAudio WavLM Base Plus weights")
    net = wavlm_base()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False).to(device)
    out.mkdir(exist_ok=False)
    hashes = {}

    def store(
        name: str,
        waves: list[Tensor],
        targets: list[int],
        fine: list[int] | None = None,
        meta: list[dict] | None = None,
    ) -> None:
        clips = [windows(w) for w in waves]
        pieces = [w for row in clips for w in row]
        feats = []
        for i in range(0, len(pieces), 24):
            ws = pieces[i : i + 24]
            lengths = torch.tensor(list(map(len, ws)))
            raw = torch.stack([waveform(w) for w in ws])
            layers, _ = net.extract_features(raw.to(device), num_layers=10)
            feats.append(torch.cat([pool(layers[j].cpu(), lengths) for j in (5, 9)], 1))
            if (i // 24) % 10 == 0:
                print(name, i, len(pieces), flush=True)
        p = out / (name + ".pt")
        torch.save(
            dict(
                x=torch.cat(feats),
                y=torch.tensor(targets),
                counts=torch.tensor(list(map(len, clips))),
                lengths=torch.tensor(list(map(len, waves))),
                fine=torch.tensor(fine if fine else [-1] * len(waves)),
                meta=meta,
            ),
            p,
        )
        hashes[name] = digest(p)
        print(name, len(pieces), len(pieces), flush=True)

    known = existing(root)
    robot, audio = read_bank(ext / "vocub.tar.gz", known)
    for w in audio:
        register(w, known)
    for fold, rows in partition(recordings(ext / "mivia-source", set())).items():
        store(
            "home-" + fold,
            [r[-1] for r in rows],
            [3 * int(r[2] == 6) for r in rows],
            [r[2] for r in rows],
        )
    for fold, ids in speaker_groups(robot).items():
        if fold == "train":
            ids = sorted(
                [i for i in ids if label(robot[i]["phrase"]) == 3]
                + [i for i in ids if label(robot[i]["phrase"]) != 3][::4]
            )
        store(
            "robot-" + fold,
            [audio[i] for i in ids],
            [label(robot[i]["phrase"]) for i in ids],
            meta=[robot[i] for i in ids],
        )
    factory = ext / "testset.zip"
    _, details = observations(factory, set())
    with ZipFile(factory) as z:
        store(
            "factory",
            [decode(z.read(r["file"])) for r in details],
            [int(r["home"]) * 3 for r in details],
        )
    requests = list(assistant(ext / "voice-home-test.parquet"))
    for _, w in requests:
        register(w, known)
    for group in ("guided", "live"):
        signals = [w for subset, w in requests if subset == group]
        store("assistant-" + group, signals, [0] * len(signals))
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    build(args.root, args.out, args.device)
