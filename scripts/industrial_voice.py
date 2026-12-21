"""Evaluate return-home transfer on real MIVIA FELICE speech (Zenodo 14771083).

Class _25 in the English test recordings is provisionally mapped to
'Back home' based on a separate transcript check. All other assembly tasks
are out of vocabulary. This small set cannot certify command coverage.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from src.speech.audio import pcm_bytes
from src.speech.command_encoder import THRESHOLD, sample_frames, spectrum
from .live_world import initialize
from .recorded_words import digest
from .world_batches import Inputs

ARCHIVE = "eb6c5114073e1c8468bed630a6ce78c0619d9127b8ea0c78e6bd2bd64bd3eda3"
HOME = 3


def decode(blob: bytes) -> Tensor:
    from scipy.io import wavfile

    rate, samples = wavfile.read(BytesIO(blob))
    if rate != 16000 or samples.ndim != 1 or samples.dtype not in (np.int16, np.int32):
        raise ValueError("Expected original 16 kHz integer mono samples")
    # scipy left-justifies 24-bit WAV in signed 32-bit containers.
    return torch.from_numpy(samples.astype(np.float32) / float(2 ** (8 * samples.itemsize - 1)))


def observations(path: Path, known: set[str]) -> tuple[Tensor, list[dict]]:
    if digest(path) != ARCHIVE:
        raise ValueError("Unverified MIVIA test file")
    xs = []
    labels = []
    seen = set(known)
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if "/eng/" not in name or not name.endswith(".wav"):
                continue
            signal = decode(z.read(name))
            key = sha256(pcm_bytes(signal.numpy())).hexdigest()
            if key in seen:
                raise ValueError("Repeated clip or overlap with command bank")
            seen.add(key)
            power = spectrum(signal)
            xs.append(power[sample_frames(power)])
            labels.append(dict(file=name, pcm=key, home=name.endswith("eng_25.wav")))
    if len(xs) != 253 or sum(1 for t in labels if t["home"]) != 17:
        raise ValueError("Incomplete English test set")
    return torch.stack(xs), labels


def measure(logits: Tensor, home: Tensor) -> dict:
    if (
        home.dtype != torch.bool
        or home.ndim != 1
        or home.all()
        or not home.any()
        or logits.shape != (len(home), 11)
        or not logits.isfinite().all()
    ):
        raise ValueError("Need both home and unknown clips and all finite command scores")
    conf, labels = logits.softmax(1).max(1)
    pred = torch.where(conf >= THRESHOLD, labels, 0)
    tp = int((pred[home] == HOME).sum())
    tn = int((pred[~home] == 0).sum())
    p = int(home.sum())
    n = len(home) - p
    return dict(
        home=[tp, p],
        rejected=[tn, n],
        false_commands=n - tn,
        accepted=pred.tolist(),
        confidence=conf.tolist(),
        passed=p >= 100 and tp * 10 >= 9 * p and tn * 100 >= 99 * n,
        command_coverage=1,
        all_commands_verified=False,
    )


@torch.no_grad()
def evaluate(root: Path, world: Path, shift: Path, archive: Path) -> dict:
    torch.set_num_threads(2)
    src = Inputs(root, root / "world-frames")
    online, source = initialize(src, world, None)
    if src.identity["intents"][HOME].lower() != "fly home":
        raise ValueError("Unexpected intent order")
    x, rows = observations(archive, {r["sha256"] for fold in src.audio.values() for r in fold})
    change = torch.load(shift, weights_only=True, map_location="cpu")
    net = online.model.eval()
    scores = torch.cat([net(dict(speech=part, key_shift=change))["speech"] for part in x.split(64)])
    result = measure(scores, torch.tensor([r["home"] for r in rows]))
    return dict(
        **result,
        archive=ARCHIVE,
        source=source,
        key_shift=digest(shift),
        threshold=THRESHOLD,
        records=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "world", "shift", "archive", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    data = evaluate(args.root, args.world, args.shift, args.archive)
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    print(data["home"], data["rejected"], data["passed"])


if __name__ == "__main__":
    main()
