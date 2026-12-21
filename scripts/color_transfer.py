"""Paired evaluation of a recorded-color prior with RotorMind visual parcel memory.

No caption labels, no new commands, no learning on the fixed simulator probes.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from src.speech.command_encoder import MAX_SAMPLES, THRESHOLD
from .caption_bank import features
from .endpoint_voice import INTENT_TENSOR_SHA256
from .live_world import combine, initialize
from .spoken_colors import Bank, Slot
from .voice_transfer import Projection, SpeechFeatures
from .world_adapter import feedback, fingerprint
from .world_batches import Inputs, validation

PROBE = "5dee06941893908c56c3716e39d050bcac7483175d0d2aff5b5bd737eb6826f7"


def augment(prior: Tensor, keys: Tensor, speech: Tensor, slots: Tensor) -> tuple[Tensor, Tensor]:
    if (
        speech.shape != (len(prior), 11)
        or slots.shape != (len(prior), 7)
        or not torch.isfinite(slots).all()
    ):
        raise ValueError("Incomplete decision scores")
    confidence, command = speech.softmax(1).max(1)
    strength, color = slots.softmax(1).max(1)
    use = (confidence >= THRESHOLD) & (command >= 5) & (strength > THRESHOLD) & (color > 0)
    return prior + 0.75 * keys[color + 4] * use[:, None], use


@torch.no_grad()
def evaluate(root: Path, folder: Path, device: str) -> dict:
    torch.set_num_threads(2)
    src = Inputs(root, root / "world-frames")
    src.capture_audio = True
    online, source = initialize(src, root / "world-run-05/candidate.pt", None)
    world = online.model.eval()
    shift = torch.load(root / "world-run-06/shift-680.pt", map_location="cpu", weights_only=True)
    keys = F.normalize(world.semantic.keys + shift, dim=1)
    if sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256:
        raise ValueError("Changed semantic keys")
    earlier = json.loads((root / "voice-full/results.json").read_bytes())
    prior = Projection().eval()
    prior.load_state_dict(
        torch.load(root / "voice-full/projection.pt", weights_only=True, map_location="cpu")[
            "model"
        ]
    )
    if fingerprint(prior) != earlier["projection"] or source != earlier["source"]:
        raise ValueError("Reference model mismatch")
    net = Slot(keys, True).eval()
    net.load_state_dict(torch.load(folder / "slot.pt", weights_only=True, map_location="cpu"))
    metrics = json.loads((folder / "results.json").read_bytes())
    if (
        not metrics["temporal"]
        or fingerprint(net) != metrics["model"]
        or not torch.equal(net.basis, keys[5:] - keys[:1])
    ):
        raise ValueError("Unexpected color model")
    enc = SpeechFeatures(root / "external/voice-audit-weights/base.en.pt", device)
    h = sha256()
    before, after = [], []
    influenced = 0
    for b in validation(src)[0]:
        if "speech" not in b:
            continue
        for k in ("speech", "command", "memory", "memory_slots"):
            h.update(b[k].numpy().tobytes())
        clips = [
            x[: min(int(n), MAX_SAMPLES)] for x, n in zip(b["wave"], b["samples"], strict=True)
        ]
        global_x, local, mask = features(enc, clips)
        slots = net(Bank([], global_x, local, mask), torch.arange(len(clips)))
        base = prior(global_x)
        view = dict(speech=b["speech"], memory=b["memory"], key_shift=shift)
        ref = world(view, audio_prior=base)
        extra, used = augment(base, keys, ref["speech"], slots)
        influenced += int(used.sum())
        arm = world(view, audio_prior=extra)
        for name in ("speech", "action"):
            if not torch.equal(arm[name][~used], ref[name][~used]):
                raise ValueError("Unrelated output changed")
        before.append(feedback(ref, b)[0])
        after.append(feedback(arm, b)[0])
    if h.hexdigest() != PROBE:
        raise ValueError("Probe content changed")
    baseline = {key: list(counts) for key, counts in combine(before).items()}
    if baseline != earlier["candidate"]:
        raise ValueError(f"Reference scores changed: {baseline}")
    return dict(
        before=baseline,
        after=combine(after),
        affected=influenced,
        hash=h.hexdigest(),
        slot_model=metrics["model"],
        source=source,
        real_commands=False,
        deployed=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = p.parse_args()
    results = evaluate(args.root, args.folder, args.device)
    with (args.folder / "transfer.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
