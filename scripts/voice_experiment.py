"""Paired research benchmark using a local openai-whisper encoder, never its decoder.

Only the optional benchmark consumes raw waveforms. Compare the augmented
primary branch against the same shared MoE keys, visual memory and veto, with
unchanged noise, timing, clips and scoring. No changes to the live controller.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Iterable

import torch
from torch import Tensor
from torch.nn import functional as F

from src.speech.command_encoder import MAX_SAMPLES, TEMPERATURE, THRESHOLD
from .command_transfer import check_split, quality
from .home_transfer import Record, partition, recordings
from .live_world import combine, initialize
from .recorded_words import digest
from .voice_transfer import ENCODER_PARENT, Projection, SpeechFeatures
from .world_adapter import feedback, fingerprint, WorldAdapter
from .world_batches import Batch, Inputs, validation

Bank = tuple[Tensor, Tensor, Tensor]


def microphone(waves: list[Tensor]) -> Batch:
    return {
        "samples": torch.tensor([len(wave) for wave in waves]),
        "wave": torch.nn.utils.rnn.pad_sequence(waves, batch_first=True),
    }


def encode(encoder: SpeechFeatures, b: Batch) -> Tensor:
    return encoder(b["wave"][:, :MAX_SAMPLES], b["samples"].clamp(max=MAX_SAMPLES))


def bank(encoder: SpeechFeatures, batches: Iterable[Batch]) -> Bank:
    x, y, valid = [], [], []
    for batch in batches:
        x.append(encode(encoder, batch))
        y.append(batch["command"])
        valid.append(batch["samples"] <= MAX_SAMPLES)
    return torch.cat(x), torch.cat(y), torch.cat(valid)


def mixed(src: Inputs, split: str) -> Iterable[Batch]:
    if split not in {"train", "validation"}:
        raise ValueError("Only training and development data can be used for fitting")
    rows = src.audio[split].copy()
    random.Random(341).shuffle(rows)
    gen = torch.Generator().manual_seed(8097 if split == "train" else 3013)
    for i in range(0, len(rows), 40):
        yield src.speech(rows[i : i + 40], gen, i)


def recorded(items: list[Record]) -> Iterable[Batch]:
    for i in range(0, len(items), 40):
        part = items[i : i + 40]
        b = microphone([r[-1] for r in part])
        b["command"] = torch.tensor([3 if r[2] == 6 else 0 for r in part])
        yield b


@torch.no_grad()
def score(model: Projection, keys: Tensor, data: Bank) -> dict:
    x, y, valid = data
    z = torch.cat([model.eval()(part) for part in x.split(256)])
    p, choice = (TEMPERATURE * z @ keys.T).softmax(1).max(1)
    chosen = torch.where(p >= THRESHOLD, choice, 0)
    correct = (chosen == y) & valid

    def count(mask: Tensor) -> list[int]:
        return [int((mask & correct).sum()), int(mask.sum())]

    return dict(
        voice=count(y > 0),
        parcel=count(y >= 5),
        unknown=count(y == 0),
        wrong=int(((chosen > 0) & (chosen != y) & valid).sum()),
        outside=int((~valid).sum()),
    )


def fraction(pair: list[int]) -> float:
    return pair[0] / pair[1]


def fit(
    keys: Tensor, original: Bank, home: Bank, dev: Bank, home_dev: Bank, *, stop_only: bool = False
) -> tuple[Projection, dict]:
    torch.manual_seed(718)
    net = Projection()
    x0, y0, use = original
    x1, y1, valid = home
    # Resample minority training examples only. Evaluation always uses one entry per clip.
    home_ids = torch.cat([torch.where(valid)[0], torch.where((y1 == 3) & valid)[0].repeat(4)])
    if stop_only:
        if not use.all() or set(y0.tolist()) != {0, 1}:
            raise ValueError("Expected stop/other speech commands")
        ids = torch.cat((torch.where(y0 == 1)[0], torch.where(y0 == 0)[0][::8]))
        x = torch.cat((x1[home_ids], x0[ids]))
        y = torch.cat((y1[home_ids], y0[ids]))
    else:
        x = torch.cat((x0[use], x1[home_ids]))
        y = torch.cat((y0[use], y1[home_ids]))
    net.fit_statistics(x)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02)
    print(json.dumps(dict(epoch=0, train=len(y), validation=len(dev[1]))), flush=True)
    best = -float("inf")
    choice = None
    selected = {}
    for epoch in range(1, 25):
        net.train()
        for ids in torch.randperm(len(y)).split(128):
            logits = TEMPERATURE * net(x[ids]) @ keys.T
            opt.zero_grad()
            F.cross_entropy(logits, y[ids]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        m, h = score(net, keys, dev), score(net, keys, home_dev)
        recall, rejection = fraction(m["voice"]), fraction(m["unknown"])
        row = dict(epoch=epoch, epochs=24, recall=recall, rejection=rejection, dev=m, home=h)
        print(json.dumps(row), flush=True)
        if stop_only:
            value = fraction(h["voice"]) + fraction(h["unknown"]) + recall + rejection
        else:
            value = quality(recall, fraction(m["parcel"]), rejection)
            value += 0.05 * fraction(h["voice"]) + 0.1 * fraction(h["unknown"])
        if value > best:
            best, selected, choice = value, row, deepcopy(net.state_dict())
    if choice is None:
        raise ValueError("No finite development scores")
    net.load_state_dict(choice)
    return net.eval(), selected


@torch.no_grad()
def compare(
    world: WorldAdapter,
    shift: Tensor,
    encoder: SpeechFeatures,
    net: Projection,
    probes: list[Batch],
) -> dict:
    before, after = [], []
    h = sha256()
    for batch in probes:
        for field in ("speech", "command", "memory", "memory_slots"):
            h.update(batch[field].numpy().tobytes())
        # Labels stay on the scorer side of the boundary.
        b = dict(speech=batch["speech"], memory=batch["memory"], key_shift=shift)
        baseline = world(b)
        prior = net(encode(encoder, batch))
        candidate = world(b, audio_prior=prior)
        before.append(feedback(baseline, batch)[0])
        after.append(feedback(candidate, batch)[0])
    metrics = combine(after)
    if [metrics[k][1] for k in ("speech", "reject_unknown", "action")] != [360, 220, 216]:
        raise ValueError("Incomplete fixed probes")
    return dict(
        control=combine(before),
        candidate=metrics,
        input_digest=h.hexdigest(),
        confidence=THRESHOLD,
        threshold=0.9,
        human_verified=False,
        deployed=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "initial", "shift", "encoder", "home", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(834)
    src = Inputs(args.root, args.root / "world-frames")
    src.capture_audio = True
    rows = [r for fold in src.audio.values() for r in fold]
    check_split(rows)
    groups = partition(recordings(args.home, {r["sha256"] for r in rows}))
    online, source = initialize(src, args.initial, None)
    world = online.model.eval()
    encoder = SpeechFeatures(args.encoder, args.device)
    shift = torch.load(args.shift, map_location="cpu", weights_only=True)
    keys = F.normalize(world.semantic.keys.detach() + shift, dim=1)
    if keys.shape != (11, 896) or not keys.isfinite().all():
        raise ValueError("Incompatible command keys")
    args.output.mkdir(exist_ok=False)
    net, selected = fit(
        keys,
        bank(encoder, mixed(src, "train")),
        bank(encoder, recorded(groups["train"])),
        bank(encoder, mixed(src, "validation")),
        bank(encoder, recorded(groups["dev"])),
    )
    model_hash = fingerprint(net)
    torch.save(
        dict(model=net.state_dict(), keys=keys, digest=model_hash, selected=selected),
        args.output / "projection.pt",
    )
    print(json.dumps(dict(selected=selected["epoch"])), flush=True)
    batches, _ = validation(src)
    result = compare(world, shift, encoder, net, [b for b in batches if "speech" in b])
    result.update(
        source=source,
        projection=model_hash,
        encoder=ENCODER_PARENT,
        key_shift=digest(args.shift),
        training="Mixed synthetic commands and original industrial recordings",
        selected=selected,
        university_projection_only=score(net, keys, bank(encoder, recorded(groups["exam"]))),
    )
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
