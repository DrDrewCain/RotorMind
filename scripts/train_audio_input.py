"""Fit a speech front end against the deployed ToroMind latent space, without a separate ASR."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from src.speech.audio import RATE, from_pcm
from src.speech.command_encoder import (
    TEMPERATURE,
    THRESHOLD,
    AudioInput,
    export,
    prototypes,
    sample_frames,
    spectrum,
)


def interference(n: int, gen: torch.Generator) -> Tensor:
    """Procedural rotor harmonics, wind and sensor hiss. No measured drone audio."""
    t = torch.arange(n) / RATE
    f = 65 + 210 * torch.rand((), generator=gen)
    phase = 2 * math.pi * f * (t + 0.003 * torch.sin(t * (3 + 9 * torch.rand((), generator=gen))))
    rotor = sum(
        torch.sin(phase * k + torch.rand((), generator=gen) * 6.28) / k**0.6 for k in range(1, 9)
    )
    wind = F.interpolate(
        torch.randn(1, 1, n // 32, generator=gen), size=n, mode="linear", align_corners=False
    ).flatten()
    sound: Tensor = rotor * torch.rand((), generator=gen) + wind * torch.rand((), generator=gen)
    sound += torch.randn(n, generator=gen) * (0.02 + 0.25 * torch.rand((), generator=gen))
    return sound


def mixed(wave: Tensor, snr: float, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    noise = interference(len(wave), gen)
    noise *= wave.norm().clamp_min(1e-5) / noise.norm() * 10 ** (-snr / 20)
    return wave + noise, noise


def clips(
    folder: Path, split: str, index: list[dict], seed: int, *, train_snr: tuple[float, float] = (0.0, 15.0)
) -> tuple[Tensor, ...]:
    gen = torch.Generator().manual_seed(seed)
    clean, labels, noisy, signal, noise, human = [], [], [], [], [], []
    for row in index:
        if row["split"] != split:
            continue
        key = row["sha256"]
        if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
            raise ValueError("Invalid clip id")
        data = (folder / (key + ".pcm")).read_bytes()
        if hashlib.sha256(data).hexdigest() != key:
            raise ValueError("Audio mismatch")
        wave = torch.from_numpy(from_pcm(data))
        clean_power = spectrum(wave)
        snr = 5.0
        if split == "train":
            lo, hi = train_snr
            snr = float(torch.rand((), generator=gen) * (hi - lo) + lo)
        mix, interference_wave = mixed(wave, snr, gen)
        mixture = spectrum(mix)
        frames = sample_frames(mixture)
        clean.append(clean_power[sample_frames(clean_power)])
        labels.append(row["label"])
        human.append(row["source"] == "audiobook")
        noisy.append(mixture[frames])
        signal.append(clean_power[frames])
        noise.append(spectrum(interference_wave)[frames])
    if not labels:
        raise ValueError("Empty split")
    return (
        torch.stack(clean),
        torch.tensor(labels),
        torch.stack(noisy),
        torch.stack(signal),
        torch.stack(noise),
        torch.tensor(human),
    )


@torch.no_grad()
def evaluate(net: AudioInput, states: Tensor, batch: tuple[Tensor, ...]) -> dict:
    net.eval()
    clean, y, noisy, signal, noise, human = batch
    result: dict = {}
    active = y != 0
    for name, samples in (("clean", clean), ("noisy", noisy)):
        values, mask = net(samples)
        prob, index = (TEMPERATURE * values @ states.T).softmax(-1).max(-1)
        picked = torch.where(prob >= THRESHOLD, index, 0)
        rate = lambda m: float(m.float().mean())
        result[name] = dict(
            commands=int(active.sum()),
            correct=int((picked[active] == y[active]).sum()),
            accuracy=rate(picked[active] == y[active]),
            top1=rate(index[active] == y[active]),
            rejected=rate(picked[active] == 0),
            unknown=int((~active).sum()),
            false_accepts=int((picked[~active] > 0).sum()),
            human_background=int(human.sum()),
            human_false_accepts=int((picked[human] > 0).sum()),
            confusion=torch.bincount(y * len(states) + picked, minlength=len(states) ** 2)
            .view(len(states), -1)
            .tolist(),
        )
        if name == "noisy":

            def db(a: Tensor, b: Tensor) -> Tensor:
                return 10 * torch.log10(
                    a[active].sum((1, 2)) / b[active].sum((1, 2)).clamp_min(1e-9)
                )

            start = db(signal, noise)
            end = db(signal * mask.square(), noise * mask.square())
            result["snr_db"] = dict(
                before=float(start.mean()),
                after=float(end.mean()),
                improvement=float((end - start).mean()),
                retained_speech_power=float(
                    (signal * mask.square())[active].sum() / signal[active].sum()
                ),
            )
    return result


def train(folder: Path, states_file: Path, out: Path, epochs: int) -> None:
    if not 1 <= epochs <= 150:
        raise ValueError("Invalid epoch count")
    torch.set_num_threads(3)
    torch.manual_seed(443)
    identity = json.loads(states_file.read_text())
    states = prototypes(torch.tensor(identity["states"]))
    index = json.loads((folder / "index.json").read_text())
    if len(set(row["sha256"] for row in index)) != len(index):
        raise ValueError("Repeated clip")
    speakers: dict[str, str] = {}
    for row in index:
        if speakers.setdefault(row["speaker"], row["split"]) != row["split"]:
            raise ValueError("Voice shared across splits")
    out.mkdir(parents=True, exist_ok=False)
    print(
        json.dumps(
            dict(
                epoch=0,
                train=sum(row["split"] == "train" for row in index),
                validation=sum(row["split"] == "validation" for row in index),
                epochs=epochs,
            )
        ),
        flush=True,
    )
    clean, labels, noisy, signal, noise, _ = clips(folder, "train", index, 427)
    valid = clips(folder, "validation", index, 428)
    net = AudioInput()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in torch.randperm(len(labels)).split(96):
            n = len(ids)
            # Re-pair clean clips and interference at new amplitudes each pass.
            # Also train on actual waveform sums, which include phase effects.
            choice = torch.rand(n, 1, 1)
            other = noise[torch.randint(len(noise), (n,))]
            other = other / other.mean((1, 2), keepdim=True).clamp_min(1e-10)
            source = torch.where(choice < 0.3, signal[ids], clean[ids])
            extra = other * source.mean((1, 2), keepdim=True) * torch.rand(n, 1, 1).square()
            added = torch.where(choice < 0.3, noise[ids], torch.where(choice > 0.75, 0.0, extra))
            samples = torch.where(choice < 0.3, noisy[ids], source + added)
            unknown = choice < 0.06
            samples = torch.where(unknown, added, samples)
            source = torch.where(unknown, 0.0, source)
            y = torch.where(unknown.flatten(), 0, labels[ids])
            # Frequency masking prevents a single formant becoming a shortcut.
            lo = torch.randint(0, 64, (n, 1, 1))
            samples = samples.masked_fill(
                (torch.arange(64) - lo).abs() <= torch.randint(0, 4, (n, 1, 1)), 0
            )
            z, gain = net(samples)
            intent = F.cross_entropy(TEMPERATURE * z @ states.T, y, label_smoothing=0.015)
            ideal = source / (source + added).clamp_min(1e-10)
            weight = (source + added).sqrt()
            denoise = (
                ((gain - ideal).square() * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1e-8)
            ).mean()
            loss = intent + 3 * denoise
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        result = evaluate(net, states, valid)
        row = dict(
            epoch=epoch,
            epochs=epochs,
            clean=result["clean"]["accuracy"],
            noisy=result["noisy"]["accuracy"],
            false_accepts=sum(result[k]["false_accepts"] for k in ("clean", "noisy")),
            gain=result["snr_db"]["improvement"],
        )
        history.append(row)
        print(json.dumps(row), flush=True)
        score = row["clean"] + row["noisy"] - 2 * row["false_accepts"] / result["noisy"]["unknown"]
        if score > best:
            best, selected = score, epoch
            torch.save(net.state_dict(), out / "input.pt")
    net.load_state_dict(torch.load(out / "input.pt", weights_only=True))
    test = clips(folder, "test", index, 429)
    report = dict(
        selected=selected,
        manifest=identity["manifestHash"],
        intents=identity["intents"],
        parameters=sum(p.numel() for p in net.parameters()),
        train=len(labels),
        validation=len(valid[1]),
        test=evaluate(net, states, test),
        history=history,
        threshold=THRESHOLD,
        sha256=export(net, identity, out / "audio.bin"),
    )
    (out / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(selected=selected, after=best)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=42)
    args = parser.parse_args()
    train(args.folder, args.states, args.output, args.epochs)
