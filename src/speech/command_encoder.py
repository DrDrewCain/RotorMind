"""ToroMind audio input. Suppress interference then align speech with the shared MoE."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BANDS, FRAMES, WIDTH = 64, 128, 896
FFT, HOP = 256, 128
MAX_SAMPLES = 80000
TEMPERATURE = 20.0
THRESHOLD = 0.80


def spectrum(wave: Tensor) -> Tensor:
    """Non-centred 16 ms Hann analysis, adjacent FFT bins pooled in pairs."""
    if wave.ndim != 1 or not FFT <= wave.numel() <= MAX_SAMPLES or not wave.isfinite().all():
        raise ValueError("Expected at most five seconds of mono 16 kHz speech")
    bins = torch.fft.rfft(wave.float().unfold(0, FFT, HOP) * torch.hann_window(FFT))[:, :-1]
    power: Tensor = bins.abs().square().view(-1, BANDS, 2).sum(-1)
    return power


def sample_frames(power: Tensor) -> Tensor:
    # Trim quiet margins using the mixture alone, never the isolated target.
    level = power.sum(1)
    selected = (level >= level.max() * 0.02).nonzero().flatten()
    start = max(0, int(selected[0]) - 7)
    stop = min(len(power) - 1, int(selected[-1]) + 7)
    return torch.linspace(start, stop, FRAMES, dtype=torch.float64).add(0.5).floor().long()


def prototypes(states: Tensor) -> Tensor:
    if states.ndim != 2 or states.size(1) != WIDTH or not states.isfinite().all():
        raise ValueError("Expected valid ToroMind hidden states")
    return F.normalize(states - states.mean(0), dim=-1)


class AudioInput(nn.Module):
    """The output is an embedding. There is no independent command vocabulary head."""

    def __init__(self) -> None:
        super().__init__()
        self.mask = nn.Sequential(
            nn.Linear(2 * BANDS, 80), nn.ReLU(), nn.Linear(80, BANDS), nn.Sigmoid()
        )
        layers: list[nn.Module] = []
        channels = BANDS
        for width in (64, 80, 96, 96):
            layers.extend(
                [
                    nn.Conv1d(channels, width, 5, stride=2, padding=2),
                    nn.BatchNorm1d(width),
                    nn.ReLU(),
                ]
            )
            channels = width
        self.temporal = nn.Sequential(*layers)
        self.project = nn.Sequential(nn.Dropout(0.15), nn.Linear(channels * 2, WIDTH))

    def forward(self, power: Tensor) -> tuple[Tensor, Tensor]:
        peak = power.amax((1, 2), keepdim=True).clamp_min(1e-10)
        level = (1 + (power / peak).clamp_min(1e-6).log10() / 6).clamp(0, 1)
        delta = level - level.mean(1, keepdim=True)
        gains = self.mask(torch.cat((level, delta), 2))
        # Suppression is on the recognition path. The mask also supports an
        # independent power-domain SNR check against isolated clean speech.
        encoded = self.temporal((level * gains).transpose(1, 2))
        pooled = torch.cat((encoded.mean(-1), encoded.amax(-1)), 1)
        return F.normalize(self.project(pooled), dim=1), gains


def export(net: AudioInput, identity: dict, output: Path) -> str:
    net.eval()
    layers = [net.mask[0], net.mask[2]]
    for i in range(0, len(net.temporal), 3):
        conv, norm = net.temporal[i], net.temporal[i + 1]
        assert isinstance(conv, nn.Conv1d) and isinstance(norm, nn.BatchNorm1d)
        layers.append(torch.nn.utils.fuse_conv_bn_eval(conv, norm))
    layers.append(net.project[1])
    raw = b"".join(
        p.detach().numpy().astype("<f4").tobytes() for layer in layers for p in layer.parameters()
    )
    head = json.dumps(
        dict(
            format=1,
            manifest=identity["manifestHash"],
            intents=identity["intents"],
            threshold=THRESHOLD,
            temperature=TEMPERATURE,
        ),
        separators=(",", ":"),
    ).encode()
    head += b" " * (-len(head) % 4)
    data = struct.pack("<I", len(head)) + head + raw
    output.write_bytes(data)
    return hashlib.sha256(data).hexdigest()
