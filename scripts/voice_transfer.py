"""Offline acoustic transfer benchmark. Use only the encoder, never transcripts.

The optional local open-weight reference is separate from the default on-device
front end. All command projections are trained against RotorMind's latent keys.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.speech.command_encoder import MAX_SAMPLES
from .recorded_words import digest

ENCODER_PARENT = "25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead"


def log_mel(wave: Tensor, filters: Tensor) -> Tensor:
    """Per-clip dynamic range. An adjacent loud recording must not affect the result."""
    if wave.ndim != 2 or not 256 <= wave.size(1) <= MAX_SAMPLES or not wave.isfinite().all():
        raise ValueError("Expected finite, mono 16 kHz input up to five seconds")
    x = F.pad(wave, (0, MAX_SAMPLES - wave.size(1)))
    z = torch.stft(x, 400, 160, window=torch.hann_window(400), return_complex=True)
    db = (filters @ z[..., :-1].abs().square()).clamp_min(1e-10).log10()
    return (torch.maximum(db, db.amax((1, 2), keepdim=True) - 8) + 4) / 4


def summarize(hidden: Tensor, samples: Tensor) -> Tensor:
    """Pool only timesteps in the original recording."""
    if samples.shape != (len(hidden),) or (samples < 256).any() or (samples > MAX_SAMPLES).any():
        raise ValueError("Invalid audio length")
    mask = (torch.arange(hidden.size(1), device=hidden.device) * 320 < samples[:, None])[..., None]
    mean = (hidden * mask).sum(1) / mask.sum(1)
    peak = hidden.masked_fill(~mask, -torch.inf).amax(1)
    return torch.cat((mean, peak), 1)


class SpeechFeatures:
    def __init__(self, path: Path, device: str) -> None:
        from whisper.audio import mel_filters
        from whisper.model import AudioEncoder

        if digest(path) != ENCODER_PARENT:
            raise ValueError("Expected a verified local Whisper base.en checkpoint")
        raw = torch.load(path, weights_only=True, map_location="cpu")
        enc = AudioEncoder(80, 1500, 512, 8, 6)
        enc.load_state_dict(
            {k[8:]: v for k, v in raw["model_state_dict"].items() if k.startswith("encoder.")}
        )
        self.encoder = enc.eval().requires_grad_(False).to(device)
        self.device = device
        self.filters = mel_filters("cpu", 80)

    @torch.no_grad()
    def __call__(self, wave: Tensor, samples: Tensor) -> Tensor:
        if (samples > wave.size(1)).any() or len(wave) != len(samples):
            raise ValueError("Truncated audio")
        enc = self.encoder
        mask = torch.arange(wave.size(1)) < samples[:, None]
        x = log_mel(wave.masked_fill(~mask, 0), self.filters).to(self.device)
        x = F.gelu(enc.conv2(F.gelu(enc.conv1(x)))).transpose(1, 2)
        x = x + enc.positional_embedding[: x.size(1)]
        layers = []
        for i, block in enumerate(enc.blocks):
            x = block(x)
            if i in (3, 5):
                layers.append(summarize(enc.ln_post(x), samples.to(x.device)))
        return torch.cat(layers, 1).cpu()


class Projection(nn.Module):
    """Map pooled acoustic features into the shared command space."""

    centre: Tensor
    scale: Tensor

    def __init__(self, width: int = 2048) -> None:
        super().__init__()
        self.register_buffer("centre", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.project = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(width, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 896),
        )

    @torch.no_grad()
    def fit_statistics(self, train: Tensor) -> None:
        if train.ndim != 2 or len(train) < 2 or not train.isfinite().all():
            raise ValueError("Expected a finite training bank")
        self.centre.copy_(train.mean(0))
        self.scale.copy_(train.std(0).clamp_min(1e-4))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(self.project(((x - self.centre) / self.scale).clamp(-8, 8)), dim=1)
