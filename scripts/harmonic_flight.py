"""Causal spectral features for maneuver timing, shared by signed directions."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .compass_flight import Compass
from .flight_update import segments
from .instrument_motion import AXES

SECONDS = (4, 8, 16)
MODES = ("motion", "magnitude", "phase")


def oscillation(v: Tensor) -> Tensor:
    """Use the dominant non-DC frequency per axis to estimate changes from now."""
    if (
        v.ndim != 3
        or v.shape[-1] != 3
        or v.shape[1] not in [s * 10 for s in SECONDS]
        or not torch.is_floating_point(v)
        or not v.isfinite().all()
    ):
        raise ValueError("Expected complete 10 Hz histories")
    n = v.shape[1]
    dc = v.mean(1)
    centered = v - dc[:, None]
    # Convert the positive-frequency coefficient to a real sinusoid amplitude.
    spectrum = torch.fft.rfft(centered, dim=1, norm="forward")[:, 1 : n // 10 + 1] * 2
    peak = spectrum.abs().argmax(1, keepdim=True)
    weight = spectrum.gather(1, peak).squeeze(1)
    amp = weight.abs()
    hz = (peak.squeeze(1) + 1).to(v) * (10 / n)
    hz = hz.masked_fill(amp < 1e-6, 0)
    share = (amp.square() / (2 * centered.square().mean(1)).clamp_min(1e-8)).clamp_max(1)
    # The last sample is one sampling period before the Fourier time origin.
    t = v.new_tensor([0, 0.25, 0.5, 0.75, 1]) - 0.1
    phase = 2 * torch.pi * hz[:, None, :] * t[None, :, None]
    wave = weight.real[:, None] * phase.cos() - weight.imag[:, None] * phase.sin()
    change = wave[:, 1:] - wave[:, :1]
    axes = AXES.to(v)
    velocity = v[:, -1:, :] + change
    projected = axes @ velocity.transpose(1, 2)
    margin = projected - velocity.abs().amax(2)[:, None]
    margin[:, 0] += 0.25
    stats = torch.stack((hz, amp, share), dim=2)
    band = axes.abs() @ stats
    mean = dc @ axes.T
    return torch.cat(
        (
            torch.ones_like(mean[:, :, None]),
            band,
            mean[:, :, None],
            axes @ change.transpose(1, 2),
            margin,
        ),
        2,
    )


def clock_features(h: Tensor, flights: list[str], hop: int) -> Tensor:
    """Reconstruct each prefix from the velocity samples already received.

    Dense training advances by one 50 ms tick. Replay advances by twenty.
    Never pad pre-flight history or let the previous flight seed a spectrum.
    """
    if hop not in (1, 20) or h.shape != (len(flights), 21, 3) or not h.isfinite().all():
        raise ValueError("Invalid measurement clock")
    out = h.new_zeros(len(h), 7, len(SECONDS), 13)
    for a, z in segments(flights):
        if not torch.equal(h[a : z - 1, hop:], h[a + 1 : z, :-hop]):
            raise ValueError("Noncontiguous observed velocity")
        series = torch.cat([h[a, :-hop], h[a:z, -hop:].reshape(-1, 3)])
        for i, duration in enumerate(SECONDS):
            count = duration * 10
            first = (2 * count - 2 - 20 + hop - 1) // hop
            if a + first >= z:
                continue
            start = 20 + first * hop - 2 * (count - 1)
            clips = series[start:].unfold(0, 2 * count - 1, hop).transpose(1, 2)[:, ::2]
            out[a + first : z, :, i] = oscillation(clips)
    return out


def evidence(logits: Tensor, v: Tensor, features: Tensor, mode: str) -> Tensor:
    if (
        mode not in MODES
        or v.shape != (len(v), 3)
        or features.shape != (len(v), 7, 3, 13)
        or not features.isfinite().all()
        or logits.shape != (len(v), 4, 7)
    ):
        raise ValueError("Unknown or incomplete phase inputs")
    if mode == "motion":
        features = torch.zeros_like(features)
    elif mode == "magnitude":
        features = features.clone()
        features[:, :, :, 5:] = 0
    axes = AXES.to(v)
    along = v @ axes.T
    vertical = axes[:, 1].expand_as(along)
    info = torch.stack(
        [
            along,
            v.norm(dim=1, keepdim=True).expand_as(along),
            vertical,
            vertical.abs(),
            axes.norm(dim=1).expand_as(along),
        ],
        2,
    )
    return torch.cat(
        [info, F.log_softmax(logits, dim=2).transpose(1, 2), features.flatten(2)], 2
    ).asinh()


class Harmonic(Compass):
    def __init__(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError("Unknown phase mode")
        super().__init__(True)
        self.band = mode
        last = nn.Linear(32, 4)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.correction = nn.Sequential(
            nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), last, nn.Tanh()
        )

    def estimate(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.shape != (len(x), 740 + 7 * 3 * 13):
            raise ValueError("Missing harmonic features")
        base, q, k, z = super().estimate(x[:, :740], expert)
        inputs = evidence(base, x[:, 174:177], x[:, 740:].reshape(-1, 7, 3, 13), self.band)
        return base + 3 * self.correction(inputs).transpose(1, 2), q, k, z
