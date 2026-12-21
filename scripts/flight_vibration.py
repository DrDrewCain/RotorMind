"""Bounded spectral readout from past inertial signals on the 200 Hz replay grid."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .flight_impulse import WIDTH, Impulse

MODES = ("blind", "clock", "spectrum")
SAMPLES = (200, 100, 50)
BANDS = 5
TIMING = 2 * (BANDS + 1) * len(SAMPLES)
WIDTH_EXTRA = TIMING + 6 * BANDS * len(SAMPLES)


def band_power(x: Tensor) -> Tensor:
    """Mean square per 8 Hz band from 4 through 44 Hz, excluding the upper edge."""
    if x.ndim != 3 or x.size(1) not in SAMPLES or not x.is_floating_point():
        raise ValueError("Expected a quarter, half or full second")
    n = x.size(1)
    samples = torch.hann_window(n, device=x.device, dtype=x.dtype)
    centered = x - x.mean(1, keepdim=True)
    spectrum: Tensor = torch.fft.rfft(centered * samples[None, :, None], dim=1)
    lo = n // 50
    power: Tensor = spectrum[:, lo : 11 * lo].abs().square() * (2 / (n * samples.square().sum()))
    return torch.sum(power.transpose(1, 2).reshape(x.size(0), x.size(2), BANDS, 2 * lo), dim=-1)


def features(sensor: Tensor) -> Tensor:
    if sensor.shape != (len(sensor), 20, 92) or not torch.isfinite(sensor).all():
        raise ValueError("Expected complete, aligned sensor histories")
    raw = sensor[:, :, 12:].reshape(-1, 200, 8)
    ticks = raw[:, :, 6:]
    if not ((ticks == 0) | (ticks == 1)).all():
        raise ValueError("Invalid sensor availability indicators")
    clock = []
    bands = []
    for n in SAMPLES:
        power = band_power(raw[:, -n:]).sqrt()
        clock.extend([ticks[:, -n:].mean(1), power[:, 6:].flatten(1)])
        bands.append(power[:, :6].flatten(1))
    return torch.cat([torch.cat(clock, 1), torch.log1p(10 * torch.cat(bands, 1))], 1)


class Vibration(Impulse):
    def __init__(self, arm: str):
        if arm not in MODES:
            raise ValueError("Invalid spectral arm")
        super().__init__("impulse")
        self.arm = arm
        self.modulation = nn.Sequential(
            nn.Linear(WIDTH_EXTRA, 64), nn.SiLU(), nn.Linear(64, 2 * WIDTH)
        )

    def predict(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        core, imu, raw = x.split([174, 7 * WIDTH, WIDTH_EXTRA], dim=1)
        if self.arm == "blind":
            raw = torch.zeros_like(raw)
        elif self.arm == "clock":
            raw = torch.cat([raw[:, :TIMING], torch.zeros_like(raw[:, TIMING:])], 1)
        scale, bias = self.modulation(raw).chunk(2, dim=1)
        adjusted = imu.reshape(-1, 7, WIDTH) * (1 + scale.tanh()[:, None]) + bias[:, None]
        return super().predict(torch.cat([core, adjusted.flatten(1)], 1), expert)
