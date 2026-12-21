"""Predict a signed change of velocity from the last second of inertial observations."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .flight_context import Context
from .instrument_motion import AXES

RULES = ("motion", "measured", "impulse")
SCALES = (1, 2, 5, 10, 20)
WIDTH = 6 * len(SCALES)


def cues(h: Tensor, sensor: Tensor) -> Tensor:
    if (
        h.shape != (len(h), 21, 6)
        or sensor.shape != (len(h), 20, 12)
        or not torch.isfinite(h).all()
        or not torch.isfinite(sensor).all()
    ):
        raise ValueError("Expected aligned one-second prefixes only")
    gyro, force, wobble, noise = sensor.split(3, -1)
    axes = AXES.to(sensor)
    up = h[:, 1:, 3:]
    tip = torch.linalg.cross(gyro, up)
    rows = []
    for n in SCALES:

        def mean(x: Tensor) -> Tensor:
            return x[:, -n:].mean(1)

        def view(x: Tensor) -> Tensor:
            return x @ axes.T

        impulse = mean(force) * (0.05 * n)
        rows.extend(
            [
                view(impulse),
                view(impulse - (h[:, -1, :3] - h[:, -1 - n, :3])),
                view(mean(tip)),
                view(mean(noise)).abs(),
                mean(wobble).norm(dim=1, keepdim=True).expand(-1, 7),
                mean(force).norm(dim=1, keepdim=True).expand(-1, 7),
            ]
        )
    return torch.stack(rows, 2).asinh().flatten(1)


class Impulse(Context):
    def __init__(self, mode: str):
        super().__init__()
        if mode not in RULES:
            raise ValueError("Invalid impulse comparison")
        self.mode = mode
        self.inertial = nn.Sequential(nn.Linear(WIDTH, 48), nn.SiLU(), nn.Linear(48, 48))
        self.delta = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 4))
        self.fuse = nn.Linear(4, 4, bias=False)

    def predict(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if x.shape != (len(expert), 174 + 7 * WIDTH):
            raise ValueError("Missing signed features")
        state = self.representation(x[:, :174], expert)
        obs = x[:, 174:].reshape(-1, 7, WIDTH)
        if self.mode == "motion":
            obs = torch.zeros_like(obs)
        extra = self.inertial(obs)
        merged = torch.cat([state[:, :, :48] + extra, state[:, :, 48:]], 2)
        delta = self.delta(merged)
        logits, q, k = self.readout(merged).split([4, 16, 16], 2)
        return (
            (logits + self.fuse(delta)).transpose(1, 2),
            F.normalize(q, dim=2),
            F.normalize(k, dim=2),
            delta.transpose(1, 2),
        )

    def forward(self, x: Tensor, expert: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits, q, k, _ = self.predict(x, expert)
        return logits, q, k


def change_target(series: Tensor) -> Tensor:
    if series.shape != (len(series), 41, 6):
        raise ValueError("Expected four future velocity targets")
    return ((series[:, 25::5, :3] - series[:, 20:21, :3]) @ AXES.to(series).T).asinh()
