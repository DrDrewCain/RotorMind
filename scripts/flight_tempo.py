"""Test whether time scaling recovers motion when a fixed-speed lookup abstains."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from .cycle_memory import direction


class Proposal(NamedTuple):
    direction: int
    speed: int  # tenths of a second in the source per query second
    delay: int
    residual: float
    support: int
    neighbors: int


def align(track: np.ndarray, variable: bool) -> Proposal | None:
    if track.ndim != 2 or track.shape[1] != 3 or not np.isfinite(track).all():
        raise ValueError("Expected finite XYZ velocities")
    n = len(track) - 1
    if n < 41:
        return None
    q = track[-21:]
    variation = np.square(q - q.mean(0)).sum() / len(q)
    if variation <= 0.025:
        return None
    weights = q[:, 0] + 1j * q[:, 2]
    groups: list[tuple[float, int, int, int]] = []
    for speed in range(7, 14) if variable else (10,):
        # Finish before the first point of the query, with no shared observation.
        end = np.arange(speed * 2, n - 20 - speed)
        if not len(end):
            continue
        offsets = np.arange(-20, 1) * speed
        a = end[:, None] + offsets // 10
        samples = (
            track[a] * (1 - (offsets % 10 / 10)[:, None])
            + track[end[:, None] - ((-offsets) // 10)] * (offsets % 10 / 10)[:, None]
        )
        samples *= speed / 10
        xy = samples[:, :, 0] + 1j * samples[:, :, 2]
        product = (xy.conj() * weights).sum(1)
        error = (
            np.square(samples).sum((1, 2))
            + np.square(q).sum()
            - 2 * (abs(product) + np.sum(samples[:, :, 1] * q[:, 1], axis=1))
        )
        error = error.clip(min=0) / (len(q) * variation)
        near = error < 0.35
        if near.any():
            angle = np.angle(product[near])
            candidates = end[near]
            future = track[candidates + speed] * (speed / 10)
            z = (future[:, 0] + 1j * future[:, 2]) * np.exp(1j * angle)
            future[:, 0] = z.real
            future[:, 2] = z.imag
            groups.extend(
                (float(err), speed, int(n - j), direction(v))
                for err, j, v in zip(error[near], candidates, future, strict=True)
            )
    if not groups:
        return None
    best = min(groups)[0]
    strong = [g for g in groups if g[0] <= best * 1.25 + 0.001]
    votes = np.bincount([g[-1] for g in strong], minlength=7)
    pick = int(votes.argmax())
    if votes[pick] * 4 < 3 * len(strong):
        return None
    cost, rate, delay, _ = min(g for g in strong if g[-1] == pick)
    return Proposal(pick, rate, delay, cost, int(votes[pick]), len(strong))


class Tempo:
    def __init__(self, variable: bool):
        self.variable = variable
        self.track = np.empty((0, 3))
        self.last: int | None = None
        self.pending: tuple[int, int] | None = None
        self.wins = self.losses = 0.0

    def issue(
        self, t: int, h: np.ndarray, fixed: int, adaptive: int, occupied: bool
    ) -> tuple[int, int, Proposal | None]:
        if (
            type(t) != int
            or t < 0
            or (self.last is not None and t <= self.last)
            or h.shape != (21, 3)
            or not np.isfinite(h).all()
            or fixed not in range(7)
            or adaptive not in range(7)
        ):
            raise ValueError("Invalid observations or order")
        if self.last is None or t != self.last + 1:
            self.track = h[::2].astype(float)
            self.wins = self.losses = 0.0
        else:
            if not np.array_equal(self.track[-1], h[0]):
                raise ValueError("Observation gap")
            self.track = np.concatenate([self.track, h[2::2]])[-1201:]
            if self.pending is not None:
                now = direction(h[-1])
                self.wins = 0.98 * self.wins + int(self.pending[0] == now)
                self.losses = 0.98 * self.losses + int(self.pending[1] == now)
        self.last = t
        self.pending = None
        vote = None if occupied else align(self.track, self.variable)
        if vote is None:
            return fixed, adaptive, None
        if vote.direction != adaptive:
            self.pending = (vote.direction, adaptive)
            if self.wins + 1 > self.losses:
                adaptive = vote.direction
        return vote.direction, adaptive, vote
