"""One-second forecasts from recurrences in a bounded buffer of measured velocity."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


HZ = 20
HISTORY = 6 * HZ
MAX_LAG = 20 * HZ
LIMIT = HISTORY + MAX_LAG + 1


class Match(NamedTuple):
    direction: int
    lag: int
    signs: tuple[int, int, int]
    residual: float


def direction(v: np.ndarray) -> int:
    axis = int(np.abs(v).argmax())
    return 0 if abs(v[axis]) < 0.25 else 1 + 2 * axis + int(v[axis] < 0)


def find_cycle(v: np.ndarray, reflect: bool) -> Match | None:
    """Fit signed lags using only pairs whose two measurements are already visible."""
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("Expected measured velocities")
    n = len(v)
    if n < 3 * HZ + 1:
        return None
    lags = np.arange(HZ, min(MAX_LAG, n - 1 - 2 * HZ) + 1)
    # Compare at 10 Hz, retaining 50 ms resolution for the selected lag.
    offsets = np.arange(0, min(HISTORY, n - 1 - HZ) + 1, 2)
    idx = n - 1 - lags[:, None] - offsets
    ok = idx >= 0
    count = ok.sum(1)
    x = v[n - 1 - offsets]
    y = v[idx.clip(min=0)]
    product = np.einsum("ni,mni,mn->mi", x, y, ok)
    signs = np.where(product < 0, -1, 1) if reflect else np.ones_like(product, dtype=int)
    energy = ok @ (x * x).sum(1)
    centered = energy - np.square(ok @ x).sum(1) / count
    old = np.einsum("mni,mni,mn->m", y, y, ok)
    cost = (energy + old - 2 * (product * signs).sum(1)).clip(min=0)
    residual = cost / np.maximum(energy, 1e-9)
    good = (centered > 0.025 * count) & (residual < 0.18) & (cost < 0.32 * centered)
    if not good.any():
        return None
    # Penalize spuriously precise matches supported by very little joint history.
    scores = np.where(good, residual + 0.5 / count, np.inf)
    best = int(scores.argmin())
    strong = np.flatnonzero(scores <= scores[best] + 0.015)
    # Old endpoint plus horizon is at most the last observed sample.
    pred = v[n - 1 - lags[strong] + HZ] * signs[strong]
    votes = {direction(p) for p in pred}
    if len(votes) != 1:
        return None
    s = signs[best]
    return Match(
        votes.pop(), int(lags[best]), (int(s[0]), int(s[1]), int(s[2])), float(residual[best])
    )


class Decision(NamedTuple):
    fixed: int
    adaptive: int
    feedback: int | None
    match: Match | None
    wins: float
    losses: float


class Cycle:
    def __init__(self, reflect: bool) -> None:
        self.reflect = reflect
        self.track = np.empty((0, 3))
        self.t = 0
        self.wins = self.losses = 0.0
        self.pending: tuple[int, int] | None = None

    def issue(self, h: np.ndarray, fixed: int, adaptive: int) -> Decision:
        """Score the last disagreement, then issue the next pair of forecasts."""
        if (
            h.shape != (HZ + 1, 3)
            or not np.isfinite(h).all()
            or fixed not in range(7)
            or adaptive not in range(7)
        ):
            raise ValueError("Invalid history or baseline")
        if self.t and not np.array_equal(self.track[-1], h[0]):
            raise ValueError("Reset memory at a recording gap")
        self.track = np.concatenate([self.track, h[1:] if self.t else h])[-LIMIT:]
        if self.pending is not None:
            candidate, control = self.pending
            actual = direction(h[-1])
            self.wins = self.wins * 0.94 + int(actual == candidate)
            self.losses = self.losses * 0.94 + int(actual == control)
        self.pending = None
        match = find_cycle(self.track, self.reflect)
        if match is not None:
            fixed = match.direction
            if adaptive != fixed:
                self.pending = (fixed, adaptive)
                if 3 + self.wins > 1 + self.losses:
                    adaptive = fixed
        feedback = self.t - 1 if self.t else None
        self.t += 1
        return Decision(fixed, adaptive, feedback, match, self.wins, self.losses)
