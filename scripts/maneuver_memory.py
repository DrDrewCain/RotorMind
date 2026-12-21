"""Compare measured velocity patterns and follow only completed earlier continuations."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple
import numpy as np
from .cycle_memory import direction

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/maneuver-memory.json"
OFFSETS = np.array([0, 2, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 140, 160])
HZ = 10


class Vote(NamedTuple):
    direction: int
    delay: int
    distance: float
    support: int
    neighbors: int


class Decision(NamedTuple):
    fixed: int
    adaptive: int
    vote: Vote | None
    wins: float
    losses: float


def _search(track: np.ndarray, transformed: np.ndarray, seconds: int) -> Vote | None:
    n = len(track) - 1
    offsets = OFFSETS[OFFSETS <= n - 3 * HZ]
    if len(offsets) < 6:
        return None
    end = n - offsets
    target = transformed[end]
    centered = target - target.mean(0)
    variation = float((centered * centered).sum() / len(target))
    if variation <= 0.01:
        return None
    last = min(seconds * HZ, int(end[-1]))
    # Accumulate over contiguous slices, without constructing a lag x history cube.
    cost = np.zeros(last - 2 * HZ + 1)
    for j, ref in zip(end, target, strict=True):
        delta = transformed[j - last : j - 2 * HZ + 1] - ref
        cost += np.einsum("ij,ij->i", delta, delta)
    cost /= len(target)
    best = int(cost.argmin())
    if cost[best] >= 0.20 * variation:
        return None
    near = np.flatnonzero(cost <= 1.25 * cost[best] + 0.001)
    # All these indices precede the current measurement by at least one second.
    earlier = track[n - last + near + HZ]
    axis = np.argmax(np.abs(earlier), axis=1)
    speed = earlier[np.arange(len(axis)), axis]
    labels = np.where(abs(speed) < 0.25, 0, 2 * axis + 1 + (speed < 0))
    counts = np.bincount(labels, minlength=7)
    winner = int(counts.argmax())
    if counts[winner] * 4 < 3 * len(near):
        return None
    same = near[labels == winner]
    chosen = int(same[cost[same].argmin()])
    return Vote(winner, last - chosen, float(cost[chosen]), int(counts[winner]), len(near))


def match(track: np.ndarray, seconds: int) -> Vote | None:
    if (
        seconds not in (20, 360)
        or track.ndim != 2
        or track.shape[1] != 3
        or not np.isfinite(track).all()
    ):
        raise ValueError("Expected a complete finite velocity track")
    return _search(track, np.arcsinh(track), seconds)


class History:
    """Delay the vote comparison until the next sample and reset after gaps."""

    def __init__(self, seconds: int) -> None:
        if seconds not in (20, 360):
            raise ValueError("Unknown memory span")
        self.seconds = seconds
        self.last: int | None = None
        self.pending: tuple[int, int, int] | None = None
        self.track = np.empty((0, 3))
        self.features = np.empty((0, 3))
        self.counts = np.zeros((2, 2))

    def issue(self, t: int, velocity: np.ndarray, fixed: int, adaptive: int) -> Decision:
        if (
            type(t) is not int
            or t < 0
            or self.last is not None
            and t <= self.last
            or velocity.shape != (21, 3)
            or not np.isfinite(velocity).all()
            or fixed not in range(7)
            or adaptive not in range(7)
        ):
            raise ValueError(
                "Expected an increasing tick, one measured second and two base decisions"
            )
        now = direction(velocity[-1])
        if self.last is not None and t == self.last + 1:
            if not np.array_equal(self.track[-1], velocity[0]):
                raise ValueError("Disconnected history")
            if self.pending is not None:
                group, proposal, base = self.pending
                self.counts[group] *= 0.98
                self.counts[group] += [int(proposal == now), int(base == now)]
            block = velocity[2::2].astype(float)
            size = self.seconds * HZ + int(OFFSETS[-1]) + 1
            self.track = np.concatenate([self.track, block])[-size:]
            self.features = np.concatenate([self.features, np.arcsinh(block)])[-size:]
        else:
            self.track = velocity[::2].astype(float)
            self.features = np.arcsinh(self.track)
            self.counts.fill(0)
        self.last = t
        self.pending = None
        vote = _search(self.track, self.features, self.seconds)
        if vote is None:
            return Decision(fixed, adaptive, None, 0.0, 0.0)
        group = int(vote.direction != now)
        wins, losses = self.counts[group]
        if vote.direction != adaptive:
            self.pending = group, vote.direction, adaptive
            if wins + 2 > losses + 1:
                adaptive = vote.direction
        return Decision(vote.direction, adaptive, vote, float(wins), float(losses))
