"""Separate sufficient statistics for steady flight and changes, one pending observation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from .cycle_memory import direction
from .instrument_motion import AXES

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/flight-balance.json"
BASIS = AXES.numpy().astype(np.float64)
IDENTITY = np.eye(7)
WIDTH = 18


def design(h: np.ndarray, p: np.ndarray) -> np.ndarray:
    """One feature row per candidate with shared weights across horizontal axes."""
    v = h[-1, :3]
    scores = BASIS @ v
    scores[0] = 0.25
    recent = BASIS @ ((v - h[-6, :3]) * 4)
    prior = BASIS @ ((h[-6, :3] - h[-11, :3]) * 4)
    tilt = BASIS @ ((h[-1, 3:] - BASIS[3]) * 9.81)
    motion = np.tanh(np.stack([scores, scores - scores.max(), recent, prior, tilt], 1))
    vertical = BASIS[:, 1]
    now = IDENTITY[direction(v)]
    return np.column_stack(
        [
            p.T,
            motion,
            now,
            IDENTITY[0],
            vertical,
            abs(vertical),
            now * p[-1],
            now * np.tanh(np.linalg.norm(v)),
            p[-1] * motion[:, 2],
            p[0] - p[-1],
            np.ones(7),
        ]
    )


class Readout:
    """Predict before learning. Updates use only the next observed direction."""

    def __init__(self) -> None:
        self.last: int | None = None
        self.endpoint: np.ndarray
        self.pending: tuple[np.ndarray, np.ndarray, int]
        self.mass = np.zeros(2)
        self.gram = np.zeros((2, WIDTH, WIDTH))
        self.rhs = np.zeros((2, WIDTH))
        self.weights = np.zeros((2, WIDTH))

    def scales(self) -> np.ndarray:
        scales: np.ndarray = np.sqrt((8 + self.mass.min()) / (8 + self.mass))
        return scales

    def _settle(self, observed: int) -> None:
        x, probabilities, current = self.pending
        group = int(current != observed)
        self.mass *= 0.995
        self.gram *= 0.995
        self.rhs *= 0.995
        self.mass[group] += 1
        self.gram[group] += x.T @ x
        self.rhs[group] += x.T @ (IDENTITY[observed] - probabilities)
        for i, scale in enumerate((np.ones(2), self.scales())):
            matrix = 2 * np.eye(WIDTH) + scale[0] * self.gram[0] + scale[1] * self.gram[1]
            self.weights[i] = np.linalg.solve(matrix, scale @ self.rhs)

    def issue(self, t: int, history: np.ndarray, probabilities: np.ndarray) -> tuple[int, int]:
        h = np.asarray(history, dtype=np.float64)
        p = np.asarray(probabilities, dtype=np.float64)
        if (
            type(t) is not int
            or t < 0
            or (self.last is not None and t <= self.last)
            or h.shape != (21, 6)
            or not np.isfinite(h).all()
            or p.shape != (4, 7)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or (abs(p.sum(1) - 1) > 1e-6).any()
        ):
            raise ValueError(
                "Expected increasing ticks, measured history and four probability vectors"
            )
        current = direction(h[-1, :3])
        if self.last is not None and t == self.last + 1:
            if not np.array_equal(self.endpoint, h[0]):
                raise ValueError("Unmatched history")
            self._settle(current)
        else:
            self.gram.fill(0)
            self.rhs.fill(0)
            self.mass.fill(0)
            self.weights.fill(0)
        x = design(h, p)
        scores = p[-1] + self.weights @ x.T
        self.last = t
        self.endpoint = h[-1].copy()
        self.pending = x, p[-1].copy(), current
        return int(scores[0].argmax()), int(scores[1].argmax())
