"""Local one-second motion prediction from completed lagged velocity windows."""

from __future__ import annotations
from collections import deque
import numpy as np
from .online_motion import probabilities
from .stereo_flight import AXES

HZ = 20
LAGS = np.array([0, 2, 5, 9, 14, 20])
WIDTH = len(LAGS) * 3
RIDGE = 0.12


class MotionProjection:
    """Learn a delay-coordinate map with a regularized, exponentially weighted fit.

    Each tick contributes a training pair only after a full second. Estimate
    reliability using forecasts issued before their outcomes were visible.
    """

    def __init__(self) -> None:
        self.gram = RIDGE * np.eye(WIDTH)
        self.cross = np.zeros((WIDTH, 3))
        self.pending: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self.previous: np.ndarray | None = None
        self.forecast = np.zeros(3)
        self.updates = 0
        self.error = 0.0
        self.energy = 0.0
        self.trust = 0.0

    def _step(self, h: np.ndarray) -> None:
        if len(self.pending) == HZ:
            key, pred = self.pending.popleft()
            y = h[-1]
            self.updates += 1
            decay = np.exp(-1 / (HZ * 12))
            self.gram *= decay
            self.gram += np.outer(key, key)
            self.gram.flat[:: WIDTH + 1] += RIDGE * (1 - decay)
            self.cross *= decay
            self.cross += np.outer(key, y)
            weight = np.exp(-1 / (HZ * 3))
            self.error = weight * self.error + (1 - weight) * float(np.sum((y - pred) ** 2))
            self.energy = weight * self.energy + (1 - weight) * float(y @ y)
        now = h[HZ - LAGS].ravel()
        self.forecast = now @ np.linalg.solve(self.gram, self.cross)
        self.pending.append((now, self.forecast.copy()))

    def predict(self, h: np.ndarray, prior: np.ndarray) -> np.ndarray:
        if (
            h.shape != (HZ + 1, 3)
            or not np.isfinite(h).all()
            or prior.shape != (7,)
            or not np.isfinite(prior).all()
            or (prior < 0).any()
            or not np.isclose(prior.sum(), 1)
        ):
            raise ValueError("Invalid history or probabilities")
        if self.previous is None:
            self._step(h)
        else:
            if not np.array_equal(self.previous[-1], h[0]):
                raise ValueError("Reset on motion discontinuity")
            full = np.concatenate([self.previous, h[1:]])
            for i in range(1, HZ + 1):
                self._step(full[i : i + HZ + 1])
        self.previous = h.copy()
        skill = 1 - self.error / max(self.energy, 1e-8)
        self.trust = float(
            np.clip((skill - 0.35) / 0.6, 0, 0.94)
            * min(1, self.energy / 0.12, self.updates / (4 * HZ))
        )
        scores = AXES @ self.forecast
        scores[0] = 0.25
        p = probabilities(scores / (0.055 + 0.25 * np.sqrt(self.error)))
        return np.asarray(self.trust * p + (1 - self.trust) * prior)


def project(history: np.ndarray, rows: list[dict]) -> list[dict]:
    model = MotionProjection()
    result = []
    for i, (h, r) in enumerate(zip(history, rows, strict=True)):
        p = model.predict(h[21:].astype(np.float64), np.asarray(r["probabilities"]))
        if model.updates != max(0, HZ * (i - 1) + 1):
            raise ValueError("Unexpected number of completed updates")
        result.append(
            dict(
                **{**r, "adaptive": int(p.argmax()), "probabilities": p.tolist()},
                baseline=r["adaptive"],
                trust=model.trust,
                forecast=model.forecast.tolist(),
                projection_updates=model.updates,
            )
        )
    return result
