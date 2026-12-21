"""Bounded per-flight adaptation from completed, overlapping motion histories."""

from __future__ import annotations

import numpy as np

from .stereo_flight import AXES

LAGS = np.array([0, 2, 5, 10, 15, 20])
WIDTH = len(LAGS) * 6 + 1
PRIOR = np.array([0.8, 0.1, 0.1])


def block(h: np.ndarray) -> np.ndarray:
    if h.shape != (42, 3) or not np.isfinite(h).all():
        raise ValueError("Expected aligned one-second orientation and velocity")
    return np.column_stack((h[21:], h[:21])).astype(np.float64)


def direction(v: np.ndarray) -> np.ndarray:
    scores = v @ AXES.T
    scores[..., 0] = np.nextafter(0.25, 0.0)
    return np.asarray(scores.argmax(axis=-1))


def encoding(h: np.ndarray) -> np.ndarray:
    v = h[:, :, :3]
    normal = h[:, :, 3:]
    ok = np.linalg.norm(normal, axis=-1) > 0.5
    acceleration = (normal - [0, 1, 0]) * ok[:, :, None] * 9.81
    features = np.concatenate((v, 0.22 * acceleration), axis=2)
    return np.column_stack([features.reshape(len(h), -1), np.ones(len(h))])


def probabilities(scores: np.ndarray) -> np.ndarray:
    v = np.exp(scores - scores.max())
    return np.asarray(v / v.sum())


class Stream:
    """predict() sees only the present second and the prior model's probabilities."""

    def __init__(self, rate: int):
        if rate not in (1, 20):
            raise ValueError("Unsupported sample rate")
        self.rate = rate
        self.previous: np.ndarray | None = None
        self.pending: np.ndarray | None = None
        self.experts: np.ndarray | None = None
        self.weights = PRIOR.copy()
        self.updates = 0
        self.keys = np.zeros((60 * rate, WIDTH))
        self.values = np.zeros((60 * rate, 3))
        self.gram = 2.0 * np.eye(WIDTH)
        self.cross = np.zeros((WIDTH, 3))

    def _update(self, x: np.ndarray, y: np.ndarray) -> None:
        # Equal mass per second at either sampling frequency, independent of scoring density.
        mass = 1.0 / self.rate
        decay = 0.99 ** (len(y) * mass)
        self.gram *= decay
        self.gram += mass * (x.T @ x) + 2.0 * (1.0 - decay) * np.eye(WIDTH)
        self.cross *= decay
        self.cross += mass * x.T @ y
        ids = (self.updates + np.arange(len(y))) % len(self.keys)
        self.keys[ids] = x
        self.values[ids] = y
        self.updates += len(y)

    def _learn(self, h: np.ndarray) -> None:
        if self.previous is None or self.experts is None or self.pending is None:
            return
        if not np.array_equal(h[0], self.previous[-1]):
            raise ValueError("Discontinuous observations")
        # The pending feature ending at t-1 has its label at t. Only now may it train.
        y = h[-len(self.pending) :, :3]
        self._update(self.pending, y)
        likelihood = self.experts[:, direction(y[-1])]
        posterior = probabilities(0.97 * np.log(self.weights) + np.log(likelihood.clip(min=1e-4)))
        self.weights = 0.97 * posterior + 0.03 * PRIOR

    def _neighbors(self, key: np.ndarray) -> np.ndarray:
        size = min(self.updates, len(self.keys))
        diff = np.arcsinh(self.keys[:size]) - np.arcsinh(key)
        distance = np.mean(diff * diff, axis=1)
        count = min(size, 2 * self.rate)
        nearest = np.argpartition(distance, count - 1)[:count]
        weight = probabilities(-distance[nearest] / 0.025)
        votes = np.bincount(direction(self.values[nearest]), weights=weight, minlength=7)
        return 0.95 * votes + 0.05 / 7

    def predict(self, h: np.ndarray, prior: np.ndarray) -> np.ndarray:
        if (
            h.shape != (21, 6)
            or prior.shape != (7,)
            or not np.isfinite(h).all()
            or not np.isfinite(prior).all()
            or (prior < 0).any()
            or not np.isclose(prior.sum(), 1.0)
        ):
            raise ValueError("Invalid live observation or prior")
        self._learn(h)
        if self.previous is None or self.rate == 1:
            self.pending = encoding(h[20 - LAGS][None])
        else:
            series = np.concatenate([self.previous, h[1:]])
            self.pending = encoding(series[np.arange(21, 41)[:, None] - LAGS])
        self.previous = h.copy()
        if self.updates == 0:
            self.experts = np.tile(prior, (3, 1))
            return prior.copy()
        key = self.pending[-1]
        forecast = key @ np.linalg.solve(self.gram, self.cross)
        projected = AXES @ forecast
        projected[0] = 0.25
        ridge = probabilities(projected / (0.12 + 0.09 * np.linalg.norm(forecast)))
        self.experts = np.stack([prior, ridge, self._neighbors(key)])
        return np.asarray(self.weights @ self.experts)
