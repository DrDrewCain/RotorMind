from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WORTH_MARGIN = 0.01
CANDIDATES = ("A", "B", "C")


def brier_parts(forecast: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    both = np.isfinite(forecast) & np.isfinite(labels)
    errors = np.where(both, (np.nan_to_num(forecast) - np.nan_to_num(labels)) ** 2, 0.0)
    sums: np.ndarray = errors.sum(axis=(2, 3))
    counts: np.ndarray = both.sum(axis=(2, 3))
    return sums, counts


def pooled(sums: np.ndarray, counts: np.ndarray, hours: tuple[int, ...]) -> np.ndarray:
    found: np.ndarray = sums[list(hours)].sum(axis=0) / counts[list(hours)].sum(axis=0)
    return found


def worth_using(candidate: float, simple: dict[str, float]) -> bool:
    return candidate <= min(simple.values()) + WORTH_MARGIN


def falls_still(gaps: np.ndarray, draws: int, seed: int) -> tuple[float, float, float]:
    hours = np.arange(len(gaps)) - (len(gaps) - 1) / 2
    slopes = (hours[:, None] * gaps).sum(axis=0) / (hours ** 2).sum()
    random = np.random.default_rng(seed)
    means = slopes[random.integers(0, len(slopes), (draws, len(slopes)))].mean(axis=1)
    return float(slopes.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


@dataclass(frozen=True)
class Scored:
    by_hour: list[list[float]]
    cities: list[float]
    mean: float


@dataclass(frozen=True)
class ScoreTable:
    versions: dict[str, dict[str, Scored]]
    choice: str


def scored_of(forecast: np.ndarray, labels: np.ndarray, hours: tuple[int, ...]) -> Scored:
    sums, counts = brier_parts(forecast, labels)
    cities = pooled(sums, counts, hours)
    by_hour = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return Scored(by_hour=by_hour.tolist(), cities=cities.tolist(), mean=float(cities.mean()))


def score_table(forecasts: dict[str, dict[str, np.ndarray]], labels: np.ndarray, hours: tuple[int, ...]) -> ScoreTable:
    versions = {version: {name: scored_of(f, labels[: len(f)], hours) for name, f in kept.items()} for version, kept in forecasts.items()}
    candidates = [v for v in CANDIDATES if v in versions]
    return ScoreTable(versions=versions, choice=min(candidates, key=lambda v: (versions[v]["latent/ridge"].mean, v)))
