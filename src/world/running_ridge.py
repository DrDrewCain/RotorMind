from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

WINDOWS = (300, 100, 30)
CAP = 300
RATIOS = (0.01, 1.0, 100.0)
WIDE_RATIOS = (0.01, 1.0, 100.0, 10000.0)
MISSES = 40
LAG = 8
CLOSED_VALUES = 33


@dataclass
class RidgeFit:
    mean: np.ndarray
    scale: np.ndarray
    level: float
    weights: np.ndarray
    chosen: int


@dataclass
class RidgeBank:
    inputs: list[np.ndarray] = field(default_factory=list)
    targets: list[float] = field(default_factory=list)
    fits: list[RidgeFit | None] = field(default_factory=lambda: [None for _ in WINDOWS])
    misses: list[list[float]] = field(default_factory=lambda: [[] for _ in WINDOWS])
    groups: list[int] = field(default_factory=list)


def create_bank() -> RidgeBank:
    return RidgeBank()


def standard(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    found: np.ndarray = np.where(scale > 0, (x - mean) / np.where(scale > 0, scale, 1.0), 0.0)
    return found


def grouped_error(block: Callable[[np.ndarray], np.ndarray], residual: np.ndarray, groups: np.ndarray) -> float:
    errors = np.empty_like(residual)
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        errors[members] = np.linalg.solve(block(members), residual[members])
    return float(np.mean(errors ** 2))


def dual_solutions(rows: np.ndarray, centred: np.ndarray, deltas: list[float], groups: np.ndarray | None = None) -> list[tuple[np.ndarray, float]]:
    values, vectors = np.linalg.eigh(rows @ rows.T)
    projected = vectors.T @ centred
    found = []
    for delta in deltas:
        alpha = vectors @ (projected / (values + delta))
        if groups is None:
            diagonal = (vectors ** 2) @ (1 / (values + delta))
            found.append((rows.T @ alpha, float(np.mean((alpha / diagonal) ** 2))))
            continue
        shrink = delta / (values + delta)
        found.append((rows.T @ alpha, grouped_error(lambda m: (vectors[m] * shrink) @ vectors[m].T - 1 / len(rows), delta * alpha, groups)))
    return found


def primal_solutions(rows: np.ndarray, centred: np.ndarray, deltas: list[float], groups: np.ndarray | None = None) -> list[tuple[np.ndarray, float]]:
    values, vectors = np.linalg.eigh(rows.T @ rows)
    turned = rows @ vectors
    projected = turned.T @ centred
    found = []
    for delta in deltas:
        weights = vectors @ (projected / (values + delta))
        if groups is None:
            leverage = (turned ** 2) @ (1 / (values + delta))
            found.append((weights, float(np.mean(((centred - rows @ weights) / (1 - leverage)) ** 2))))
            continue
        inverse = 1 / (values + delta)
        found.append((weights, grouped_error(lambda m: np.eye(len(m)) - (turned[m] * inverse) @ turned[m].T - 1 / len(rows), centred - rows @ weights, groups)))
    return found


def fit_window(inputs: np.ndarray, targets: np.ndarray, ratios: tuple[float, ...] = RATIOS, groups: np.ndarray | None = None) -> RidgeFit | None:
    if not len(inputs):
        return None
    constant = np.all(inputs == inputs[0], axis=0)
    average = inputs.mean(axis=0)
    mean = np.where(constant, inputs[0], average)
    scale = np.where(constant, 0.0, np.sqrt(((inputs - average) ** 2).mean(axis=0)))
    rows = standard(inputs, mean, scale)
    level = float(targets.mean())
    varying = max(int((scale > 0).sum()), 1)
    solve = dual_solutions if rows.shape[0] <= rows.shape[1] else primal_solutions
    single = groups is not None and len(np.unique(groups)) < 2
    found = solve(rows, targets - level, [ratio * varying for ratio in ratios], None if single else groups)
    chosen = len(found) - 1 if single else min(range(len(found)), key=lambda k: (found[k][1], k))
    return RidgeFit(mean=mean, scale=scale, level=level, weights=found[chosen][0], chosen=chosen)


def predict_fit(fit: RidgeFit, x: np.ndarray) -> np.ndarray:
    found: np.ndarray = fit.level + standard(x, fit.mean, fit.scale) @ fit.weights
    return found


def combined(misses: list[list[float]], each: list[np.ndarray | None]) -> np.ndarray:
    errors = [float(np.mean(np.square(m))) if m else np.inf for m in misses]
    known = all(np.isfinite(errors))
    weights = [1 / max(e, 1e-12) if known else 1.0 for e in errors]
    present = [(w, p) for w, p in zip(weights, each, strict=True) if p is not None]
    total = np.zeros_like(present[0][1])
    for weight, forecast in present:
        total = total + weight * forecast
    found: np.ndarray = total / sum(w for w, _ in present)
    return found


def predict_bank(bank: RidgeBank, x: np.ndarray) -> np.ndarray | None:
    if not bank.inputs:
        return None
    return combined(bank.misses, [predict_fit(fit, x) if fit is not None else None for fit in bank.fits])


def remember(bank: RidgeBank, each: list[np.ndarray | None], ys: np.ndarray) -> None:
    for kept, found in zip(bank.misses, each, strict=True):
        if found is None:
            continue
        kept.extend((found - ys).tolist())
        del kept[: max(len(kept) - MISSES, 0)]


def learn_lessons(bank: RidgeBank, xs: np.ndarray, ys: np.ndarray, groups: np.ndarray | None = None, ratios: tuple[float, ...] = RATIOS) -> None:
    remember(bank, [predict_fit(fit, xs) if fit is not None else None for fit in bank.fits], ys)
    bank.inputs.extend(np.asarray(xs, dtype=np.float64))
    bank.targets.extend(float(y) for y in ys)
    if groups is not None:
        bank.groups.extend(int(g) for g in groups)
        del bank.groups[: max(len(bank.groups) - CAP, 0)]
    del bank.inputs[: max(len(bank.inputs) - CAP, 0)]
    del bank.targets[: max(len(bank.targets) - CAP, 0)]
    inputs, targets = np.stack(bank.inputs), np.array(bank.targets)
    kept = np.array(bank.groups) if groups is not None else None
    bank.fits = [fit_window(inputs[-window:], targets[-window:], ratios, None if kept is None else kept[-window:]) for window in WINDOWS]


def count_switches(closed: np.ndarray, signal: np.ndarray) -> np.ndarray:
    found: np.ndarray = np.eye(2 * CLOSED_VALUES)[np.where(signal, CLOSED_VALUES, 0) + np.clip(np.rint(closed), 0, CLOSED_VALUES - 1).astype(np.int64)]
    return found


def ridge_forecasts(features: Callable[[int], np.ndarray], asked: np.ndarray, truths: np.ndarray, first: int, lag: int = LAG) -> np.ndarray:
    out = np.full(asked.shape, np.nan)
    bank = create_bank()
    for second in range(first, asked.shape[0]):
        joining = second - lag
        if joining >= first and asked[joining].any():
            machines = np.nonzero(asked[joining])[0]
            learn_lessons(bank, features(joining)[machines], truths[joining, machines])
        if not asked[second].any():
            continue
        machines = np.nonzero(asked[second])[0]
        found = predict_bank(bank, features(second)[machines])
        if found is not None:
            out[second, machines] = np.clip(found, 0.0, 1.0)
    return out
