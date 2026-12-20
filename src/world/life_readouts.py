from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .live_learner import adam_flat, flat_size, mlp, start_weights
from .readout_choice import time_folds
from .running_ridge import WIDE_RATIOS, RidgeFit, fit_window, predict_fit

LEARNERS = ("latent", "now", "window", "pca")
CLOSED_CAP = 32
NET_SEED = 9000


@dataclass
class Readouts:
    learners: tuple[str, ...]
    fits: dict[str, list[RidgeFit | None]]
    picks: dict[str, np.ndarray]
    flat: dict[str, int]
    pca: list[tuple[torch.Tensor, torch.Tensor] | None]
    nets: dict[str, dict[str, torch.Tensor]]
    momentum: dict[str, torch.Tensor]
    velocity: dict[str, torch.Tensor]
    steps: np.ndarray
    plain: np.ndarray
    table: np.ndarray | None
    forecasts: dict[str, list[np.ndarray]]


def forecast_names(learners: tuple[str, ...], table: bool) -> list[str]:
    return [f"{learner}/{readout}" for learner in learners for readout in ("ridge", "net")] + ["plain"] + (["table"] if table else [])


def net_weights(sizes: list[int], seeds: list[int], learner: str, dtype: torch.dtype, device: torch.device) -> dict[str, torch.Tensor]:
    each = [start_weights(sizes, NET_SEED + seed * 16 + LEARNERS.index(learner)) for seed in seeds]
    return {f"{k // 2}.{'wb'[k % 2]}": torch.stack([w[k] for w in each]).to(dtype=dtype, device=device).requires_grad_(True) for k in range(len(each[0]))}


def create_readouts(learners: tuple[str, ...], sizes: dict[str, int], seeds: list[int], machines: int, seconds: int, hidden: int, table: bool,
                    dtype: torch.dtype, device: torch.device) -> Readouts:
    starts = len(seeds)
    nets = {learner: net_weights([sizes[learner], hidden, 1], seeds, learner, dtype, device) for learner in learners}
    return Readouts(learners=learners, fits={learner: [None] * starts for learner in learners},
                    picks={learner: np.zeros(len(WIDE_RATIOS), dtype=np.int64) for learner in learners}, flat={learner: 0 for learner in learners},
                    pca=[None] * starts, nets=nets, momentum={k: torch.zeros((starts, flat_size(v)), dtype=dtype, device=device) for k, v in nets.items()},
                    velocity={k: torch.zeros((starts, flat_size(v)), dtype=dtype, device=device) for k, v in nets.items()},
                    steps=np.zeros(starts, dtype=np.int64), plain=np.zeros((starts, 2)),
                    table=np.zeros((starts, 2, 2, CLOSED_CAP + 1)) if table else None,
                    forecasts={name: [np.full((starts, seconds, machines), np.nan, dtype=np.float32)] for name in forecast_names(learners, table)})


def labelled(labels: np.ndarray) -> np.ndarray:
    rows, machines = np.nonzero(np.isfinite(labels))
    found: np.ndarray = np.stack([rows, machines], axis=1).astype(np.int64)
    return found


def refit_moments(labels: np.ndarray, cap: int, random: np.random.Generator) -> np.ndarray:
    found = labelled(labels)
    if len(found) <= cap:
        return found
    picked: np.ndarray = found[np.sort(random.choice(len(found), size=cap, replace=False))]
    return picked


def net_moments(labels: np.ndarray, count: int, randoms: list[np.random.Generator]) -> np.ndarray | None:
    each = [labelled(labels[start]) for start in range(labels.shape[0])]
    if any(not len(found) for found in each):
        return None
    picked: np.ndarray = np.stack([found[random.integers(0, len(found), count)] for found, random in zip(each, randoms, strict=True)])
    return picked


def pool_times(pieces: list[tuple[int, int, int, int]], seconds: int) -> np.ndarray:
    found: np.ndarray = np.concatenate([hour * seconds + first + np.arange(length) for hour, first, length, _ in pieces]).astype(np.int64)
    return found


def ridge_fit(readouts: Readouts, learner: str, features: np.ndarray, labels: np.ndarray, times: np.ndarray, waits: np.ndarray) -> RidgeFit | None:
    fit = fit_window(features, labels, WIDE_RATIOS, time_folds(times, waits))
    if fit is None:
        return None
    if labels.min() == labels.max():
        readouts.flat[learner] += 1
    else:
        readouts.picks[learner][fit.chosen] += 1
    return fit


def ridge_forecast(readouts: Readouts, learner: str, start: int, features: np.ndarray) -> np.ndarray:
    fit = readouts.fits[learner][start]
    if fit is None:
        return np.full(len(features), plain_now(readouts)[start])
    found: np.ndarray = np.clip(predict_fit(fit, features), 0.0, 1.0)
    return found


def pca_of(windows: np.ndarray, count: int, random: np.random.Generator, rounds: int = 4) -> tuple[np.ndarray, np.ndarray]:
    mean = windows.mean(axis=0)
    centred = windows - mean
    width = min(count + 32, *centred.shape)
    basis = np.linalg.qr(centred @ random.normal(size=(centred.shape[1], width)))[0]
    for _ in range(rounds):
        basis = np.linalg.qr(centred @ (centred.T @ basis))[0]
    vectors = np.linalg.svd(basis.T @ centred, full_matrices=False)[2]
    directions: np.ndarray = vectors[:count].T
    if directions.shape[1] < count:
        directions = np.concatenate([directions, np.zeros((directions.shape[0], count - directions.shape[1]))], axis=1)
    return mean, directions


def net_output(net: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    layers = [(net[f"{k}.w"], net[f"{k}.b"]) for k in range(len(net) // 2)]
    found: torch.Tensor = torch.sigmoid(mlp(layers, x)).squeeze(-1)
    return found


def net_learn(readouts: Readouts, learner: str, x: torch.Tensor, y: torch.Tensor, rate: float) -> None:
    net = readouts.nets[learner]
    for value in net.values():
        value.grad = None
    ((net_output(net, x) - y) ** 2).mean(dim=1).sum().backward()
    rates = torch.full((x.shape[0],), rate, dtype=x.dtype, device=x.device)
    adam_flat(net, readouts.momentum[learner], readouts.velocity[learner], rates, readouts.steps)


def plain_now(readouts: Readouts) -> np.ndarray:
    found: np.ndarray = np.where(readouts.plain[:, 1] > 0, readouts.plain[:, 0] / np.maximum(readouts.plain[:, 1], 1), 0.5)
    return found


def table_now(readouts: Readouts, signal: np.ndarray, closed: np.ndarray) -> np.ndarray:
    if readouts.table is None:
        raise ValueError("this life keeps no table")
    sums, nums = readouts.table[:, 0], readouts.table[:, 1]
    totals = nums.sum(axis=(1, 2))
    rate = np.where(totals > 0, sums.sum(axis=(1, 2)) / np.maximum(totals, 1), 0.5)
    starts = np.arange(len(signal))[:, None]
    keys = signal.astype(np.int64), np.minimum(closed, CLOSED_CAP).astype(np.int64)
    found: np.ndarray = (sums[starts, keys[0], keys[1]] + rate[:, None]) / (nums[starts, keys[0], keys[1]] + 1.0)
    return found


def join_simple(readouts: Readouts, labels: np.ndarray, signal: np.ndarray, closed: np.ndarray) -> None:
    asked = np.isfinite(labels)
    readouts.plain[:, 0] += np.where(asked, labels, 0.0).sum(axis=1)
    readouts.plain[:, 1] += asked.sum(axis=1)
    if readouts.table is None:
        return
    starts, machines = np.nonzero(asked)
    keys = signal[starts, machines].astype(np.int64), np.minimum(closed[starts, machines], CLOSED_CAP).astype(np.int64)
    np.add.at(readouts.table[:, 0], (starts, keys[0], keys[1]), labels[starts, machines])
    np.add.at(readouts.table[:, 1], (starts, keys[0], keys[1]), 1.0)
