"""Causal model averaging with one outstanding forecast per uninterrupted flight."""

from __future__ import annotations
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .cycle_memory import Cycle, direction

SPEC = Path(__file__).resolve().parents[1] / "configs/replay/forecast-pool.json"
POLICY = json.loads(SPEC.read_bytes())
PRIOR = np.array(POLICY["prior"], dtype=float)


class Output(NamedTuple):
    static: np.ndarray
    dynamic: np.ndarray
    weights: np.ndarray
    votes: np.ndarray


class Pool:
    def __init__(self) -> None:
        self.memory = Cycle(True)
        self.counts = np.zeros((7, 7))
        self.evidence = np.zeros(4)
        self.pending: tuple[int, np.ndarray] | None = None

    def issue(self, h: np.ndarray, locked: np.ndarray, online: np.ndarray) -> Output:
        for p in (locked, online):
            if p.shape != (7,) or (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-6, rtol=0):
                raise ValueError("Expected seven class probabilities")
        match = self.memory.issue(h, int(locked.argmax()), int(online.argmax())).match
        current = direction(h[-1])
        if self.pending is not None:
            prev, forecasts = self.pending
            self.counts[prev, current] += 1
            mass = np.maximum(forecasts[:, current], POLICY["min_likelihood"])
            self.evidence = POLICY["decay"] * self.evidence + POLICY["rate"] * np.log(mass)
        cycle = locked.copy()
        if match is not None:
            cycle *= 1 - POLICY["cycle_mass"]
            cycle[match.direction] += POLICY["cycle_mass"]
        transitions = self.counts[current] + POLICY["pseudo_count"] * locked
        experts = np.stack([locked, online, cycle, transitions / transitions.sum()])
        experts /= experts.sum(axis=1, keepdims=True)
        self.pending = current, experts
        w = PRIOR * np.exp(self.evidence - self.evidence.max())
        w /= w.sum()
        return Output(PRIOR @ experts, w @ experts, w, experts.argmax(1))


def replay(h: np.ndarray, fixed: np.ndarray, online: np.ndarray, flights: list[str]) -> Output:
    states: set[str] = set()
    last = None
    rows = []
    for history, p, q, key in zip(h, fixed, online, flights, strict=True):
        if not key or (key != last and key in states):
            raise ValueError("Missing or interrupted segment")
        if key != last:
            pool = Pool()
            states.add(key)
            last = key
        rows.append(pool.issue(history, p, q))
    if not rows:
        raise ValueError("Empty stream")
    return Output(*(np.stack(x) for x in zip(*rows, strict=True)))
