from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.world.running_ridge import WIDE_RATIOS, RidgeBank, RidgeFit, create_bank, fit_window, learn_lessons, predict_bank, predict_fit

FOLDS = 5
EVERY = 600
REFIT_MOMENTS = 3000


def wait_ids(asked: np.ndarray, hour: int) -> np.ndarray:
    seconds, machines = asked.shape
    starts = asked & ~np.vstack([np.zeros((1, machines), dtype=bool), asked[:-1]])
    runs = np.cumsum(starts, axis=0)
    ids = (hour * machines + np.arange(machines)[None, :]) * (seconds + 1) + runs
    found: np.ndarray = np.where(asked, ids, -1).astype(np.int64)
    return found


def time_folds(times: np.ndarray, waits: np.ndarray, count: int = FOLDS) -> np.ndarray:
    names, inverse = np.unique(waits, return_inverse=True)
    firsts = np.full(len(names), np.inf)
    np.minimum.at(firsts, inverse, times.astype(np.float64))
    sizes = np.bincount(inverse, minlength=len(names))
    order = np.argsort(firsts, kind="stable")
    before = np.cumsum(sizes[order]) - sizes[order]
    fold_of = np.empty(len(names), dtype=np.int64)
    fold_of[order] = np.minimum(before * count // len(waits), count - 1)
    found: np.ndarray = fold_of[inverse]
    return found


LAG = 8
KINDS = ("now", "window")
NAMES = ("plain", "waits/now", "waits/window", "refit/now", "refit/window")


@dataclass
class ChoiceLife:
    kinds: tuple[str, ...]
    seed: int
    context: int
    every: int
    cap: int
    frames: list[np.ndarray] = field(default_factory=list)
    labels: list[np.ndarray] = field(default_factory=list)
    waits: list[np.ndarray] = field(default_factory=list)
    offsets: list[int] = field(default_factory=list)
    total: float = 0.0
    count: int = 0
    joined: list[np.ndarray] = field(default_factory=list)
    banks: dict[str, RidgeBank] = field(default_factory=dict)
    fits: dict[str, RidgeFit | None] = field(default_factory=dict)
    picks: dict[str, np.ndarray] = field(default_factory=dict)
    forecasts: dict[str, list[np.ndarray]] = field(default_factory=dict)


def create_choice(kinds: tuple[str, ...] = KINDS, seed: int = 0, context: int = 32, every: int = EVERY, cap: int = REFIT_MOMENTS) -> ChoiceLife:
    life = ChoiceLife(kinds=kinds, seed=seed, context=context, every=every, cap=cap)
    life.banks = {kind: create_bank() for kind in kinds}
    life.fits = {kind: None for kind in kinds}
    life.picks = {f"{variant}/{kind}": np.zeros(len(WIDE_RATIOS), dtype=np.int64) for variant in ("waits", "refit") for kind in kinds}
    life.forecasts = {name: [] for name in ["plain", *[f"{v}/{k}" for v in ("waits", "refit") for k in kinds]]}
    return life


def add_hour(life: ChoiceLife, frames: np.ndarray, labels: np.ndarray) -> None:
    asked = np.isfinite(labels) & (np.arange(len(labels))[:, None] >= life.context - 1)
    life.offsets.append(life.offsets[-1] + len(life.frames[-1]) if life.frames else 0)
    life.frames.append(frames.astype(np.float16).astype(np.float64))
    life.labels.append(np.where(asked, labels, np.nan))
    life.waits.append(wait_ids(asked, len(life.frames) - 1))
    for name in life.forecasts:
        life.forecasts[name].append(np.full(labels.shape, np.nan))


def inputs_of(life: ChoiceLife, hour: int, seconds: np.ndarray, machines: np.ndarray, kind: str) -> np.ndarray:
    frames = life.frames[hour]
    if kind == "now":
        found: np.ndarray = frames[seconds, machines]
        return found
    steps = seconds[:, None] + np.arange(1 - life.context, 1)[None, :]
    window: np.ndarray = frames[steps, machines[:, None]].reshape(len(seconds), -1)
    return window


def plain_now(life: ChoiceLife) -> float:
    return life.total / life.count if life.count else 0.5


def join(life: ChoiceLife, hour: int, second: int) -> None:
    moment = second - LAG
    if moment < 0:
        return
    machines = np.flatnonzero(np.isfinite(life.labels[hour][moment]))
    if not len(machines):
        return
    seconds, labels = np.full(len(machines), moment), life.labels[hour][moment, machines]
    for kind, bank in life.banks.items():
        learn_lessons(bank, inputs_of(life, hour, seconds, machines, kind), labels, life.waits[hour][moment, machines], WIDE_RATIOS)
        for fit in bank.fits:
            if fit is not None:
                life.picks[f"waits/{kind}"][fit.chosen] += 1
    life.joined.append(np.stack([np.full(len(machines), hour), seconds, machines], axis=1))
    life.total += float(labels.sum())
    life.count += len(machines)


def drawn_moments(life: ChoiceLife, now: int) -> np.ndarray:
    if not life.joined:
        return np.zeros((0, 3), dtype=np.int64)
    every: np.ndarray = np.concatenate(life.joined)
    rows: np.ndarray = every[np.array(life.offsets)[every[:, 0]] + every[:, 1] + LAG <= now]
    if len(rows) <= life.cap:
        return rows
    random = np.random.default_rng([life.seed, now])
    found: np.ndarray = rows[np.sort(random.choice(len(rows), size=life.cap, replace=False))]
    return found


def gathered(life: ChoiceLife, rows: np.ndarray, kind: str) -> np.ndarray:
    found: np.ndarray = np.concatenate([inputs_of(life, h, rows[rows[:, 0] == h, 1], rows[rows[:, 0] == h, 2], kind) for h in np.unique(rows[:, 0])])
    return found


def refit(life: ChoiceLife, now: int) -> None:
    rows = drawn_moments(life, now)
    if not len(rows):
        return
    rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
    labels = np.array([life.labels[h][s, m] for h, s, m in rows.tolist()])
    waits = np.array([life.waits[h][s, m] for h, s, m in rows.tolist()])
    folds = time_folds(np.array(life.offsets)[rows[:, 0]] + rows[:, 1], waits)
    for kind in life.kinds:
        fit = fit_window(gathered(life, rows, kind), labels, WIDE_RATIOS, folds)
        life.fits[kind] = fit
        if fit is not None:
            life.picks[f"refit/{kind}"][fit.chosen] += 1


def forecast(life: ChoiceLife, hour: int, second: int) -> None:
    machines = np.flatnonzero(np.isfinite(life.labels[hour][second]))
    if not len(machines):
        return
    plain = plain_now(life)
    life.forecasts["plain"][hour][second, machines] = plain
    for kind in life.kinds:
        xs = inputs_of(life, hour, np.full(len(machines), second), machines, kind)
        banked = predict_bank(life.banks[kind], xs)
        fit = life.fits[kind]
        life.forecasts[f"waits/{kind}"][hour][second, machines] = plain if banked is None else np.clip(banked, 0.0, 1.0)
        life.forecasts[f"refit/{kind}"][hour][second, machines] = plain if fit is None else np.clip(predict_fit(fit, xs), 0.0, 1.0)


def run_hour(life: ChoiceLife, frames: np.ndarray, labels: np.ndarray) -> None:
    add_hour(life, frames, labels)
    hour = len(life.frames) - 1
    for second in range(len(labels)):
        join(life, hour, second)
        now = life.offsets[hour] + second
        if now % life.every == 0:
            refit(life, now)
        forecast(life, hour, second)


def city_scores(life: ChoiceLife, hours: tuple[int, ...]) -> dict[str, float]:
    found = {}
    for name, kept in life.forecasts.items():
        errors = [(kept[h] - life.labels[h])[np.isfinite(kept[h])] ** 2 for h in hours]
        found[name] = float(np.concatenate(errors).mean())
    return found


@dataclass(frozen=True)
class Choice:
    means: dict[str, float]
    overall: dict[str, float]
    choice: str
    proceed: bool


def chosen_readout(cities: list[dict[str, float]]) -> Choice:
    means = {name: float(np.mean([c[name] for c in cities])) for name in cities[0]}
    overall = {variant: float(np.mean([means[f"{variant}/{kind}"] for kind in KINDS])) for variant in ("waits", "refit")}
    choice = min(overall, key=lambda v: (overall[v], v))
    proceed = any(means[f"{variant}/now"] <= means["plain"] for variant in overall)
    return Choice(means=means, overall=overall, choice=choice, proceed=proceed)
