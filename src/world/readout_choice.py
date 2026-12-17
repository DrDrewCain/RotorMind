from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.world.live_tuning import MOVING_STAGES
from src.world.running_ridge import WIDE_RATIOS, WINDOWS, RidgeBank, RidgeFit, create_bank, fit_window, learn_lessons, predict_bank, predict_fit

FOLDS = 5
EVERY = 600
REFIT_MOMENTS = 3000


def asked_labels(labels: np.ndarray, valid: np.ndarray, stage: np.ndarray) -> np.ndarray:
    found: np.ndarray = np.where(valid & np.isin(stage, MOVING_STAGES), labels, np.nan)
    return found


def wait_ids(asked: np.ndarray, hour: int) -> np.ndarray:
    seconds, machines = asked.shape
    starts = asked & ~np.vstack([np.zeros((1, machines), dtype=bool), asked[:-1]])
    runs = np.cumsum(starts, axis=0)
    ids = (hour * machines + np.arange(machines)[None, :]) * (seconds + 1) + runs
    found: np.ndarray = np.where(asked, ids, -1).astype(np.int64)
    return found


def time_folds(times: np.ndarray, waits: np.ndarray, count: int = FOLDS) -> np.ndarray:
    names, inverse = np.unique(waits, return_inverse=True)
    firsts, lasts = np.full(len(names), np.inf), np.full(len(names), -np.inf)
    np.minimum.at(firsts, inverse, times.astype(np.float64))
    np.maximum.at(lasts, inverse, times.astype(np.float64))
    order = np.argsort(firsts, kind="stable")
    reach = np.maximum.accumulate(lasts[order])
    together = np.cumsum(np.concatenate([[True], firsts[order][1:] > reach[:-1]])) - 1
    sizes = np.bincount(together, weights=np.bincount(inverse, minlength=len(names))[order]).astype(np.int64)
    before = np.cumsum(sizes) - sizes
    fold_of = np.empty(len(names), dtype=np.int64)
    fold_of[order] = np.minimum(before * count // len(waits), count - 1)[together]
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
    flat: dict[str, int] = field(default_factory=dict)
    forecasts: dict[str, list[np.ndarray]] = field(default_factory=dict)


def create_choice(kinds: tuple[str, ...] = KINDS, seed: int = 0, context: int = 32, every: int = EVERY, cap: int = REFIT_MOMENTS) -> ChoiceLife:
    life = ChoiceLife(kinds=kinds, seed=seed, context=context, every=every, cap=cap)
    life.banks = {kind: create_bank() for kind in kinds}
    life.fits = {kind: None for kind in kinds}
    life.picks = {f"{variant}/{kind}": np.zeros(len(WIDE_RATIOS), dtype=np.int64) for variant in ("waits", "refit") for kind in kinds}
    life.flat = {name: 0 for name in life.picks}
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
        for window, fit in zip(WINDOWS, bank.fits, strict=True):
            if fit is not None:
                counted(life, f"waits/{kind}", np.array(bank.targets[-window:]), fit)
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


def counted(life: ChoiceLife, name: str, targets: np.ndarray, fit: RidgeFit) -> None:
    if targets.min() == targets.max():
        life.flat[name] += 1
        return
    life.picks[name][fit.chosen] += 1


def refitted(life: ChoiceLife, now: int) -> tuple[np.ndarray, dict[str, RidgeFit | None]]:
    rows = drawn_moments(life, now)
    if not len(rows):
        return np.zeros(0), {kind: None for kind in life.kinds}
    rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
    labels = np.array([life.labels[h][s, m] for h, s, m in rows.tolist()])
    waits = np.array([life.waits[h][s, m] for h, s, m in rows.tolist()])
    folds = time_folds(np.array(life.offsets)[rows[:, 0]] + rows[:, 1], waits)
    return labels, {kind: fit_window(gathered(life, rows, kind), labels, WIDE_RATIOS, folds) for kind in life.kinds}


def refit(life: ChoiceLife, now: int) -> None:
    labels, fits = refitted(life, now)
    for kind, fit in fits.items():
        life.fits[kind] = fit
        if fit is not None:
            counted(life, f"refit/{kind}", labels, fit)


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


def key_of(name: str) -> str:
    return name.replace("/", "-")


def save_choice(life: ChoiceLife, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"joined": np.concatenate(life.joined) if life.joined else np.zeros((0, 3), dtype=np.int64)}
    arrays.update({f"forecast-{key_of(name)}-{h}": kept[h] for name, kept in life.forecasts.items() for h in range(len(kept))})
    arrays.update({f"picks-{key_of(name)}": counts for name, counts in life.picks.items()})
    for kind, bank in life.banks.items():
        arrays.update({f"inputs-{kind}": np.stack(bank.inputs) if bank.inputs else np.zeros((0, 0)), f"targets-{kind}": np.array(bank.targets),
                       f"groups-{kind}": np.array(bank.groups, dtype=np.int64)})
    np.savez(folder / "arrays.npz", **arrays)
    numbers = {"kinds": list(life.kinds), "seed": life.seed, "context": life.context, "every": life.every, "cap": life.cap, "total": life.total,
               "count": life.count, "flat": life.flat, "hours": len(life.frames), "misses": {kind: bank.misses for kind, bank in life.banks.items()}}
    (folder / "numbers.json").write_text(json.dumps(numbers))


def last_refit(life: ChoiceLife) -> int:
    end = life.offsets[-1] + len(life.frames[-1]) - 1
    return end - end % life.every


def load_choice(folder: Path, hours: list[tuple[np.ndarray, np.ndarray]]) -> ChoiceLife:
    numbers = json.loads((folder / "numbers.json").read_text())
    if numbers["hours"] != len(hours):
        raise ValueError(f"state holds {numbers['hours']} hours, {len(hours)} given")
    life = create_choice(tuple(numbers["kinds"]), numbers["seed"], numbers["context"], numbers["every"], numbers["cap"])
    for frames, labels in hours:
        add_hour(life, frames, labels)
    with np.load(folder / "arrays.npz") as arrays:
        life.joined = [arrays["joined"]] if len(arrays["joined"]) else []
        life.forecasts = {name: [arrays[f"forecast-{key_of(name)}-{h}"] for h in range(len(hours))] for name in life.forecasts}
        life.picks = {name: arrays[f"picks-{key_of(name)}"] for name in life.picks}
        for kind, bank in life.banks.items():
            bank.inputs, bank.targets = list(arrays[f"inputs-{kind}"]), arrays[f"targets-{kind}"].tolist()
            bank.groups, bank.misses = arrays[f"groups-{kind}"].tolist(), numbers["misses"][kind]
    life.total, life.count, life.flat = numbers["total"], numbers["count"], numbers["flat"]
    for bank in life.banks.values():
        if bank.inputs:
            inputs, targets, groups = np.stack(bank.inputs), np.array(bank.targets), np.array(bank.groups)
            bank.fits = [fit_window(inputs[-w:], targets[-w:], WIDE_RATIOS, groups[-w:]) for w in WINDOWS]
    if hours:
        life.fits = refitted(life, last_refit(life))[1]
    return life
