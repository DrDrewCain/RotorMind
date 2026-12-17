from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .jepa import unit_directions
from .live_learner import DIRECTION_SEED, adam_flat, flat_size, inputs_at, layers, mlp, sigreg_each, start_weights
from .live_streams import running_scale
from .readouts import AHEAD, HORIZONS
from .readout_choice import wait_ids
from .life_readouts import (Readouts, create_readouts, forecast_names, join_simple, net_learn, net_moments, net_output, pca_of, plain_now, pool_times,
                            refit_moments, ridge_fit, ridge_forecast, table_now)
from .running_ridge import LAG, RidgeFit

LIFE_PARTS = ("encoder", "predictor", "decoder")
HEALTH_SEED = 7
Health = dict[str, int | list[float]]


@dataclass(frozen=True)
class LifeConfig:
    context: int = 32
    frame: int = 96
    width: int = 256
    latent: int = 128
    batch: int = 32
    directions: int = 256
    seconds: int = 3600
    full_hours: int = 6
    pieces: int = 5
    piece: int = 120
    health_every: int = 300
    health_sample: int = 512
    weight: float = 0.5
    mixed: bool = True
    spread_sample: int = 0
    decode: float = 0.0
    decode_future: bool = False
    frozen: bool = False
    learners: tuple[str, ...] = ("latent",)
    every: int = 600
    cap: int = 3000
    hidden: int = 64
    net_batch: int = 32
    net_rate: float = 3e-4
    pca: int = 128
    table: bool = False


VERSIONS = {"A": LifeConfig(decode=0.5, decode_future=True)}
VERSIONS["B"] = replace(VERSIONS["A"], weight=0.1, mixed=False, spread_sample=512, decode=0.0, decode_future=False)
VERSIONS["C"] = replace(VERSIONS["B"], decode=0.5)


@dataclass(frozen=True)
class Hour:
    frames: np.ndarray
    pace: np.ndarray
    labels: np.ndarray
    signal: np.ndarray | None = None
    closed: np.ndarray | None = None


@dataclass
class Pool:
    frames: torch.Tensor
    pace: torch.Tensor
    labels: np.ndarray
    waits: np.ndarray
    pieces: list[tuple[int, int, int, int]]
    compute: torch.dtype


@dataclass
class Life:
    config: LifeConfig
    seeds: list[int]
    rates: torch.Tensor
    params: dict[str, torch.Tensor]
    momentum: torch.Tensor
    velocity: torch.Tensor
    steps: np.ndarray
    total: np.ndarray
    squares: np.ndarray
    seen: int
    hour: int
    second: int
    pool: Pool
    readouts: Readouts
    health: list[Health]
    health_moments: np.ndarray
    health_windows: torch.Tensor


@dataclass(frozen=True)
class LossParts:
    total: torch.Tensor
    prediction: torch.Tensor
    sigreg: torch.Tensor
    decode: torch.Tensor
    sample: int
    present: torch.Tensor


def life_sizes(config: LifeConfig) -> dict[str, list[int]]:
    sizes = {"encoder": [config.context * config.frame, config.width, config.width, config.latent],
             "predictor": [config.latent + 1, config.width, config.width, config.latent]}
    if config.decode > 0:
        sizes["decoder"] = [config.latent, config.width, config.frame]
    return sizes


def life_weights(config: LifeConfig, seeds: list[int], dtype: torch.dtype, device: torch.device) -> dict[str, torch.Tensor]:
    sizes, out = life_sizes(config), dict[str, torch.Tensor]()
    for index, part in enumerate(LIFE_PARTS):
        if part not in sizes:
            continue
        each = [start_weights(sizes[part], seed * 16 + index) for seed in seeds]
        for k in range(len(each[0])):
            out[f"{part}.{k // 2}.{'wb'[k % 2]}"] = torch.stack([w[k] for w in each]).to(dtype=dtype, device=device).requires_grad_(True)
    return out


def kept_pieces(hour: int, config: LifeConfig) -> list[tuple[int, int, int]]:
    found: list[tuple[int, int, int]] = []
    for past in range(hour + 1):
        if past > hour - config.full_hours:
            found.append((past, 0, config.seconds))
            continue
        found += [(past, k * config.seconds // config.pieces, config.piece) for k in range(config.pieces)]
    return found


def placed(kept: list[tuple[int, int, int]]) -> list[tuple[int, int, int, int]]:
    offsets = np.cumsum([0] + [length for _, _, length in kept])
    return [(hour, start, length, int(offset)) for (hour, start, length), offset in zip(kept, offsets[:-1], strict=True)]


def blank_pool(starts: int, machines: int, pieces: list[tuple[int, int, int, int]], config: LifeConfig, store: torch.dtype, dtype: torch.dtype,
               device: torch.device) -> Pool:
    rows = sum(length for _, _, length, _ in pieces)
    return Pool(frames=torch.zeros((starts, rows, machines, config.frame), dtype=store, device=device),
                pace=torch.zeros((starts, rows, machines), dtype=store, device=device), labels=np.full((starts, rows, machines), np.nan, dtype=np.float32),
                waits=np.full((starts, rows, machines), -1, dtype=np.int64), pieces=pieces, compute=dtype)


def source_row(pool: Pool, hour: int, start: int) -> int:
    for kept, first, length, offset in pool.pieces:
        if kept == hour and first <= start < first + length:
            return offset + start - first
    raise ValueError(f"second {start} of hour {hour} is no longer kept")


def regrown(pool: Pool, hour: int, config: LifeConfig) -> Pool:
    pieces = placed(kept_pieces(hour, config))
    rows = np.concatenate([np.arange(length) + source_row(pool, kept, first) for kept, first, length, _ in pieces[:-1]]).astype(np.int64)
    index = torch.as_tensor(rows, device=pool.frames.device)

    def grown(values: torch.Tensor) -> torch.Tensor:
        fresh = torch.zeros((values.shape[0], config.seconds) + tuple(values.shape[2:]), dtype=values.dtype, device=values.device)
        return torch.cat([values[:, index], fresh], dim=1)

    def kept(values: np.ndarray, blank: float) -> np.ndarray:
        found: np.ndarray = np.concatenate([values[:, rows], np.full((values.shape[0], config.seconds, values.shape[2]), blank, dtype=values.dtype)], axis=1)
        return found

    return Pool(frames=grown(pool.frames), pace=grown(pool.pace), labels=kept(pool.labels, np.nan), waits=kept(pool.waits, -1), pieces=pieces,
                compute=pool.compute)


def piece_rows(pool: Pool, config: LifeConfig, second: int) -> list[tuple[int, int]]:
    last, found = len(pool.pieces) - 1, list[tuple[int, int]]()
    for index, (_, _, length, offset) in enumerate(pool.pieces):
        newest = (min(second, length - 1) if index == last else length - 1) - AHEAD
        found.append((offset + config.context - 1, max(newest - config.context + 2, 0)))
    return found


def drawable(pool: Pool, config: LifeConfig, second: int) -> np.ndarray:
    rows = np.concatenate([np.arange(first, first + count) for first, count in piece_rows(pool, config, second)])
    machines = pool.frames.shape[2]
    found: np.ndarray = np.stack([np.repeat(rows, machines), np.tile(np.arange(machines), len(rows))], axis=1).astype(np.int64)
    return found


def drawn(pool: Pool, config: LifeConfig, second: int, seed: int, hour: int) -> np.ndarray | None:
    return drawn_from(pool, config, second, np.random.default_rng([seed, hour, second]), config.batch)


def spread_moments(pool: Pool, config: LifeConfig, second: int, seed: int, hour: int) -> np.ndarray | None:
    return drawn_from(pool, config, second, np.random.default_rng([seed, hour, second, 1]), config.spread_sample)


def drawn_from(pool: Pool, config: LifeConfig, second: int, random: np.random.Generator, count: int) -> np.ndarray | None:
    ranges, machines = piece_rows(pool, config, second), pool.frames.shape[2]
    counts = np.array([count for _, count in ranges]) * machines
    ends = np.cumsum(counts)
    if ends[-1] == 0:
        return None
    picked = random.integers(0, ends[-1], count)
    piece = np.searchsorted(ends, picked, side="right")
    within = picked - (ends - counts)[piece]
    firsts = np.array([first for first, _ in ranges])
    found: np.ndarray = np.stack([firsts[piece] + within // machines, within % machines], axis=1).astype(np.int64)
    return found


def spans(pool: Pool, moments: np.ndarray, before: int, after: int) -> torch.Tensor:
    device = pool.frames.device
    rows, machines = torch.as_tensor(moments[..., 0], device=device), torch.as_tensor(moments[..., 1], device=device)
    starts = torch.arange(moments.shape[0], device=device)[:, None, None]
    seconds = rows[..., None] + torch.arange(-before, after + 1, device=device)
    return pool.frames[starts, seconds, machines[..., None]].to(pool.compute)


def pool_windows(pool: Pool, moments: np.ndarray, config: LifeConfig) -> tuple[torch.Tensor, torch.Tensor]:
    device = pool.frames.device
    rows, machines = torch.as_tensor(moments[..., 0], device=device), torch.as_tensor(moments[..., 1], device=device)
    starts = torch.arange(moments.shape[0], device=device)[:, None]
    return spans(pool, moments, config.context - 1, AHEAD), pool.pace[starts, rows, machines].to(pool.compute)


def present_windows(pool: Pool, moments: np.ndarray, config: LifeConfig) -> torch.Tensor:
    return spans(pool, moments, config.context - 1, 0)


def pool_bytes(pool: Pool) -> int:
    return sum(t.nbytes for t in (pool.frames, pool.pace)) + pool.labels.nbytes + pool.waits.nbytes


def scale_like(total: np.ndarray, squares: np.ndarray, seen: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean, spread = running_scale(total, squares, seen)
    return torch.tensor(mean, dtype=like.dtype, device=like.device), torch.tensor(spread, dtype=like.dtype, device=like.device)


def scaled_frames(life: Life, window: torch.Tensor) -> torch.Tensor:
    mean, spread = scale_like(life.total, life.squares, life.seen, window)
    return (window - mean[:, None, None, :]) / spread[:, None, None, :]


def decode_loss(life: Life, z: torch.Tensor, predicted: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    now = life.config.context - 1
    if life.config.decode_future:
        decoded = mlp(layers(life.params, "decoder"), torch.cat([predicted, z], dim=1))
        targets = torch.cat([x[:, :, now + k] for k in HORIZONS] + [x[:, :, now]], dim=1)
    else:
        decoded, targets = mlp(layers(life.params, "decoder"), z), x[:, :, now]
    out: torch.Tensor = ((decoded - targets) ** 2).mean(dim=(1, 2))
    return out


def rolled_out(life: Life, z: torch.Tensor, pace: torch.Tensor) -> torch.Tensor:
    predictor, rolled, kept = layers(life.params, "predictor"), z, []
    for step in range(1, max(HORIZONS) + 1):
        rolled = rolled + mlp(predictor, torch.cat([rolled, pace.unsqueeze(-1)], dim=-1))
        if step in HORIZONS:
            kept.append(rolled)
    return torch.cat(kept, dim=1)


def encoded_present(life: Life, windows: torch.Tensor) -> torch.Tensor:
    x = scaled_frames(life, windows)
    found: torch.Tensor = mlp(layers(life.params, "encoder"), x.reshape(x.shape[0], x.shape[1], -1))
    return found


def life_losses(life: Life, window: torch.Tensor, pace: torch.Tensor, second: int, spread: torch.Tensor | None = None) -> LossParts:
    config, encoder = life.config, layers(life.params, "encoder")
    x = scaled_frames(life, window)
    z = mlp(encoder, inputs_at(x, config.context, 0))
    goals = mlp(encoder, torch.cat([inputs_at(x, config.context, k) for k in HORIZONS], dim=1))
    predicted = rolled_out(life, z, pace)
    prediction = ((predicted - goals) ** 2).mean(dim=(1, 2))
    directions = unit_directions(config.latent, config.directions, torch.Generator().manual_seed(DIRECTION_SEED + life.hour * config.seconds + second)).to(z)
    sample = z if spread is None else encoded_present(life, spread)
    sigreg = sigreg_each(sample, directions)
    total = (1 - config.weight) * prediction + config.weight * sigreg if config.mixed else prediction + config.weight * sigreg
    decode = decode_loss(life, z, predicted, x) if "decoder.0.w" in life.params else torch.zeros_like(prediction)
    return LossParts(total=total + config.decode * decode, prediction=prediction, sigreg=sigreg, decode=decode, sample=sample.shape[1], present=z)


def create_life(config: LifeConfig, seeds: list[int], rates: list[float], first: list[Hour], dtype: torch.dtype, device: torch.device,
                store: torch.dtype = torch.float16) -> Life:
    if not len(seeds) == len(rates) == len(first):
        raise ValueError("each start needs one seed, one rate and one hour")
    starts, machines = len(seeds), first[0].frames.shape[1]
    params = life_weights(config, seeds, dtype, device)
    moments = health_moments(config, seeds, machines)
    kept = 0 if config.frozen else flat_size(params)
    return Life(config=config, seeds=list(seeds), rates=torch.tensor(rates, dtype=dtype, device=device), params=params,
                momentum=torch.zeros((starts, kept), dtype=dtype, device=device), velocity=torch.zeros((starts, kept), dtype=dtype, device=device),
                steps=np.zeros(starts, dtype=np.int64), total=np.zeros((starts, config.frame)), squares=np.zeros((starts, config.frame)), seen=0,
                hour=0, second=0, pool=blank_pool(starts, machines, placed(kept_pieces(0, config)), config, store, dtype, device),
                readouts=create_readouts(config.learners, feature_sizes(config), list(seeds), machines, config.seconds, config.hidden, config.table, dtype,
                                         device),
                health=[],
                health_moments=moments, health_windows=health_windows(first, moments, config, store, device))


def health_moments(config: LifeConfig, seeds: list[int], machines: int) -> np.ndarray:
    candidates = (config.health_every - config.context + 1) * machines
    picked = [np.random.default_rng([seed, HEALTH_SEED]).choice(candidates, size=config.health_sample, replace=False) for seed in seeds]
    found: np.ndarray = np.stack([np.stack([config.context - 1 + p // machines, p % machines], axis=1) for p in picked]).astype(np.int64)
    return found


def health_windows(first: list[Hour], moments: np.ndarray, config: LifeConfig, store: torch.dtype, device: torch.device) -> torch.Tensor:
    steps = moments[..., 0, None] + np.arange(1 - config.context, 1)
    found = np.stack([h.frames[steps[k], moments[k, :, 1, None]] for k, h in enumerate(first)])
    return torch.as_tensor(found).to(dtype=store, device=device)


def asked_in(hour: Hour, config: LifeConfig) -> np.ndarray:
    found: np.ndarray = np.isfinite(hour.labels) & (np.arange(len(hour.labels))[:, None] >= config.context - 1)
    return found


def put_seconds(pool: Pool, hour_data: list[Hour], row: int, seconds: slice) -> np.ndarray:
    frames = np.stack([h.frames[seconds] for h in hour_data])
    stored = torch.as_tensor(frames).to(pool.frames.dtype)
    length = frames.shape[1]
    pool.frames[:, row: row + length] = stored.to(pool.frames.device)
    pool.pace[:, row: row + length] = torch.as_tensor(np.stack([h.pace[seconds] for h in hour_data])).to(dtype=pool.pace.dtype, device=pool.pace.device)
    found: np.ndarray = stored.double().numpy()
    return found


def put_labels(pool: Pool, config: LifeConfig, hour_data: list[Hour], row: int, seconds: slice, hour: int) -> None:
    asked = [asked_in(h, config) for h in hour_data]
    labels = np.stack([np.where(a, h.labels, np.nan)[seconds] for a, h in zip(asked, hour_data, strict=True)])
    pool.labels[:, row: row + labels.shape[1]] = labels
    pool.waits[:, row: row + labels.shape[1]] = np.stack([wait_ids(a, hour)[seconds] for a in asked])


def see(life: Life, hour_data: list[Hour], second: int) -> None:
    row = life.pool.pieces[-1][3] + second
    values = put_seconds(life.pool, hour_data, row, slice(second, second + 1))[:, 0]
    if second >= LAG:
        put_labels(life.pool, life.config, hour_data, row - LAG, slice(second - LAG, second - LAG + 1), life.hour)
    life.total += values.sum(axis=1)
    life.squares += (values ** 2).sum(axis=1)
    life.seen += values.shape[1]


def feature_sizes(config: LifeConfig) -> dict[str, int]:
    return {"latent": config.latent, "now": config.frame, "window": config.context * config.frame, "pca": config.pca}


def features_of(life: Life, learner: str, windows: torch.Tensor, starts: slice) -> torch.Tensor | None:
    mean, spread = scale_like(life.total[starts], life.squares[starts], life.seen, windows)
    x = (windows - mean[:, None, None, :]) / spread[:, None, None, :]
    flat = x.reshape(x.shape[0], x.shape[1], -1)
    if learner == "latent":
        encoder = [(w[starts], b[starts]) for w, b in layers(life.params, "encoder")]
        with torch.no_grad():
            found: torch.Tensor = mlp(encoder, flat)
        return found
    if learner == "now":
        return x[:, :, -1]
    if learner == "window":
        return flat
    kept = life.readouts.pca[starts]
    if any(k is None for k in kept):
        return None
    return torch.stack([(flat[k] - centre) @ directions for k, (centre, directions) in enumerate(k for k in kept if k is not None)])


def start_windows(pool: Pool, start: int, moments: np.ndarray, context: int) -> torch.Tensor:
    device = pool.frames.device
    rows = torch.as_tensor(moments[:, 0], device=device)[:, None] + torch.arange(1 - context, 1, device=device)
    found: torch.Tensor = pool.frames[start, rows, torch.as_tensor(moments[:, 1], device=device)[:, None]].to(pool.compute)[None]
    return found


def joined_now(life: Life, hour_data: list[Hour], second: int) -> None:
    moment = second - LAG
    if moment < 0:
        return
    labels = np.stack([np.where(asked_in(h, life.config)[moment], h.labels[moment], np.nan) for h in hour_data])
    join_simple(life.readouts, labels, *simple_keys(hour_data, moment))


def simple_keys(hour_data: list[Hour], second: int) -> tuple[np.ndarray, np.ndarray]:
    blank = np.zeros((len(hour_data), hour_data[0].frames.shape[1]), dtype=np.int64)
    signal = np.stack([h.signal[second] for h in hour_data if h.signal is not None]) if hour_data[0].signal is not None else blank
    closed = np.stack([h.closed[second] for h in hour_data if h.closed is not None]) if hour_data[0].closed is not None else blank
    return signal, closed


def refit_draw(life: Life, start: int, now: int) -> np.ndarray:
    return refit_moments(life.pool.labels[start], life.config.cap, np.random.default_rng([life.seeds[start], now, 3]))


def refit(life: Life, now: int) -> None:
    pool, config, readouts = life.pool, life.config, life.readouts
    times = pool_times(pool.pieces, config.seconds)
    for start, seed in enumerate(life.seeds):
        moments = refit_draw(life, start, now)
        if not len(moments):
            continue
        windows = start_windows(pool, start, moments, config.context)
        labels = pool.labels[start, moments[:, 0], moments[:, 1]].astype(np.float64)
        waits, at = pool.waits[start, moments[:, 0], moments[:, 1]], times[moments[:, 0]]
        if "pca" in readouts.learners:
            scaled = features_of(life, "window", windows, slice(start, start + 1))
            if scaled is not None:
                centre, directions = pca_of(scaled[0].cpu().double().numpy(), config.pca, np.random.default_rng([seed, now, 4]))
                readouts.pca[start] = (torch.as_tensor(centre).to(windows), torch.as_tensor(directions).to(windows))
        for learner in readouts.learners:
            found = features_of(life, learner, windows, slice(start, start + 1))
            if found is not None:
                readouts.fits[learner][start] = ridge_fit(readouts, learner, found[0].cpu().double().numpy(), labels, at, waits)


def forecast(life: Life, hour_data: list[Hour], second: int) -> None:
    pool, readouts, hour = life.pool, life.readouts, life.hour
    starts, machines = pool.frames.shape[0], pool.frames.shape[2]
    asked = np.stack([asked_in(h, life.config)[second] for h in hour_data])
    if not asked.any():
        return
    moments = np.repeat(np.stack([np.full(machines, pool.pieces[-1][3] + second), np.arange(machines)], axis=1)[None], starts, axis=0)
    windows = present_windows(pool, moments, life.config)
    plain = plain_now(readouts)
    readouts.forecasts["plain"][hour][:, second] = np.where(asked, plain[:, None], np.nan)
    if readouts.table is not None:
        readouts.forecasts["table"][hour][:, second] = np.where(asked, table_now(readouts, *simple_keys(hour_data, second)), np.nan)
    for learner in readouts.learners:
        found = features_of(life, learner, windows, slice(None))
        values = np.zeros((starts, machines, 1)) if found is None else found.cpu().double().numpy()
        ridge = np.stack([ridge_forecast(readouts, learner, start, values[start]) for start in range(starts)])
        with torch.no_grad():
            net = np.repeat(plain[:, None], machines, axis=1) if found is None else net_output(readouts.nets[learner], found).cpu().double().numpy()
        readouts.forecasts[f"{learner}/ridge"][hour][:, second] = np.where(asked, ridge, np.nan)
        readouts.forecasts[f"{learner}/net"][hour][:, second] = np.where(asked, net, np.nan)


def net_batch(life: Life, second: int) -> np.ndarray | None:
    return net_moments(life.pool.labels, life.config.net_batch, [np.random.default_rng([seed, life.hour, second, 2]) for seed in life.seeds])


def nets_learn(life: Life, second: int) -> None:
    pool, config, readouts = life.pool, life.config, life.readouts
    moments = net_batch(life, second)
    if moments is None:
        return
    windows = present_windows(pool, moments, config)
    starts = np.arange(len(life.seeds))[:, None]
    labels = torch.as_tensor(pool.labels[starts, moments[..., 0], moments[..., 1]]).to(windows)
    readouts.steps += 1
    for learner in readouts.learners:
        found = features_of(life, learner, windows, slice(None))
        if found is not None:
            net_learn(readouts, learner, found.detach(), labels, config.net_rate)


def every_start(life: Life, second: int, draw: Callable[[Pool, LifeConfig, int, int, int], np.ndarray | None]) -> np.ndarray | None:
    found = [draw(life.pool, life.config, second, seed, life.hour) for seed in life.seeds]
    chosen = [f for f in found if f is not None]
    return np.stack(chosen) if len(chosen) == len(found) else None


def learn(life: Life, second: int) -> LossParts | None:
    batch = every_start(life, second, drawn)
    if batch is None:
        return None
    spread_at = every_start(life, second, spread_moments) if life.config.spread_sample else None
    spread = None if spread_at is None else present_windows(life.pool, spread_at, life.config)
    for value in life.params.values():
        value.grad = None
    parts = life_losses(life, *pool_windows(life.pool, batch, life.config), second, spread)
    parts.total.sum().backward()
    life.steps += 1
    adam_flat(life.params, life.momentum, life.velocity, life.rates, life.steps)
    return parts


def effective_rank(z: np.ndarray) -> float:
    values = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    share = values / max(float(values.sum()), 1e-12)
    share = share[share > 0]
    return float(math.exp(-float((share * np.log(share)).sum())))


def note_health(life: Life, second: int) -> None:
    with torch.no_grad():
        z = encoded_present(life, life.health_windows.to(life.pool.compute))
    found = z.cpu().double().numpy()
    spread = found.std(axis=1)
    life.health.append({"hour": life.hour, "second": second, "spread_mean": spread.mean(axis=1).tolist(), "spread_low": spread.min(axis=1).tolist(),
                        "rank": [effective_rank(each) for each in found]})


def watch_second(life: Life, hour_data: list[Hour], second: int) -> None:
    see(life, hour_data, second)
    joined_now(life, hour_data, second)
    if (life.hour * life.config.seconds + second) % life.config.every == 0:
        refit(life, life.hour * life.config.seconds + second)
    forecast(life, hour_data, second)
    if not life.config.frozen:
        learn(life, second)
    nets_learn(life, second)
    if (second + 1) % life.config.health_every == 0:
        note_health(life, second)


def watch(life: Life, hour_data: list[Hour], until: int, budget: float) -> None:
    began = time.monotonic()
    while life.second < min(until, life.config.seconds) and time.monotonic() - began <= budget:
        watch_second(life, hour_data, life.second)
        life.second += 1


def next_hour(life: Life, hour_data: list[Hour]) -> None:
    if life.second < life.config.seconds:
        raise ValueError("the hour is not over")
    if len(hour_data) != len(life.seeds) or hour_data[0].frames.shape[1] != life.pool.frames.shape[2]:
        raise ValueError("the next hour has other starts or machines")
    life.hour, life.second = life.hour + 1, 0
    life.pool = regrown(life.pool, life.hour, life.config)
    for kept in life.readouts.forecasts.values():
        kept.append(np.full(kept[0].shape, np.nan, dtype=np.float32))


FIT_PARTS = ("mean", "scale", "level", "weights", "chosen")


def readouts_state(readouts: Readouts) -> dict[str, torch.Tensor]:
    found = {"steps": torch.from_numpy(readouts.steps.copy()), "plain": torch.from_numpy(readouts.plain.copy())}
    if readouts.table is not None:
        found["table"] = torch.from_numpy(readouts.table.copy())
    for name, kept in readouts.forecasts.items():
        found[f"forecast.{name}"] = torch.from_numpy(np.stack(kept))
    for start, pca in enumerate(readouts.pca):
        if pca is not None:
            found[f"pca.{start}.centre"], found[f"pca.{start}.directions"] = pca[0].cpu(), pca[1].cpu()
    for learner in readouts.learners:
        found[f"picks.{learner}"], found[f"flat.{learner}"] = torch.from_numpy(readouts.picks[learner].copy()), torch.tensor(readouts.flat[learner])
        found[f"momentum.{learner}"], found[f"velocity.{learner}"] = readouts.momentum[learner].cpu(), readouts.velocity[learner].cpu()
        found.update({f"net.{learner}.{n}": v.detach().cpu() for n, v in readouts.nets[learner].items()})
        for start, fit in enumerate(readouts.fits[learner]):
            if fit is not None:
                found.update({f"fit.{learner}.{start}.{part}": torch.as_tensor(np.asarray(getattr(fit, part))) for part in FIT_PARTS})
    return found


def readouts_from(saved: dict[str, torch.Tensor], readouts: Readouts, dtype: torch.dtype, device: torch.device) -> Readouts:
    readouts.steps, readouts.plain = saved["steps"].numpy().copy(), saved["plain"].numpy().copy()
    readouts.table = saved["table"].numpy().copy() if "table" in saved else None
    readouts.forecasts = {name: [f.copy() for f in saved[f"forecast.{name}"].numpy()] for name in readouts.forecasts}
    readouts.pca = [(saved[f"pca.{k}.centre"].to(dtype=dtype, device=device), saved[f"pca.{k}.directions"].to(dtype=dtype, device=device))
                    if f"pca.{k}.centre" in saved else None for k in range(len(readouts.pca))]
    for learner in readouts.learners:
        readouts.picks[learner], readouts.flat[learner] = saved[f"picks.{learner}"].numpy().copy(), int(saved[f"flat.{learner}"])
        readouts.momentum[learner] = saved[f"momentum.{learner}"].to(dtype=dtype, device=device)
        readouts.velocity[learner] = saved[f"velocity.{learner}"].to(dtype=dtype, device=device)
        readouts.nets[learner] = {n: saved[f"net.{learner}.{n}"].to(dtype=dtype, device=device).requires_grad_(True) for n in readouts.nets[learner]}
        readouts.fits[learner] = [fit_of(saved, f"fit.{learner}.{k}") for k in range(len(readouts.fits[learner]))]
    return readouts


def fit_of(saved: dict[str, torch.Tensor], key: str) -> RidgeFit | None:
    if f"{key}.mean" not in saved:
        return None
    return RidgeFit(mean=saved[f"{key}.mean"].numpy().copy(), scale=saved[f"{key}.scale"].numpy().copy(), level=float(saved[f"{key}.level"]),
                    weights=saved[f"{key}.weights"].numpy().copy(), chosen=int(saved[f"{key}.chosen"]))


def save_life(life: Life, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    state = {"config": asdict(life.config), "seeds": list(life.seeds), "rates": life.rates.detach().cpu(),
             "params": {k: v.detach().cpu() for k, v in life.params.items()}, "momentum": life.momentum.cpu(), "velocity": life.velocity.cpu(),
             "steps": torch.from_numpy(life.steps.copy()), "total": torch.from_numpy(life.total.copy()), "squares": torch.from_numpy(life.squares.copy()),
             "seen": life.seen, "health_moments": torch.from_numpy(life.health_moments.copy()), "hour": life.hour, "second": life.second, "machines": life.pool.frames.shape[2], "store": str(life.pool.frames.dtype),
             "readouts": readouts_state(life.readouts), "health": life.health}
    torch.save(state, path / "state.tmp")
    (path / "state.tmp").replace(path / "state.pt")


def rebuilt_pool(config: LifeConfig, hours_of: Callable[[int], list[Hour]], hour: int, second: int, starts: int, machines: int, store: torch.dtype,
                 dtype: torch.dtype, device: torch.device) -> Pool:
    pool = blank_pool(starts, machines, placed(kept_pieces(hour, config)), config, store, dtype, device)
    for kept in range(hour + 1 if second else hour):
        data = hours_of(kept)
        limit = second if kept == hour else config.seconds
        for first, length, offset in [(f, n, o) for h, f, n, o in pool.pieces if h == kept]:
            put_seconds(pool, data, offset, slice(first, first + min(length, limit - first)))
            joined = max(min(length, limit - LAG - first), 0)
            put_labels(pool, config, data, offset, slice(first, first + joined), kept)
    return pool


def load_life(path: Path, hours_of: Callable[[int], list[Hour]], dtype: torch.dtype, device: torch.device, store: torch.dtype = torch.float16) -> Life:
    state = torch.load(path / "state.pt", weights_only=True, map_location="cpu")
    saved = dict(state["config"])
    config = LifeConfig(**{**saved, "learners": tuple(saved["learners"])})
    hour, second, seeds = int(state["hour"]), int(state["second"]), [int(s) for s in state["seeds"]]
    params = {k: v.to(dtype=dtype, device=device).requires_grad_(True) for k, v in state["params"].items()}
    first = hours_of(0)
    moments = state["health_moments"].numpy().copy()
    return Life(config=config, seeds=seeds, rates=state["rates"].to(dtype=dtype, device=device), params=params,
                momentum=state["momentum"].to(dtype=dtype, device=device), velocity=state["velocity"].to(dtype=dtype, device=device),
                steps=state["steps"].numpy().copy(), total=state["total"].numpy().copy(), squares=state["squares"].numpy().copy(), seen=int(state["seen"]),
                hour=hour, second=second,
                pool=rebuilt_pool(config, lambda k: first if k == 0 else hours_of(k), hour, second, len(seeds), int(state["machines"]), store, dtype, device),
                readouts=readouts_from(state["readouts"], create_readouts(config.learners, feature_sizes(config), seeds, int(state["machines"]), config.seconds,
                                                                          config.hidden, config.table, dtype, device), dtype, device),
                health=list(state["health"]), health_moments=moments,
                health_windows=health_windows(first, moments, config, store, device))


def advance_life(path: Path, make: Callable[[], Life], hours_of: Callable[[int], list[Hour]], end: tuple[int, int], budget: float, dtype: torch.dtype,
                 device: torch.device, store: torch.dtype = torch.float16) -> Life:
    began = time.monotonic()
    life = load_life(path, hours_of, dtype, device, store) if (path / "state.pt").exists() else make()
    while (life.hour, life.second) < end and time.monotonic() - began < budget:
        if life.second == life.config.seconds:
            next_hour(life, hours_of(life.hour + 1))
            continue
        watch(life, hours_of(life.hour), end[1] if life.hour == end[0] else life.config.seconds, budget - (time.monotonic() - began))
    save_life(life, path)
    return life
