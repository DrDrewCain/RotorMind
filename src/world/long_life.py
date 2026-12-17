from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .jepa import unit_directions
from .live_learner import BETAS, DECAY, DIRECTION_SEED, EPS, inputs_at, layers, mlp, sigreg_each, start_weights
from .live_streams import running_scale
from .readouts import AHEAD, HORIZONS
from .readout_choice import wait_ids
from .running_ridge import LAG, WINDOWS, RidgeBank, create_bank, fit_window, learn_lessons, predict_bank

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


VERSIONS = {"A": LifeConfig(decode=0.5, decode_future=True)}
VERSIONS["B"] = replace(VERSIONS["A"], weight=0.1, mixed=False, spread_sample=512, decode=0.0, decode_future=False)
VERSIONS["C"] = replace(VERSIONS["B"], decode=0.5)


@dataclass(frozen=True)
class Hour:
    frames: np.ndarray
    pace: np.ndarray
    labels: np.ndarray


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
    banks: list[RidgeBank]
    pending: dict[int, np.ndarray]
    forecasts: list[np.ndarray]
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


def flat_size(params: dict[str, torch.Tensor]) -> int:
    return sum(v[0].numel() for v in params.values())


def fused_adam(params: dict[str, torch.Tensor], momentum: torch.Tensor, velocity: torch.Tensor, rates: torch.Tensor, steps: np.ndarray) -> None:
    starts = len(steps)
    grads = torch.cat([(v.grad if v.grad is not None else torch.zeros_like(v)).reshape(starts, -1) for v in params.values()], dim=1)
    values = torch.cat([v.detach().reshape(starts, -1) for v in params.values()], dim=1)
    momentum.mul_(BETAS[0]).add_(grads, alpha=1 - BETAS[0])
    velocity.mul_(BETAS[1]).addcmul_(grads, grads, value=1 - BETAS[1])
    counted = np.maximum(steps, 1)
    factors = torch.tensor(np.stack([1 - BETAS[0] ** counted, np.sqrt(1 - BETAS[1] ** counted)], axis=1), dtype=values.dtype, device=values.device)
    lr = rates[:, None]
    updated = values * (1 - lr * DECAY) - (lr / factors[:, :1]) * momentum / (velocity.sqrt() / factors[:, 1:] + EPS)
    offset = 0
    with torch.no_grad():
        for value in params.values():
            size = value[0].numel()
            value.copy_(updated[:, offset: offset + size].reshape(value.shape))
            offset += size


def create_life(config: LifeConfig, seeds: list[int], rates: list[float], first: list[Hour], dtype: torch.dtype, device: torch.device,
                store: torch.dtype = torch.float16) -> Life:
    if not len(seeds) == len(rates) == len(first):
        raise ValueError("each start needs one seed, one rate and one hour")
    starts, machines = len(seeds), first[0].frames.shape[1]
    params = life_weights(config, seeds, dtype, device)
    moments = health_moments(config, seeds, machines)
    return Life(config=config, seeds=list(seeds), rates=torch.tensor(rates, dtype=dtype, device=device), params=params,
                momentum=torch.zeros((starts, flat_size(params)), dtype=dtype, device=device),
                velocity=torch.zeros((starts, flat_size(params)), dtype=dtype, device=device),
                steps=np.zeros(starts, dtype=np.int64), total=np.zeros((starts, config.frame)), squares=np.zeros((starts, config.frame)), seen=0,
                hour=0, second=0, pool=blank_pool(starts, machines, placed(kept_pieces(0, config)), config, store, dtype, device),
                banks=[create_bank() for _ in seeds], pending={}, forecasts=[np.full((starts, config.seconds, machines), np.nan, dtype=np.float32)], health=[],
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


def present(life: Life, second: int) -> np.ndarray:
    pool, config = life.pool, life.config
    starts, machines = pool.frames.shape[0], pool.frames.shape[2]
    moments = np.repeat(np.stack([np.full(machines, pool.pieces[-1][3] + second), np.arange(machines)], axis=1)[None], starts, axis=0)
    x = scaled_frames(life, spans(pool, moments, config.context - 1, 0)).reshape(starts, machines, -1)
    with torch.no_grad():
        z = mlp(layers(life.params, "encoder"), x)
    found: np.ndarray = z.cpu().double().numpy()
    return found


def read(life: Life, hour_data: list[Hour], second: int) -> None:
    joining = second - LAG
    if joining in life.pending:
        for start, bank in enumerate(life.banks):
            asked = np.isfinite(hour_data[start].labels[joining])
            if asked.any():
                learn_lessons(bank, life.pending[joining][start, asked], hour_data[start].labels[joining, asked])
    for old in [k for k in life.pending if k <= joining]:
        del life.pending[old]
    if second not in life.pending:
        return
    for start, bank in enumerate(life.banks):
        asked = np.isfinite(hour_data[start].labels[second])
        found = predict_bank(bank, life.pending[second][start, asked]) if asked.any() else None
        if found is not None:
            life.forecasts[life.hour][start, second, asked] = np.clip(found, 0.0, 1.0)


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
    fused_adam(life.params, life.momentum, life.velocity, life.rates, life.steps)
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
    if second >= life.config.context - 1:
        life.pending[second] = present(life, second)
    read(life, hour_data, second)
    if not life.config.frozen:
        learn(life, second)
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
    life.hour, life.second, life.pending = life.hour + 1, 0, {}
    life.pool = regrown(life.pool, life.hour, life.config)
    life.forecasts.append(np.full(life.forecasts[0].shape, np.nan, dtype=np.float32))


def bank_state(bank: RidgeBank, latent: int) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    inputs = torch.from_numpy(np.stack(bank.inputs)) if bank.inputs else torch.zeros((0, latent), dtype=torch.float64)
    return {"inputs": inputs, "targets": torch.tensor(bank.targets, dtype=torch.float64),
            "misses": [torch.tensor(m, dtype=torch.float64) for m in bank.misses]}


def bank_from(inputs: torch.Tensor, targets: torch.Tensor, misses: list[torch.Tensor]) -> RidgeBank:
    rows, values = inputs.numpy(), targets.numpy()
    fits = [fit_window(rows[-window:], values[-window:]) for window in WINDOWS] if len(rows) else [None for _ in WINDOWS]
    return RidgeBank(inputs=list(rows), targets=values.tolist(), fits=fits, misses=[m.tolist() for m in misses])


def save_life(life: Life, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    pending = sorted(life.pending)
    state = {"config": asdict(life.config), "seeds": list(life.seeds), "rates": life.rates.detach().cpu(),
             "params": {k: v.detach().cpu() for k, v in life.params.items()}, "momentum": life.momentum.cpu(), "velocity": life.velocity.cpu(),
             "steps": torch.from_numpy(life.steps.copy()), "total": torch.from_numpy(life.total.copy()), "squares": torch.from_numpy(life.squares.copy()),
             "seen": life.seen, "health_moments": torch.from_numpy(life.health_moments.copy()), "hour": life.hour, "second": life.second, "machines": life.pool.frames.shape[2], "store": str(life.pool.frames.dtype),
             "banks": [bank_state(b, life.config.latent) for b in life.banks], "pending_seconds": pending,
             "pending": torch.from_numpy(np.stack([life.pending[k] for k in pending])) if pending else torch.zeros(0, dtype=torch.float64),
             "forecasts": torch.from_numpy(np.stack(life.forecasts)), "health": life.health}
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
    config = LifeConfig(**dict(state["config"]))
    hour, second, seeds = int(state["hour"]), int(state["second"]), [int(s) for s in state["seeds"]]
    params = {k: v.to(dtype=dtype, device=device).requires_grad_(True) for k, v in state["params"].items()}
    pending = {int(k): state["pending"][i].numpy() for i, k in enumerate(state["pending_seconds"])}
    first = hours_of(0)
    moments = state["health_moments"].numpy().copy()
    return Life(config=config, seeds=seeds, rates=state["rates"].to(dtype=dtype, device=device), params=params,
                momentum=state["momentum"].to(dtype=dtype, device=device), velocity=state["velocity"].to(dtype=dtype, device=device),
                steps=state["steps"].numpy().copy(), total=state["total"].numpy().copy(), squares=state["squares"].numpy().copy(), seen=int(state["seen"]),
                hour=hour, second=second,
                pool=rebuilt_pool(config, lambda k: first if k == 0 else hours_of(k), hour, second, len(seeds), int(state["machines"]), store, dtype, device),
                banks=[bank_from(b["inputs"], b["targets"], b["misses"]) for b in state["banks"]], pending=pending,
                forecasts=[f.copy() for f in state["forecasts"].numpy()], health=list(state["health"]), health_moments=moments,
                health_windows=health_windows(first, moments, config, store, device))
