from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .jepa import unit_directions
from .live_learner import DIRECTION_SEED, adam_update, inputs_at, layers, mlp, sigreg_each, start_weights
from .live_streams import running_scale
from .readouts import AHEAD, HORIZONS
from .running_ridge import LAG, WINDOWS, RidgeBank, create_bank, fit_window, learn_lessons, predict_bank

LIFE_PARTS = ("encoder", "predictor", "decoder", "action")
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
    own: tuple[int, ...] = (0, 3)
    health_every: int = 300
    weight: float = 0.5
    mixed: bool = True
    spread_all: bool = False
    decode: float = 0.0
    decode_future: bool = False
    action: float = 0.0
    frozen: bool = False


VERSIONS = {"A": LifeConfig(decode=0.5, decode_future=True), "B": LifeConfig(batch=86, weight=0.1, mixed=False, spread_all=True, action=1.0)}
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
    own: torch.Tensor
    pieces: list[tuple[int, int, int, int]]


@dataclass
class Life:
    config: LifeConfig
    seeds: list[int]
    rates: torch.Tensor
    params: dict[str, torch.Tensor]
    momentum: dict[str, torch.Tensor]
    velocity: dict[str, torch.Tensor]
    steps: np.ndarray
    total: np.ndarray
    squares: np.ndarray
    seen: int
    own_total: np.ndarray
    own_squares: np.ndarray
    own_seen: int
    hour: int
    second: int
    pool: Pool
    banks: list[RidgeBank]
    pending: dict[int, np.ndarray]
    forecasts: list[np.ndarray]
    health: list[Health]


@dataclass(frozen=True)
class LossParts:
    total: torch.Tensor
    prediction: torch.Tensor
    sigreg: torch.Tensor
    action: torch.Tensor
    decode: torch.Tensor
    sample: int
    present: torch.Tensor


def life_sizes(config: LifeConfig) -> dict[str, list[int]]:
    sizes = {"encoder": [config.context * config.frame, config.width, config.width, config.latent],
             "predictor": [config.latent + 1, config.width, config.width, config.latent]}
    if config.decode > 0:
        sizes["decoder"] = [config.latent, config.width, config.frame]
    if config.action > 0:
        sizes["action"] = [2 * config.latent, config.width, len(config.own)]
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
                pace=torch.zeros((starts, rows, machines), dtype=store, device=device),
                own=torch.zeros((starts, rows, machines, len(config.own)), dtype=dtype, device=device), pieces=pieces)


def source_row(pool: Pool, hour: int, start: int) -> int:
    for kept, first, length, offset in pool.pieces:
        if kept == hour and first <= start < first + length:
            return offset + start - first
    raise ValueError(f"second {start} of hour {hour} is no longer kept")


def regrown(pool: Pool, hour: int, config: LifeConfig) -> Pool:
    pieces = placed(kept_pieces(hour, config))
    rows = [np.arange(length) + source_row(pool, kept, first) for kept, first, length, _ in pieces[:-1]]
    index = torch.as_tensor(np.concatenate(rows).astype(np.int64), device=pool.frames.device)

    def grown(values: torch.Tensor) -> torch.Tensor:
        fresh = torch.zeros((values.shape[0], config.seconds) + tuple(values.shape[2:]), dtype=values.dtype, device=values.device)
        return torch.cat([values[:, index], fresh], dim=1)

    return Pool(frames=grown(pool.frames), pace=grown(pool.pace), own=grown(pool.own), pieces=pieces)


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
    ranges, machines = piece_rows(pool, config, second), pool.frames.shape[2]
    counts = np.array([count for _, count in ranges]) * machines
    ends = np.cumsum(counts)
    if ends[-1] == 0:
        return None
    picked = np.random.default_rng([seed, hour, second]).integers(0, ends[-1], config.batch)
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
    return pool.frames[starts, seconds, machines[..., None]].to(pool.own.dtype)


def pool_windows(pool: Pool, moments: np.ndarray, config: LifeConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = pool.frames.device
    rows, machines = torch.as_tensor(moments[..., 0], device=device), torch.as_tensor(moments[..., 1], device=device)
    starts = torch.arange(moments.shape[0], device=device)[:, None]
    own = pool.own[starts, rows + 1, machines] - pool.own[starts, rows, machines]
    return spans(pool, moments, config.context - 1, AHEAD), pool.pace[starts, rows, machines].to(pool.own.dtype), own


def pool_bytes(pool: Pool) -> int:
    return sum(t.nbytes for t in (pool.frames, pool.pace, pool.own))


def scale_like(total: np.ndarray, squares: np.ndarray, seen: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean, spread = running_scale(total, squares, seen)
    return torch.tensor(mean, dtype=like.dtype, device=like.device), torch.tensor(spread, dtype=like.dtype, device=like.device)


def scaled_frames(life: Life, window: torch.Tensor) -> torch.Tensor:
    mean, spread = scale_like(life.total, life.squares, life.seen, window)
    return (window - mean[:, None, None, :]) / spread[:, None, None, :]


def own_loss(life: Life, z: torch.Tensor, following: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    mean, spread = scale_like(life.own_total, life.own_squares, life.own_seen, own)
    target = (own - mean[:, None, :]) / spread[:, None, :]
    found = mlp(layers(life.params, "action"), torch.cat([z, following], dim=-1))
    out: torch.Tensor = ((found - target) ** 2).mean(dim=(1, 2))
    return out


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


def life_losses(life: Life, window: torch.Tensor, pace: torch.Tensor, own: torch.Tensor, second: int) -> LossParts:
    config, encoder = life.config, layers(life.params, "encoder")
    x = scaled_frames(life, window)
    z = mlp(encoder, inputs_at(x, config.context, 0))
    goals = mlp(encoder, torch.cat([inputs_at(x, config.context, k) for k in HORIZONS], dim=1))
    predicted = rolled_out(life, z, pace)
    prediction = ((predicted - goals) ** 2).mean(dim=(1, 2))
    directions = unit_directions(config.latent, config.directions, torch.Generator().manual_seed(DIRECTION_SEED + life.hour * config.seconds + second)).to(z)
    sample = torch.cat([z, goals], dim=1) if config.spread_all else z
    sigreg = sigreg_each(sample, directions)
    total = (1 - config.weight) * prediction + config.weight * sigreg if config.mixed else prediction + config.weight * sigreg
    action = own_loss(life, z, goals[:, : z.shape[1]], own) if "action.0.w" in life.params else torch.zeros_like(prediction)
    decode = decode_loss(life, z, predicted, x) if "decoder.0.w" in life.params else torch.zeros_like(prediction)
    return LossParts(total=total + config.action * action + config.decode * decode, prediction=prediction, sigreg=sigreg, action=action, decode=decode,
                     sample=sample.shape[1], present=z)


def create_life(config: LifeConfig, seeds: list[int], rates: list[float], first: list[Hour], dtype: torch.dtype, device: torch.device,
                store: torch.dtype = torch.float16) -> Life:
    if not len(seeds) == len(rates) == len(first):
        raise ValueError("each start needs one seed, one rate and one hour")
    starts, machines = len(seeds), first[0].frames.shape[1]
    params = life_weights(config, seeds, dtype, device)
    return Life(config=config, seeds=list(seeds), rates=torch.tensor(rates, dtype=dtype, device=device), params=params,
                momentum={k: torch.zeros_like(v) for k, v in params.items()}, velocity={k: torch.zeros_like(v) for k, v in params.items()},
                steps=np.zeros(starts, dtype=np.int64), total=np.zeros((starts, config.frame)), squares=np.zeros((starts, config.frame)), seen=0,
                own_total=np.zeros((starts, len(config.own))), own_squares=np.zeros((starts, len(config.own))), own_seen=0, hour=0, second=0,
                pool=blank_pool(starts, machines, placed(kept_pieces(0, config)), config, store, dtype, device), banks=[create_bank() for _ in seeds],
                pending={}, forecasts=[np.full((starts, config.seconds, machines), np.nan, dtype=np.float32)], health=[])


def put_seconds(pool: Pool, config: LifeConfig, hour_data: list[Hour], row: int, seconds: slice) -> np.ndarray:
    frames = np.stack([h.frames[seconds] for h in hour_data])
    stored = torch.as_tensor(frames).to(pool.frames.dtype)
    length = frames.shape[1]
    pool.frames[:, row: row + length] = stored.to(pool.frames.device)
    pool.pace[:, row: row + length] = torch.as_tensor(np.stack([h.pace[seconds] for h in hour_data])).to(dtype=pool.pace.dtype, device=pool.pace.device)
    pool.own[:, row: row + length] = torch.as_tensor(frames[..., list(config.own)]).to(dtype=pool.own.dtype, device=pool.own.device)
    found: np.ndarray = stored.double().numpy()
    return found


def see(life: Life, hour_data: list[Hour], second: int) -> None:
    config = life.config
    values = put_seconds(life.pool, config, hour_data, life.pool.pieces[-1][3] + second, slice(second, second + 1))[:, 0]
    life.total += values.sum(axis=1)
    life.squares += (values ** 2).sum(axis=1)
    life.seen += values.shape[1]
    if second == 0:
        return
    own = np.stack([h.frames[second][:, list(config.own)] - h.frames[second - 1][:, list(config.own)] for h in hour_data]).astype(np.float64)
    life.own_total += own.sum(axis=1)
    life.own_squares += (own ** 2).sum(axis=1)
    life.own_seen += own.shape[1]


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


def learn(life: Life, second: int) -> LossParts | None:
    found = [drawn(life.pool, life.config, second, seed, life.hour) for seed in life.seeds]
    chosen = [f for f in found if f is not None]
    if len(chosen) < len(found):
        return None
    for value in life.params.values():
        value.grad = None
    parts = life_losses(life, *pool_windows(life.pool, np.stack(chosen), life.config), second)
    parts.total.sum().backward()
    with torch.no_grad():
        life.steps += 1
        active = np.ones(len(life.seeds), dtype=bool)
        for name, value in life.params.items():
            grad = value.grad if value.grad is not None else torch.zeros_like(value)
            value.copy_(adam_update(value.detach(), grad, life.momentum[name], life.velocity[name], life.rates, life.steps, active))
    return parts


def effective_rank(z: np.ndarray) -> float:
    values = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    share = values / max(float(values.sum()), 1e-12)
    share = share[share > 0]
    return float(math.exp(-float((share * np.log(share)).sum())))


def note_health(life: Life, second: int, z: torch.Tensor) -> None:
    found = z.detach().cpu().double().numpy()
    spread = found.std(axis=1)
    life.health.append({"hour": life.hour, "second": second, "spread_mean": spread.mean(axis=1).tolist(), "spread_low": spread.min(axis=1).tolist(),
                        "rank": [effective_rank(each) for each in found]})


def watch_second(life: Life, hour_data: list[Hour], second: int) -> None:
    see(life, hour_data, second)
    if second >= life.config.context - 1:
        life.pending[second] = present(life, second)
    read(life, hour_data, second)
    if life.config.frozen:
        return
    parts = learn(life, second)
    if parts is not None and (second + 1) % life.config.health_every == 0:
        note_health(life, second, parts.present)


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
             "params": {k: v.detach().cpu() for k, v in life.params.items()}, "momentum": {k: v.cpu() for k, v in life.momentum.items()},
             "velocity": {k: v.cpu() for k, v in life.velocity.items()}, "steps": torch.from_numpy(life.steps.copy()),
             "total": torch.from_numpy(life.total.copy()), "squares": torch.from_numpy(life.squares.copy()), "seen": life.seen,
             "own_total": torch.from_numpy(life.own_total.copy()), "own_squares": torch.from_numpy(life.own_squares.copy()), "own_seen": life.own_seen,
             "hour": life.hour, "second": life.second, "machines": life.pool.frames.shape[2], "store": str(life.pool.frames.dtype),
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
        for first, length, offset in [(f, n, o) for h, f, n, o in pool.pieces if h == kept]:
            put_seconds(pool, config, data, offset, slice(first, first + (min(length, second) if kept == hour else length)))
    return pool


def load_life(path: Path, hours_of: Callable[[int], list[Hour]], dtype: torch.dtype, device: torch.device, store: torch.dtype = torch.float16) -> Life:
    state = torch.load(path / "state.pt", weights_only=True, map_location="cpu")
    saved = dict(state["config"])
    config = LifeConfig(**{**saved, "own": tuple(saved["own"])})
    hour, second, seeds = int(state["hour"]), int(state["second"]), [int(s) for s in state["seeds"]]
    params = {k: v.to(dtype=dtype, device=device).requires_grad_(True) for k, v in state["params"].items()}
    pending = {int(k): state["pending"][i].numpy() for i, k in enumerate(state["pending_seconds"])}
    return Life(config=config, seeds=seeds, rates=state["rates"].to(dtype=dtype, device=device), params=params,
                momentum={k: v.to(dtype=dtype, device=device) for k, v in state["momentum"].items()},
                velocity={k: v.to(dtype=dtype, device=device) for k, v in state["velocity"].items()}, steps=state["steps"].numpy().copy(),
                total=state["total"].numpy().copy(), squares=state["squares"].numpy().copy(), seen=int(state["seen"]),
                own_total=state["own_total"].numpy().copy(), own_squares=state["own_squares"].numpy().copy(), own_seen=int(state["own_seen"]),
                hour=hour, second=second,
                pool=rebuilt_pool(config, hours_of, hour, second, len(seeds), int(state["machines"]), store, dtype, device),
                banks=[bank_from(b["inputs"], b["targets"], b["misses"]) for b in state["banks"]], pending=pending,
                forecasts=[f.copy() for f in state["forecasts"].numpy()], health=list(state["health"]))
