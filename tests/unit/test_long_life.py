from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.world.live_learner import inputs_at, layers, mlp
from src.world.long_life import (VERSIONS, Hour, Life, LifeConfig, create_life, drawable, kept_pieces, life_losses, load_life, next_hour, pool_bytes,
                                 pool_windows, rolled_out, save_life, scaled_frames, watch)
from src.world.readouts import AHEAD, HORIZONS

SECONDS, MACHINES, FRAME = 60, 3, 5
SMALL = LifeConfig(context=4, frame=FRAME, width=8, latent=4, batch=6, directions=8, seconds=SECONDS, full_hours=2, pieces=2, piece=20, own=(0, 2),
                   health_every=30, decode=0.5, action=1.0)
CPU = torch.device("cpu")


def hour_of(seed: int, start: int) -> Hour:
    random = np.random.default_rng([seed, start])
    frames = random.normal(size=(SECONDS, MACHINES, FRAME)).astype(np.float32)
    frames[..., 0] = np.cumsum(random.normal(size=(SECONDS, MACHINES)), axis=0)
    labels = np.where(random.random((SECONDS, MACHINES)) < 0.5, (frames[..., 1] > 0).astype(float), np.nan)
    labels[-5:] = np.nan
    return Hour(frames=frames, pace=random.choice([0.0, 0.5, 1.0], size=(SECONDS, MACHINES)), labels=labels)


def hours(index: int, starts: int = 2) -> list[Hour]:
    return [hour_of(index, s) for s in range(starts)]


def fresh(config: LifeConfig = SMALL, store: torch.dtype = torch.float64) -> Life:
    return create_life(config, [3, 4], [3e-3, 1e-3], hours(0), torch.float64, CPU, store=store)


def live(life: Life, count: int, step: int = SECONDS) -> Life:
    while True:
        while life.second < SECONDS:
            watch(life, hours(life.hour), min(life.second + step, SECONDS), budget=1e9)
        if life.hour + 1 >= count:
            return life
        next_hour(life, hours(life.hour + 1))


def same(a: Life, b: Life) -> None:
    assert a.hour == b.hour and a.second == b.second
    for x, y in zip(a.forecasts, b.forecasts, strict=True):
        assert np.array_equal(np.nan_to_num(x, nan=-9.0), np.nan_to_num(y, nan=-9.0))
    for name in a.params:
        assert torch.equal(a.params[name], b.params[name]), name
    assert np.array_equal(a.steps, b.steps) and a.seen == b.seen
    for p, q in zip(a.banks, b.banks, strict=True):
        assert len(p.inputs) == len(q.inputs) and p.targets == q.targets and p.misses == q.misses
        assert all(np.array_equal(x, y) for x, y in zip(p.inputs, q.inputs, strict=True))
    assert a.health == b.health


def test_a_life_watched_in_small_pieces_across_hour_borders_equals_one_uninterrupted_run_and_carries_everything_over() -> None:
    whole = live(fresh(), 3)
    same(whole, live(fresh(), 3, step=7))
    assert [(h["hour"], h["second"]) for h in whole.health] == [(0, 29), (0, 59), (1, 29), (1, 59), (2, 29), (2, 59)]
    first = live(fresh(), 1)
    steps, seen, lessons = first.steps.copy(), first.seen, [len(b.inputs) for b in first.banks]
    assert steps.min() > 0 and min(lessons) > 0
    next_hour(first, hours(1))
    assert np.array_equal(first.steps, steps) and first.seen == seen and [len(b.inputs) for b in first.banks] == lessons
    assert any(piece[0] == 0 for piece in first.pool.pieces)


@pytest.mark.parametrize("store", [torch.float64, torch.float16])
@pytest.mark.parametrize("cut", [(0, 33), (0, SECONDS), (1, 0), (2, 41)])
def test_saving_and_resuming_anywhere_in_the_life_gives_the_same_life(tmp_path: Path, cut: tuple[int, int], store: torch.dtype) -> None:
    whole = live(fresh(store=store), 3)
    part = fresh(store=store)
    while (part.hour, part.second) != cut:
        if part.second == SECONDS:
            next_hour(part, hours(part.hour + 1))
            continue
        watch(part, hours(part.hour), cut[1] if part.hour == cut[0] else SECONDS, budget=1e9)
    save_life(part, tmp_path / "state")
    saved = torch.load(tmp_path / "state" / "state.pt", weights_only=True)
    assert saved["hour"] == cut[0] and "pool" not in saved
    asked = list[int]()

    def counted(index: int) -> list[Hour]:
        asked.append(index)
        return hours(index)

    resumed = load_life(tmp_path / "state", counted, torch.float64, CPU, store=store)
    assert resumed.pool.frames.dtype == store
    assert sorted(asked) == list(range(cut[0] + 1 if cut[1] else cut[0]))
    same(live(resumed, 3), whole)


def test_no_moment_is_learned_from_before_its_t_plus_8_and_nothing_later_is_seen() -> None:
    now = 37
    base = fresh()
    watch(base, hours(0), now + 1, budget=1e9)
    later = [replace(h, frames=h.frames.copy(), pace=h.pace.copy(), labels=h.labels.copy()) for h in hours(0)]
    for h in later:
        h.frames[now + 1:] += 5.0
        h.pace[now + 1:] = 1.0 - h.pace[now + 1:]
        h.labels[now - AHEAD + 1:] = np.where(np.isnan(h.labels[now - AHEAD + 1:]), np.nan, 1.0 - h.labels[now - AHEAD + 1:])
    other = create_life(SMALL, [3, 4], [3e-3, 1e-3], later, torch.float64, CPU, store=torch.float64)
    watch(other, later, now + 1, budget=1e9)
    same(base, other)
    watch(base, hours(0), SECONDS, budget=1e9)
    watch(other, later, SECONDS, budget=1e9)
    assert not np.array_equal(np.nan_to_num(base.forecasts[0][:, now + 1:], nan=-9.0), np.nan_to_num(other.forecasts[0][:, now + 1:], nan=-9.0))


def tagged(index: int) -> list[Hour]:
    found = []
    for h in hours(index):
        frames = h.frames.copy()
        frames[..., 0] = index
        frames[..., 1] = np.arange(SECONDS)[:, None]
        found.append(replace(h, frames=frames))
    return found


def test_no_window_or_target_crosses_an_hour_border_and_each_hour_starts_its_window_afresh() -> None:
    life = create_life(SMALL, [3, 4], [3e-3, 1e-3], tagged(0), torch.float64, CPU, store=torch.float64)
    for index in range(4):
        before = [len(b.inputs) for b in life.banks]
        watch(life, tagged(index), SMALL.context - 1 + AHEAD, budget=1e9)
        assert [len(b.inputs) for b in life.banks] == before
        watch(life, tagged(index), SECONDS, budget=1e9)
        asked = np.stack([np.isfinite(h.labels[SMALL.context - 1: SECONDS - AHEAD]).sum() for h in tagged(index)])
        assert [len(b.inputs) for b in life.banks] == (np.array(before) + asked).tolist()
        moments = drawable(life.pool, SMALL, SECONDS)
        windows = pool_windows(life.pool, np.stack([moments, moments]), SMALL)[0].numpy()
        assert windows.shape[-2] == SMALL.context + AHEAD
        assert (windows[..., 0] == windows[..., :1, 0]).all()
        assert (np.diff(windows[..., 1], axis=-1) == 1).all()
        assert np.isnan(life.forecasts[index][:, : SMALL.context - 1]).all()
        if index < 3:
            next_hour(life, tagged(index + 1))
    current = life.pool.pieces[-1]
    middle = drawable(life.pool, SMALL, 20)
    inside = middle[:, 0] >= current[3]
    assert int(middle[inside, 0].max()) - current[3] == 20 - AHEAD
    assert int(middle[inside, 0].min()) - current[3] == SMALL.context - 1


def test_the_pool_keeps_the_last_hours_whole_and_even_pieces_of_every_older_hour_in_half_precision() -> None:
    assert kept_pieces(0, SMALL) == [(0, 0, SECONDS)]
    assert kept_pieces(3, SMALL) == [(0, 0, 20), (0, 30, 20), (1, 0, 20), (1, 30, 20), (2, 0, SECONDS), (3, 0, SECONDS)]
    full = LifeConfig()
    kept = sum(length for _, _, length in kept_pieces(29, full))
    assert kept == 6 * 3600 + 24 * 5 * 120
    assert kept * 4 * (96 * 2 + 2 + len(full.own) * 4) * 10 < 300e6
    life = live(fresh(store=torch.float16), 4)
    assert life.pool.frames.dtype == torch.float16
    assert pool_bytes(life.pool) == 2 * (4 * 20 + 2 * SECONDS) * MACHINES * (FRAME * 2 + 2 + len(SMALL.own) * 8)


def test_the_three_versions_are_named_before_the_run() -> None:
    a, b, c = VERSIONS["A"], VERSIONS["B"], VERSIONS["C"]
    assert (a.context, a.width, a.latent, a.batch, a.weight, a.mixed, a.spread_all, a.action) == (32, 256, 128, 32, 0.5, True, False, 0.0)
    assert (a.decode, a.decode_future) == (0.5, True)
    assert (b.weight, b.mixed, b.spread_all, b.action, b.decode) == (0.1, False, True, 1.0, 0.0)
    assert b.batch * (1 + len(HORIZONS)) >= 512
    assert c == replace(b, decode=0.5) and not c.decode_future
    assert not any(v.frozen for v in VERSIONS.values())


def moments_for(life: Life) -> np.ndarray:
    found: np.ndarray = drawable(life.pool, life.config, 30)[:12][None].repeat(2, axis=0)
    return found


def test_version_b_adds_one_tenth_of_sigreg_over_the_present_and_the_goals_to_the_prediction_error() -> None:
    life = fresh(replace(SMALL, weight=0.1, mixed=False, spread_all=True, decode=0.0, action=0.0))
    watch(life, hours(0), 30, budget=1e9)
    parts = life_losses(life, *pool_windows(life.pool, moments_for(life), life.config), 30)
    assert torch.allclose(parts.total, parts.prediction + 0.1 * parts.sigreg)
    assert parts.sample == 12 * (1 + len(HORIZONS))
    mixed = fresh(replace(SMALL, decode=0.0, action=0.0))
    watch(mixed, hours(0), 30, budget=1e9)
    parts = life_losses(mixed, *pool_windows(mixed.pool, moments_for(mixed), mixed.config), 30)
    assert torch.allclose(parts.total, 0.5 * parts.prediction + 0.5 * parts.sigreg) and parts.sample == 12


def test_the_own_change_and_the_decoder_add_with_their_weights() -> None:
    life = fresh(replace(SMALL, weight=0.1, mixed=False, spread_all=True))
    watch(life, hours(0), 30, budget=1e9)
    moments = moments_for(life)
    window, pace, own = pool_windows(life.pool, moments, life.config)
    parts = life_losses(life, window, pace, own, 30)
    assert float(parts.action.min()) > 0 and float(parts.decode.min()) > 0
    assert torch.allclose(parts.total, parts.prediction + 0.1 * parts.sigreg + 1.0 * parts.action + 0.5 * parts.decode)
    rows, machines = moments[0, :, 0], moments[0, :, 1]
    raw = hours(0)[0].frames[:, :, list(SMALL.own)]
    assert np.allclose(own[0].numpy(), raw[rows + 1, machines] - raw[rows, machines])
    changes = np.diff(raw[:30], axis=0)
    assert life.own_seen == 29 * MACHINES
    assert np.allclose(life.own_total[0], changes.sum(axis=(0, 1))) and np.allclose(life.own_squares[0], (changes.astype(np.float64) ** 2).sum(axis=(0, 1)))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_a_life_runs_on_the_apple_gpu_in_single_precision_with_a_half_precision_pool() -> None:
    life = create_life(SMALL, [3, 4], [3e-3, 1e-3], hours(0), torch.float32, torch.device("mps"), store=torch.float16)
    live(life, 2)
    assert np.isfinite(life.forecasts[1]).any() and len(life.health) == 4


def test_version_a_decodes_the_predicted_futures_and_the_present_as_before() -> None:
    life = fresh(replace(SMALL, decode_future=True, action=0.0))
    watch(life, hours(0), 30, budget=1e9)
    window, pace, own = pool_windows(life.pool, moments_for(life), life.config)
    parts = life_losses(life, window, pace, own, 30)
    x = scaled_frames(life, window)
    z = mlp(layers(life.params, "encoder"), inputs_at(x, SMALL.context, 0))
    decoded = mlp(layers(life.params, "decoder"), torch.cat([rolled_out(life, z, pace), z], dim=1))
    targets = torch.cat([x[:, :, SMALL.context - 1 + k] for k in HORIZONS] + [x[:, :, SMALL.context - 1]], dim=1)
    assert torch.allclose(parts.decode, ((decoded - targets) ** 2).mean(dim=(1, 2)))


def test_the_untrained_copy_sees_and_reads_but_never_learns() -> None:
    life = fresh(replace(SMALL, frozen=True))
    start = {k: v.detach().clone() for k, v in life.params.items()}
    live(life, 2)
    assert all(torch.equal(life.params[k], start[k]) for k in start)
    assert int(life.steps.max()) == 0 and np.isfinite(life.forecasts[1]).any() and min(len(b.inputs) for b in life.banks) > 0
