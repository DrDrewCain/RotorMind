from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.world.jepa import unit_directions
from src.world.live_streams import running_scale
from src.world.live_learner import DIRECTION_SEED, adam_flat, adam_update, inputs_at, layers, mlp, sigreg_each
from src.world.long_life import (VERSIONS, Hour, Life, LifeConfig, advance_life, create_life, drawable, drawn, effective_rank, every_start, kept_pieces, life_losses,
                                 features_of, load_life, net_batch, next_hour, refit_draw, pool_bytes, pool_windows, present_windows, rolled_out, save_life, scaled_frames,
                                 spread_moments, start_windows, watch)
from src.world.life_readouts import LEARNERS, net_output, plain_now, pool_times, refit_moments
from src.world.readout_choice import time_folds, wait_ids
from src.world.running_ridge import WIDE_RATIOS, fit_window
from src.world.readouts import AHEAD, HORIZONS

SECONDS, MACHINES, FRAME = 60, 3, 5
SMALL = LifeConfig(context=4, frame=FRAME, width=8, latent=4, batch=6, directions=8, seconds=SECONDS, full_hours=2, pieces=2, piece=20,
                   health_every=30, health_sample=10, decode=0.5, every=20, cap=40, hidden=4, net_batch=6, pca=3)
EVERYONE = replace(SMALL, frozen=True, learners=LEARNERS, table=True)
CPU = torch.device("cpu")


def hour_of(seed: int, start: int) -> Hour:
    random = np.random.default_rng([seed, start])
    frames = random.normal(size=(SECONDS, MACHINES, FRAME)).astype(np.float32)
    frames[..., 0] = np.cumsum(random.normal(size=(SECONDS, MACHINES)), axis=0)
    labels = np.where(random.random((SECONDS, MACHINES)) < 0.5, (frames[..., 1] > 0).astype(float), np.nan)
    labels[-5:] = np.nan
    return Hour(frames=frames, pace=random.choice([0.0, 0.5, 1.0], size=(SECONDS, MACHINES)), labels=labels,
                signal=random.random((SECONDS, MACHINES)) < 0.5, closed=random.integers(0, 40, (SECONDS, MACHINES)))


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
    for name in a.readouts.forecasts:
        for x, y in zip(a.readouts.forecasts[name], b.readouts.forecasts[name], strict=True):
            assert np.array_equal(x, y, equal_nan=True), name
    for name in a.params:
        assert torch.equal(a.params[name], b.params[name]), name
    assert np.array_equal(a.steps, b.steps) and a.seen == b.seen
    assert torch.equal(a.momentum, b.momentum) and torch.equal(a.velocity, b.velocity)
    assert np.array_equal(a.pool.labels, b.pool.labels, equal_nan=True) and np.array_equal(a.pool.waits, b.pool.waits)
    r, t = a.readouts, b.readouts
    assert np.array_equal(r.plain, t.plain) and np.array_equal(r.steps, t.steps) and r.flat == t.flat
    for learner in r.learners:
        assert np.array_equal(r.picks[learner], t.picks[learner])
        assert all(torch.equal(r.nets[learner][n], t.nets[learner][n]) for n in r.nets[learner])
        for f, g in zip(r.fits[learner], t.fits[learner], strict=True):
            assert (f is None) == (g is None) and (f is None or g is None or np.array_equal(f.weights, g.weights))
    assert a.health == b.health


def test_a_life_watched_in_small_pieces_across_hour_borders_equals_one_uninterrupted_run_and_carries_everything_over() -> None:
    whole = live(fresh(), 3)
    same(whole, live(fresh(), 3, step=7))
    assert [(h["hour"], h["second"]) for h in whole.health] == [(0, 29), (0, 59), (1, 29), (1, 59), (2, 29), (2, 59)]
    first = live(fresh(), 1)
    steps, seen, lessons = first.steps.copy(), first.seen, first.readouts.plain.copy()
    assert steps.min() > 0 and lessons[:, 1].min() > 0 and all(f is not None for f in first.readouts.fits["latent"])
    next_hour(first, hours(1))
    assert np.array_equal(first.steps, steps) and first.seen == seen and np.array_equal(first.readouts.plain, lessons)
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
    assert not np.array_equal(base.readouts.forecasts["latent/ridge"][0][:, now + 1:], other.readouts.forecasts["latent/ridge"][0][:, now + 1:], equal_nan=True)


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
        before = life.readouts.plain[:, 1].copy()
        watch(life, tagged(index), SMALL.context - 1 + AHEAD, budget=1e9)
        assert np.array_equal(life.readouts.plain[:, 1], before)
        watch(life, tagged(index), SECONDS, budget=1e9)
        asked = np.stack([np.isfinite(h.labels[SMALL.context - 1: SECONDS - AHEAD]).sum() for h in tagged(index)])
        assert np.array_equal(life.readouts.plain[:, 1], before + asked)
        moments = drawable(life.pool, SMALL, SECONDS)
        windows = pool_windows(life.pool, np.stack([moments, moments]), SMALL)[0].numpy()
        assert windows.shape[-2] == SMALL.context + AHEAD
        assert (windows[..., 0] == windows[..., :1, 0]).all()
        assert (np.diff(windows[..., 1], axis=-1) == 1).all()
        assert all(np.isnan(kept[index][:, : SMALL.context - 1]).all() for kept in life.readouts.forecasts.values())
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
    assert kept * 4 * (96 * 2 + 2 + 4 + 8) * 10 < 300e6
    life = live(fresh(store=torch.float16), 4)
    assert life.pool.frames.dtype == torch.float16
    assert pool_bytes(life.pool) == 2 * (4 * 20 + 2 * SECONDS) * MACHINES * (FRAME * 2 + 2 + 4 + 8)


@pytest.mark.parametrize("now", [SECONDS, 25])
def test_the_pool_keeps_each_kept_second_s_asked_label_and_wait_only_once_the_label_has_joined(now: int) -> None:
    life = live(fresh(), 4)
    next_hour(life, hours(4))
    watch(life, hours(4), now, budget=1e9)
    for kept, first, length, offset in life.pool.pieces:
        limit = now if kept == 4 else SECONDS
        for start in range(2):
            labels = hours(kept)[start].labels
            asked = np.isfinite(labels) & (np.arange(SECONDS)[:, None] >= SMALL.context - 1)
            joined = asked & (np.arange(SECONDS)[:, None] < limit - AHEAD)
            rows = slice(offset, offset + length)
            assert np.array_equal(life.pool.labels[start, rows], np.where(joined, labels, np.nan)[first: first + length], equal_nan=True)
            assert np.array_equal(life.pool.waits[start, rows], np.where(joined, wait_ids(asked, kept), -1)[first: first + length])


def test_the_three_versions_are_named_before_the_run() -> None:
    a, b, c = VERSIONS["A"], VERSIONS["B"], VERSIONS["C"]
    assert (a.context, a.width, a.latent, a.batch, a.weight, a.mixed, a.spread_sample) == (32, 256, 128, 32, 0.5, True, 0)
    assert (a.decode, a.decode_future, a.health_sample) == (0.5, True, 512)
    assert b == replace(a, weight=0.1, mixed=False, spread_sample=512, decode=0.0, decode_future=False)
    assert c == replace(b, decode=0.5) and not c.decode_future
    assert not any(v.frozen for v in VERSIONS.values())


def moments_for(life: Life) -> np.ndarray:
    found: np.ndarray = drawable(life.pool, life.config, 30)[:12][None].repeat(2, axis=0)
    return found


def test_version_b_adds_one_tenth_of_sigreg_over_separate_present_moments_to_the_prediction_error() -> None:
    life = fresh(replace(SMALL, weight=0.1, mixed=False, spread_sample=10, decode=0.0))
    watch(life, hours(0), 30, budget=1e9)
    spread, batch = every_start(life, 30, spread_moments), every_start(life, 30, drawn)
    assert spread is not None and batch is not None
    assert spread.shape == (2, 10, 2) and not np.array_equal(spread[:, :6], batch)
    parts = life_losses(life, *pool_windows(life.pool, moments_for(life), life.config), 30, present_windows(life.pool, spread, life.config))
    assert torch.allclose(parts.total, parts.prediction + 0.1 * parts.sigreg) and parts.sample == 10
    z = mlp(layers(life.params, "encoder"), scaled_frames(life, present_windows(life.pool, spread, life.config)).reshape(2, 10, -1))
    directions = unit_directions(SMALL.latent, SMALL.directions, torch.Generator().manual_seed(DIRECTION_SEED + 30)).to(z)
    assert torch.allclose(parts.sigreg, sigreg_each(z, directions))
    mixed = fresh(replace(SMALL, decode=0.0))
    watch(mixed, hours(0), 30, budget=1e9)
    parts = life_losses(mixed, *pool_windows(mixed.pool, moments_for(mixed), mixed.config), 30)
    assert torch.allclose(parts.total, 0.5 * parts.prediction + 0.5 * parts.sigreg) and parts.sample == 12


def test_version_c_decodes_the_present_frame_from_the_present_latent_with_weight_one_half() -> None:
    life = fresh(replace(SMALL, weight=0.1, mixed=False, spread_sample=10))
    watch(life, hours(0), 30, budget=1e9)
    window, pace = pool_windows(life.pool, moments_for(life), life.config)
    spread_at = every_start(life, 30, spread_moments)
    assert spread_at is not None
    spread = present_windows(life.pool, spread_at, life.config)
    parts = life_losses(life, window, pace, 30, spread)
    x = scaled_frames(life, window)
    z = mlp(layers(life.params, "encoder"), inputs_at(x, SMALL.context, 0))
    decoded = mlp(layers(life.params, "decoder"), z)
    assert torch.allclose(parts.decode, ((decoded - x[:, :, SMALL.context - 1]) ** 2).mean(dim=(1, 2)))
    assert torch.allclose(parts.total, parts.prediction + 0.1 * parts.sigreg + 0.5 * parts.decode)


def test_the_fused_adam_step_gives_what_the_step_for_each_weight_gave() -> None:
    random = np.random.default_rng(0)
    shapes = [(2, 5, 3), (2, 3), (2, 3, 4), (2, 4)]
    params = {f"p{k}": torch.tensor(random.normal(size=s)) for k, s in enumerate(shapes)}
    alone = {k: v.clone() for k, v in params.items()}
    firsts, seconds = {k: torch.zeros_like(v) for k, v in alone.items()}, {k: torch.zeros_like(v) for k, v in alone.items()}
    size = sum(int(np.prod(s[1:])) for s in shapes)
    momentum, velocity = torch.zeros((2, size), dtype=torch.float64), torch.zeros((2, size), dtype=torch.float64)
    rates = torch.tensor([3e-3, 1e-3], dtype=torch.float64)
    for step in range(1, 4):
        grads = {k: torch.tensor(random.normal(size=v.shape)) for k, v in params.items()}
        steps = np.array([step, step])
        for k in alone:
            alone[k] = adam_update(alone[k], grads[k], firsts[k], seconds[k], rates, steps, np.ones(2, dtype=bool))
        for k, v in params.items():
            v.grad = grads[k]
        adam_flat(params, momentum, velocity, rates, steps)
    for k in params:
        assert torch.allclose(params[k], alone[k], rtol=0, atol=1e-12), k


def test_health_is_read_every_few_minutes_on_one_fixed_sample_of_present_moments_for_every_version() -> None:
    for config in (SMALL, replace(SMALL, frozen=True)):
        life = live(fresh(config), 2)
        assert [(h["hour"], h["second"]) for h in life.health] == [(0, 29), (0, 59), (1, 29), (1, 59)]
        assert life.health_windows.shape == (2, SMALL.health_sample, SMALL.context, FRAME)
        z = mlp(layers(life.params, "encoder"), scaled_frames(life, life.health_windows.to(torch.float64)).reshape(2, SMALL.health_sample, -1))
        found = z.detach().numpy()
        last = life.health[-1]
        assert np.allclose(last["spread_mean"], found.std(axis=1).mean(axis=1))
        assert np.allclose(last["rank"], [effective_rank(each) for each in found])
    other = fresh()
    assert torch.equal(other.health_windows, fresh().health_windows)
    seconds, machines = other.health_moments[..., 0], other.health_moments[..., 1]
    assert seconds.min() >= SMALL.context - 1 and seconds.max() < SMALL.health_every
    assert all(len({(int(a), int(b)) for a, b in zip(seconds[k], machines[k], strict=True)}) == SMALL.health_sample for k in range(2))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_a_life_runs_on_the_apple_gpu_in_single_precision_with_a_half_precision_pool() -> None:
    life = create_life(SMALL, [3, 4], [3e-3, 1e-3], hours(0), torch.float32, torch.device("mps"), store=torch.float16)
    live(life, 2)
    assert np.isfinite(life.readouts.forecasts["latent/ridge"][1]).any() and len(life.health) == 4


def test_version_a_decodes_the_predicted_futures_and_the_present_as_before() -> None:
    life = fresh(replace(SMALL, decode_future=True))
    watch(life, hours(0), 30, budget=1e9)
    window, pace = pool_windows(life.pool, moments_for(life), life.config)
    parts = life_losses(life, window, pace, 30)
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
    assert int(life.steps.max()) == 0 and np.isfinite(life.readouts.forecasts["latent/ridge"][1]).any()
    assert int(life.readouts.steps.min()) > 0 and all(f is not None for f in life.readouts.fits["latent"])
    assert len(life.health) == 4


def everyone(config: LifeConfig = EVERYONE) -> Life:
    return create_life(config, [3, 4], [3e-3, 1e-3], hours(0), torch.float64, CPU, store=torch.float64)


def test_every_learner_is_forecast_through_its_ridge_and_its_network_at_exactly_the_asked_moments() -> None:
    life = live(everyone(), 2)
    assert set(life.readouts.forecasts) == {f"{k}/{r}" for k in LEARNERS for r in ("ridge", "net")} | {"plain", "table"}
    for hour in range(2):
        asked = np.stack([np.isfinite(h.labels) & (np.arange(SECONDS)[:, None] >= SMALL.context - 1) for h in hours(hour)])
        for name, kept in life.readouts.forecasts.items():
            assert np.array_equal(np.isfinite(kept[hour]), asked), name
            assert np.nanmin(kept[hour]) >= 0.0 and np.nanmax(kept[hour]) <= 1.0, name
    assert all(p is not None and p[1].shape == (SMALL.context * FRAME, SMALL.pca) for p in life.readouts.pca)


def test_ridges_are_refitted_every_few_minutes_of_the_life_and_networks_step_each_second_with_labels() -> None:
    life = live(everyone(), 2)
    labelled_from = min(int(np.flatnonzero(np.isfinite(h.labels[SMALL.context - 1:]).any(axis=1))[0]) for h in hours(0)) + SMALL.context - 1 + AHEAD
    refits = [t for t in range(0, 2 * SECONDS, SMALL.every) if t > labelled_from]
    for learner in LEARNERS:
        assert int(life.readouts.picks[learner].sum()) + life.readouts.flat[learner] == 2 * len(refits), learner
    first_both = max(int(np.flatnonzero(np.isfinite(h.labels[SMALL.context - 1:]).any(axis=1))[0]) for h in hours(0)) + SMALL.context - 1 + AHEAD
    assert int(life.readouts.steps[0]) == 2 * SECONDS - first_both


def test_a_refit_reads_up_to_its_cap_of_joined_moments_through_the_encoder_as_it_is_at_that_moment() -> None:
    life = create_life(replace(SMALL, cap=15), [3, 4], [3e-3, 1e-3], hours(0), torch.float64, CPU, store=torch.float64)
    watch(life, hours(0), 2 * SMALL.every, budget=1e9)
    encoder_then = {k: v.detach().clone() for k, v in life.params.items()}
    watch(life, hours(0), 2 * SMALL.every + 1, budget=1e9)
    before = replace(life, params=encoder_then)
    for start, seed in enumerate(life.seeds):
        moments = refit_moments(life.pool.labels[start], 15, np.random.default_rng([seed, 2 * SMALL.every, 3]))
        assert len(moments) == 15 and (moments[:, 0] + AHEAD <= 2 * SMALL.every).all()
        windows = start_windows(life.pool, start, moments, SMALL.context)
        found = features_of(before, "latent", windows, slice(start, start + 1))
        assert found is not None
        labels = life.pool.labels[start, moments[:, 0], moments[:, 1]].astype(np.float64)
        folds = time_folds(moments[:, 0], life.pool.waits[start, moments[:, 0], moments[:, 1]])
        expected = fit_window(found[0].numpy(), labels, WIDE_RATIOS, folds)
        fit = life.readouts.fits["latent"][start]
        assert expected is not None and fit is not None and np.allclose(fit.weights, expected.weights, rtol=0, atol=1e-12)
        later = features_of(life, "latent", windows, slice(start, start + 1))
        assert later is not None and not torch.allclose(later, found)
        mean, spread = running_scale(before.total[start: start + 1], before.squares[start: start + 1], before.seen)
        x = ((windows.numpy() - mean[:, None, None, :]) / spread[:, None, None, :]).reshape(1, len(moments), -1)
        direct = mlp([(w[start: start + 1], b[start: start + 1]) for w, b in layers(encoder_then, "encoder")], torch.as_tensor(x))
        assert torch.allclose(found, direct, rtol=0, atol=1e-12)


def test_the_simple_learners_keep_what_has_joined_and_the_networks_forecast_from_this_second_s_features() -> None:
    life = everyone()
    watch(life, hours(0), 45, budget=1e9)
    joined = [np.isfinite(h.labels[SMALL.context - 1: 45 - AHEAD]) for h in hours(0)]
    assert np.array_equal(life.readouts.plain[:, 1], [j.sum() for j in joined])
    totals = [np.nansum(h.labels[SMALL.context - 1: 45 - AHEAD]) for h in hours(0)]
    assert np.allclose(plain_now(life.readouts), np.array(totals) / life.readouts.plain[:, 1])
    assert np.array_equal(pool_times(life.pool.pieces, SECONDS), np.arange(SECONDS))
    net = net_output(life.readouts.nets["now"], torch.zeros((2, 1, FRAME), dtype=torch.float64))
    assert net.shape == (2, 1)


def test_a_life_advanced_in_saved_pieces_up_to_any_moment_equals_one_run(tmp_path: Path) -> None:
    whole = live(fresh(), 3)
    made: list[int] = []

    def make() -> Life:
        made.append(1)
        return fresh()

    for end in [(0, 25), (1, 0), (1, 10), (2, SECONDS)]:
        life = advance_life(tmp_path / "life", make, hours, end, 1e9, torch.float64, CPU, torch.float64)
        assert (life.hour, life.second) == end
    assert len(made) == 1 and (tmp_path / "life" / "state.pt").exists()
    same(life, whole)
    again = advance_life(tmp_path / "life", make, hours, (2, SECONDS), 1e9, torch.float64, CPU, torch.float64)
    same(again, whole)


def test_every_learner_s_network_moves_from_its_start_and_a_life_with_every_learner_resumes_exactly(tmp_path: Path) -> None:
    whole = live(everyone(), 2)
    start = everyone().readouts.nets
    for learner in LEARNERS:
        assert not torch.equal(whole.readouts.nets[learner]["0.w"], start[learner]["0.w"]), learner
        assert float(whole.readouts.momentum[learner].abs().max()) > 0, learner
    part = everyone()
    watch(part, hours(0), SECONDS, budget=1e9)
    next_hour(part, hours(1))
    watch(part, hours(1), 33, budget=1e9)
    save_life(part, tmp_path / "state")
    resumed = load_life(tmp_path / "state", hours, torch.float64, CPU, store=torch.float64)
    assert all(p is not None and q is not None and torch.equal(p[1], q[1]) for p, q in zip(part.readouts.pca, resumed.readouts.pca, strict=True))
    assert resumed.readouts.table is not None and part.readouts.table is not None and np.array_equal(resumed.readouts.table, part.readouts.table)
    watch(resumed, hours(1), SECONDS, budget=1e9)
    same(resumed, whole)


def test_the_untrained_copy_refits_and_trains_its_readouts_on_the_very_moments_the_watched_versions_draw() -> None:
    watched = create_life(SMALL, [3, 4], [3e-3, 1e-3], hours(0), torch.float64, CPU, store=torch.float64)
    untrained = everyone()
    for life in (watched, untrained):
        watch(life, hours(0), SECONDS, budget=1e9)
    assert np.array_equal(watched.pool.labels, untrained.pool.labels, equal_nan=True)
    assert watched.seeds == untrained.seeds
    for start in range(len(watched.seeds)):
        for now in range(0, SECONDS, SMALL.every):
            mine, theirs = refit_draw(watched, start, now), refit_draw(untrained, start, now)
            assert len(mine) > 0 and np.array_equal(mine, theirs)
    for second in (20, 37, SECONDS - 1):
        mine, theirs = net_batch(watched, second), net_batch(untrained, second)
        assert mine is not None and theirs is not None and np.array_equal(mine, theirs)
    assert np.array_equal(watched.readouts.steps, untrained.readouts.steps)


def test_a_frozen_life_keeps_no_optimiser_state_in_memory_or_on_disk(tmp_path: Path) -> None:
    life = everyone()
    assert life.config.frozen and life.momentum.numel() == 0 and life.velocity.numel() == 0
    watch(life, hours(0), 40, budget=1e9)
    save_life(life, tmp_path)
    saved = torch.load(tmp_path / "state.pt", weights_only=True)
    assert saved["momentum"].numel() == 0 and saved["velocity"].numel() == 0
    again = load_life(tmp_path, lambda hour: hours(hour), torch.float64, CPU, store=torch.float64)
    assert again.momentum.numel() == 0 and again.velocity.numel() == 0
    watched = create_life(SMALL, [3, 4], [3e-3, 1e-3], hours(0), torch.float64, CPU, store=torch.float64)
    assert watched.momentum.shape == watched.velocity.shape == (2, sum(v[0].numel() for v in watched.params.values()))
