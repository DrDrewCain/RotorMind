from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.world.readout_choice import (ChoiceLife, chosen_readout, city_scores, create_choice, drawn_moments, inputs_of, load_choice, run_hour, save_choice,
                                      time_folds, wait_ids)


def test_a_wait_is_an_unbroken_run_of_asked_seconds_of_one_machine_and_ids_differ_across_hours() -> None:
    asked = np.zeros((12, 2), dtype=bool)
    asked[2:5, 0] = True
    asked[6:8, 0] = True
    asked[3:9, 1] = True
    first, second = wait_ids(asked, 0), wait_ids(asked, 1)
    assert (first[~asked] == -1).all()
    assert len(set(first[2:5, 0])) == 1 and len(set(first[6:8, 0])) == 1 and first[2, 0] != first[6, 0]
    assert len(set(first[3:9, 1])) == 1 and first[3, 1] not in (first[2, 0], first[6, 0])
    assert not set(first[asked].tolist()) & set(second[asked].tolist())


def test_the_five_groups_hold_whole_waits_in_time_order_and_about_equal_size() -> None:
    random = np.random.default_rng(2)
    sizes = random.integers(3, 30, 60)
    waits = np.repeat(np.arange(60), sizes)
    times = np.concatenate([start + np.arange(n) for start, n in zip((np.cumsum(sizes) - sizes) * 2, sizes, strict=True)])
    order = random.permutation(len(waits))
    folds = time_folds(times[order], waits[order], 5)[np.argsort(order)]
    for wait in range(60):
        assert len(set(folds[waits == wait])) == 1
    starts = [times[folds == f].min() for f in range(5)]
    ends = [times[folds == f].max() for f in range(5)]
    assert starts == sorted(starts) and all(e < s for e, s in zip(ends[:-1], starts[1:], strict=True))
    counts = np.bincount(folds, minlength=5)
    assert counts.max() - counts.min() <= 2 * sizes.max()


SECONDS, MACHINES, FRAME, CONTEXT, EVERY_SMALL, CAP_SMALL = 160, 3, 5, 4, 50, 40


def made_hour(seed: int) -> tuple[np.ndarray, np.ndarray]:
    random = np.random.default_rng(seed)
    frames = random.normal(size=(SECONDS, MACHINES, FRAME))
    waiting = np.zeros((SECONDS, MACHINES), dtype=bool)
    for machine in range(MACHINES):
        for start in range(5 + 7 * machine, SECONDS - 10, 23):
            waiting[start: start + 9, machine] = True
    opens = (frames[..., 0] + 0.3 * random.normal(size=(SECONDS, MACHINES)) > 0).astype(float)
    return frames, np.where(waiting, opens, np.nan)


def small_life() -> ChoiceLife:
    return create_choice(("now", "window"), seed=3, context=CONTEXT, every=EVERY_SMALL, cap=CAP_SMALL)


def lived(hours: list[tuple[np.ndarray, np.ndarray]]) -> ChoiceLife:
    life = small_life()
    for frames, labels in hours:
        run_hour(life, frames, labels)
    return life


def test_inputs_are_this_second_s_frame_or_the_whole_window_in_time_order() -> None:
    life = lived([made_hour(1)])
    frames = life.frames[0]
    assert np.array_equal(inputs_of(life, 0, np.array([9]), np.array([2]), "now")[0], frames[9, 2])
    assert np.array_equal(inputs_of(life, 0, np.array([9]), np.array([2]), "window")[0], frames[6:10, 2].reshape(-1))
    assert np.array_equal(frames, made_hour(1)[0].astype(np.float16).astype(np.float64))


def test_nothing_is_forecast_from_a_label_before_t_plus_8_or_a_frame_after_now() -> None:
    first, second = made_hour(1), made_hour(2)
    base = lived([first, second])
    cut = 97
    frames, labels = second[0].copy(), second[1].copy()
    frames[cut + 1:] = 9.0
    labels[cut - 7:] = np.where(np.isfinite(labels[cut - 7:]), 1.0 - labels[cut - 7:], np.nan)
    changed = lived([first, (frames, labels)])
    for name in base.forecasts:
        assert np.array_equal(base.forecasts[name][1][: cut + 1], changed.forecasts[name][1][: cut + 1], equal_nan=True), name
    assert np.isnan(base.forecasts["plain"][0][:CONTEXT - 1]).all()
    asked = np.isfinite(first[1]) & (np.arange(SECONDS)[:, None] >= CONTEXT - 1)
    for name in base.forecasts:
        assert np.array_equal(np.isfinite(base.forecasts[name][0]), asked), name


def test_the_plain_rate_is_the_mean_of_joined_labels_and_stands_in_before_any_fit() -> None:
    frames, labels = made_hour(1)
    life = lived([(frames, labels)])
    asked = np.isfinite(labels) & (np.arange(SECONDS)[:, None] >= CONTEXT - 1)
    for second in range(CONTEXT - 1, SECONDS):
        machines = np.flatnonzero(asked[second])
        if not len(machines):
            continue
        joined = labels[: max(second - 7, 0)][asked[: max(second - 7, 0)]]
        expected = joined.mean() if len(joined) else 0.5
        assert np.allclose(life.forecasts["plain"][0][second, machines], expected)
        if second < EVERY_SMALL:
            for kind in ("now", "window"):
                assert np.allclose(life.forecasts[f"refit/{kind}"][0][second, machines], expected)
    first_lesson = int(np.flatnonzero(asked.any(axis=1))[0]) + 8
    early, later = asked[:first_lesson], asked[first_lesson:]
    for kind in ("now", "window"):
        assert np.allclose(life.forecasts[f"waits/{kind}"][0][:first_lesson][early], 0.5)
        assert not np.allclose(life.forecasts[f"waits/{kind}"][0][first_lesson:][later], life.forecasts["plain"][0][first_lesson:][later])


def test_a_refit_draws_up_to_its_cap_of_distinct_moments_whose_labels_have_joined() -> None:
    life = lived([made_hour(1), made_hour(2)])
    rows = drawn_moments(life, SECONDS + EVERY_SMALL)
    assert len(rows) == CAP_SMALL and len({tuple(r) for r in rows.tolist()}) == CAP_SMALL
    hours, seconds = rows[:, 0], rows[:, 1]
    assert (hours * SECONDS + seconds + 8 <= SECONDS + EVERY_SMALL).all()
    assert np.isfinite(np.array([life.labels[h][s, m] for h, s, m in rows.tolist()])).all()
    assert np.array_equal(rows, drawn_moments(life, SECONDS + EVERY_SMALL))
    refits = sum(1 for t in range(0, 2 * SECONDS, EVERY_SMALL) if t > 0)
    assert int(life.picks["refit/now"].sum()) == refits


def test_the_bank_learns_each_lesson_with_its_wait_and_counts_every_strength_it_picks() -> None:
    first = made_hour(1)
    life = lived([first])
    asked = np.isfinite(first[1]) & (np.arange(SECONDS)[:, None] >= CONTEXT - 1)
    asked[SECONDS - 8:] = False
    expected = life.waits[0][asked]
    assert life.banks["now"].groups == expected[-len(life.banks["now"].groups):].tolist()
    assert len(life.banks["now"].inputs) == min(int(asked.sum()), 300)
    lesson_seconds = int(asked.any(axis=1).sum())
    for kind in ("now", "window"):
        assert int(life.picks[f"waits/{kind}"].sum()) + life.flat[f"waits/{kind}"] == 3 * lesson_seconds
    assert life.picks["waits/window"].shape == (4,)


def test_city_scores_take_the_mean_over_the_scored_hours_only() -> None:
    life = lived([made_hour(1), made_hour(2), made_hour(3)])
    found = city_scores(life, (0, 2))
    asked = [np.isfinite(life.forecasts["plain"][h]) for h in (0, 2)]
    errors = np.concatenate([(life.forecasts["plain"][h][a] - life.labels[h][a]) ** 2 for h, a in zip((0, 2), asked, strict=True)])
    assert np.isclose(found["plain"], errors.mean())
    assert set(found) == {"plain", "waits/now", "waits/window", "refit/now", "refit/window"}


def test_the_rule_takes_the_lower_mean_over_both_inputs_and_waits_when_now_never_reaches_the_plain_rate() -> None:
    cities = [{"plain": 0.2, "waits/now": 0.21, "waits/window": 0.15, "refit/now": 0.19, "refit/window": 0.19},
              {"plain": 0.2, "waits/now": 0.23, "waits/window": 0.13, "refit/now": 0.21, "refit/window": 0.18}]
    found = chosen_readout(cities)
    assert found.choice == "waits" and found.proceed is True
    assert np.isclose(found.means["refit/now"], 0.2)
    worse = [dict(c, **{"refit/now": 0.25}) for c in cities]
    assert chosen_readout(worse).proceed is False


def standing_hour(seed: int, together: bool) -> tuple[np.ndarray, np.ndarray]:
    random = np.random.default_rng(seed)
    frames = 1e-3 * random.normal(size=(SECONDS, MACHINES, FRAME))
    labels = np.full((SECONDS, MACHINES), np.nan)
    for start in range(6, SECONDS - 12, 12):
        shared, label = random.normal(size=FRAME), float(random.random() < 0.5)
        for machine in range(MACHINES):
            frames[start - CONTEXT: start + 8, machine] += shared if together else random.normal(size=FRAME)
            labels[start: start + 8, machine] = label if together else float(random.random() < 0.5)
    return frames, labels


def test_near_copies_inside_one_wait_make_the_waits_bank_choose_the_strongest_strength() -> None:
    life = lived([standing_hour(1, together=False), standing_hour(2, together=False)])
    picks = life.picks["waits/now"]
    assert picks[-1] > picks[:-1].sum()


def test_machines_waiting_together_on_one_label_stay_in_one_time_group_so_the_refit_leans_strong_while_the_waits_bank_is_fooled() -> None:
    life = create_choice(("now",), seed=3, context=CONTEXT, every=10, cap=CAP_SMALL)
    for seed in (3, 4):
        run_hour(life, *standing_hour(seed, together=True))
    refits, banked = life.picks["refit/now"], life.picks["waits/now"]
    assert refits[-1] > refits[0] + refits[1]
    assert banked[0] > 10 * banked[-1]


def test_every_forecast_stays_between_zero_and_one_even_where_a_line_would_leave_it() -> None:
    frames, labels = made_hour(5)
    frames[SECONDS // 2:] *= 6.0
    life = lived([made_hour(4), (frames, labels)])
    for name, kept in life.forecasts.items():
        found = np.concatenate([k[np.isfinite(k)] for k in kept])
        assert found.min() >= 0.0 and found.max() <= 1.0, name
        assert (found == 0.0).any() or (found == 1.0).any() or name == "plain", name


def test_fits_on_labels_that_never_vary_are_counted_apart_from_the_strength_picks() -> None:
    frames, labels = made_hour(1)
    ones = np.where(np.isfinite(labels), 1.0, np.nan)
    life = lived([(frames, ones)])
    asked = np.isfinite(ones) & (np.arange(SECONDS)[:, None] >= CONTEXT - 1)
    asked[SECONDS - 8:] = False
    assert int(life.picks["waits/now"].sum()) == 0 and int(life.picks["refit/now"].sum()) == 0
    assert life.flat["waits/now"] == 3 * int(asked.any(axis=1).sum())
    assert life.flat["refit/now"] == sum(1 for t in range(EVERY_SMALL, SECONDS, EVERY_SMALL))


@pytest.mark.parametrize("cut", [1, 2])
def test_a_life_saved_and_loaded_between_hours_gives_the_same_as_one_run(tmp_path: Path, cut: int) -> None:
    hours = [made_hour(1), made_hour(2), made_hour(3)]
    whole = lived(hours)
    first = small_life()
    for frames, labels in hours[:cut]:
        run_hour(first, frames, labels)
    save_choice(first, tmp_path / "state")
    resumed = load_choice(tmp_path / "state", hours[:cut])
    for frames, labels in hours[cut:]:
        run_hour(resumed, frames, labels)
    for name in whole.forecasts:
        for h in range(3):
            assert np.array_equal(whole.forecasts[name][h], resumed.forecasts[name][h], equal_nan=True), (name, h)
    for name in whole.picks:
        assert np.array_equal(whole.picks[name], resumed.picks[name])
    assert whole.flat == resumed.flat and whole.total == resumed.total and whole.count == resumed.count
    for kind in whole.kinds:
        assert whole.banks[kind].groups == resumed.banks[kind].groups
        assert whole.banks[kind].misses == resumed.banks[kind].misses
    assert not any(p.suffix == ".pkl" for p in tmp_path.rglob("*"))


def test_waits_that_overlap_in_time_on_different_machines_always_share_a_group() -> None:
    random = np.random.default_rng(9)
    times: list[int] = []
    waits: list[int] = []
    for wait in range(80):
        start, length = int(random.integers(0, 2000)), int(random.integers(3, 25))
        times.extend(range(start, start + length))
        waits.extend([wait] * length)
    found = time_folds(np.array(times), np.array(waits), 5)
    spans = {w: (min(t for t, v in zip(times, waits, strict=True) if v == w), max(t for t, v in zip(times, waits, strict=True) if v == w)) for w in range(80)}
    fold = {w: int(found[waits.index(w)]) for w in range(80)}
    for a in range(80):
        for b in range(80):
            if spans[a][0] <= spans[b][1] and spans[b][0] <= spans[a][1]:
                assert fold[a] == fold[b]
    assert len(set(fold.values())) >= 2
