from __future__ import annotations

import numpy as np

from src.world.readout_choice import ChoiceLife, chosen_readout, city_scores, create_choice, drawn_moments, inputs_of, run_hour, time_folds, wait_ids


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
    assert int(life.picks["waits/now"].sum()) == int(life.picks["waits/window"].sum()) == 3 * lesson_seconds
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
