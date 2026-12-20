from __future__ import annotations

import numpy as np

from src.world.life_scores import brier_parts, falls_still, pooled, score_table, worth_using


def test_brier_parts_sum_squared_errors_and_count_moments_per_hour_and_city() -> None:
    forecast = np.full((2, 3, 4, 2), np.nan)
    labels = np.full((2, 3, 4, 2), np.nan)
    forecast[0, 1, 2, 0], labels[0, 1, 2, 0] = 0.25, 1.0
    forecast[0, 1, 3, 1], labels[0, 1, 3, 1] = 0.5, 0.0
    forecast[1, 2, 0, 0], labels[1, 2, 0, 0] = 0.9, 1.0
    labels[1, 0, 0, 0] = 1.0
    sums, counts = brier_parts(forecast, labels)
    assert sums.shape == counts.shape == (2, 3)
    assert np.isclose(sums[0, 1], 0.75 ** 2 + 0.25) and counts[0, 1] == 2
    assert np.isclose(sums[1, 2], 0.01) and counts[1, 2] == 1 and counts[1, 0] == 0


def test_a_city_s_score_pools_every_asked_moment_of_the_scored_hours() -> None:
    sums = np.array([[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]])
    counts = np.array([[4, 4], [2, 8], [1, 1]])
    assert np.allclose(pooled(sums, counts, (0, 1)), [4.0 / 6, 6.0 / 12])


def test_worth_using_means_no_more_than_a_hundredth_behind_the_best_simple_learner() -> None:
    assert worth_using(0.205, {"now/ridge": 0.21, "plain": 0.196})
    assert not worth_using(0.2061, {"now/ridge": 0.21, "plain": 0.196})


def test_still_falling_needs_the_interval_of_the_mean_slope_over_cities_below_zero() -> None:
    hours = np.arange(10)
    falling = np.stack([0.05 - 0.002 * hours + 0.0003 * np.sin(hours + c) for c in range(9)], axis=1)
    flat = np.stack([0.05 + 0.001 * np.sin(hours * (c + 1)) for c in range(9)], axis=1)
    slope, low, high = falls_still(falling, draws=2000, seed=0)
    assert np.isclose(slope, -0.002, atol=2e-4) and high < 0
    slope, low, high = falls_still(flat, draws=2000, seed=0)
    assert low < 0 < high


def test_the_score_table_ranks_the_versions_by_their_latent_ridge_over_the_scored_hours() -> None:
    random = np.random.default_rng(0)
    labels = np.where(random.random((3, 2, 6, 2)) < 0.5, (random.random((3, 2, 6, 2)) < 0.4).astype(float), np.nan)
    good = np.where(np.isfinite(labels), np.clip(np.nan_to_num(labels) * 0.8 + 0.1, 0, 1), np.nan)
    poor = np.where(np.isfinite(labels), 0.5, np.nan)
    late = good.copy()
    late[0] = np.where(np.isfinite(labels[0]), 1 - np.nan_to_num(labels[0]), np.nan)
    table = score_table({"A": {"latent/ridge": poor}, "B": {"latent/ridge": late}, "untrained": {"latent/ridge": good, "plain": poor}}, labels, (1, 2))
    assert table.choice == "B"
    assert np.isclose(table.versions["A"]["latent/ridge"].mean, 0.25)
    assert len(table.versions["B"]["latent/ridge"].by_hour) == 3
    assert table.versions["B"]["latent/ridge"].by_hour[0][0] > 0.5
    assert len(table.versions["untrained"]["plain"].cities) == 2
