from __future__ import annotations

import numpy as np
import torch

from src.world.life_readouts import (CLOSED_CAP, Readouts, create_readouts, forecast_names, join_simple, labelled, net_learn, net_moments, net_output, pca_of,
                                     plain_now, pool_times, refit_moments, ridge_fit, ridge_forecast, table_now)

CPU = torch.device("cpu")


def small() -> tuple[list[int], dict[str, int]]:
    return [3, 4], {"latent": 4, "now": 5, "window": 20, "pca": 6}


def readouts() -> Readouts:
    seeds, sizes = small()
    return create_readouts(("latent", "now", "window", "pca"), sizes, seeds, 3, 50, 8, True, torch.float64, CPU)


def test_every_learner_has_a_ridge_and_a_network_forecast_beside_the_plain_rate_and_the_table() -> None:
    assert forecast_names(("latent", "now"), True) == ["latent/ridge", "latent/net", "now/ridge", "now/net", "plain", "table"]
    seeds, sizes = small()
    made = create_readouts(("latent", "now", "window", "pca"), sizes, seeds, 3, 50, 8, True, torch.float64, CPU)
    assert set(made.forecasts) == set(forecast_names(("latent", "now", "window", "pca"), True))
    assert made.forecasts["plain"][0].shape == (2, 50, 3) and np.isnan(made.forecasts["plain"][0]).all()
    assert made.nets["window"]["0.w"].shape == (2, 20, 8) and made.nets["window"]["1.w"].shape == (2, 8, 1)
    assert not torch.equal(made.nets["now"]["0.w"][0], made.nets["now"]["0.w"][1])


def test_refits_draw_up_to_their_cap_of_distinct_labelled_moments_and_nets_draw_a_batch_from_every_start() -> None:
    random = np.random.default_rng(0)
    labels = np.where(random.random((2, 40, 3)) < 0.3, (random.random((2, 40, 3)) < 0.5).astype(float), np.nan)
    every = labelled(labels[0])
    assert np.isfinite(labels[0][every[:, 0], every[:, 1]]).all() and len(every) == int(np.isfinite(labels[0]).sum())
    drawn = refit_moments(labels[0], 10, np.random.default_rng(1))
    assert len(drawn) == 10 and len({tuple(r) for r in drawn.tolist()}) == 10 and np.isfinite(labels[0][drawn[:, 0], drawn[:, 1]]).all()
    assert len(refit_moments(labels[0], 10 ** 6, np.random.default_rng(1))) == len(every)
    batch = net_moments(labels, 7, [np.random.default_rng(2), np.random.default_rng(3)])
    assert batch is not None and batch.shape == (2, 7, 2)
    assert all(np.isfinite(labels[s][batch[s, :, 0], batch[s, :, 1]]).all() for s in range(2))
    empty = labels.copy()
    empty[1] = np.nan
    assert net_moments(empty, 7, [np.random.default_rng(2), np.random.default_rng(3)]) is None


def test_pool_rows_know_their_time_in_the_life() -> None:
    pieces = [(0, 0, 4, 0), (0, 10, 4, 4), (2, 0, 6, 8)]
    assert pool_times(pieces, 20).tolist() == [0, 1, 2, 3, 10, 11, 12, 13, 40, 41, 42, 43, 44, 45]


def test_a_ridge_stands_in_with_the_plain_rate_until_its_first_fit_and_counts_flat_fits_apart() -> None:
    made = readouts()
    made.plain[0] = [3.0, 4.0]
    features = np.random.default_rng(0).normal(size=(5, 4))
    assert np.allclose(ridge_forecast(made, "latent", 0, features), 0.75)
    assert np.allclose(ridge_forecast(made, "latent", 1, features), 0.5)
    times, waits = np.arange(60), np.repeat(np.arange(12), 5)
    xs = np.random.default_rng(1).normal(size=(60, 4))
    ys = (xs[:, 0] > 0).astype(float)
    fit = ridge_fit(made, "latent", xs, ys, times, waits)
    assert fit is not None and int(made.picks["latent"].sum()) == 1 and made.flat["latent"] == 0
    made.fits["latent"][0] = fit
    found = ridge_forecast(made, "latent", 0, 50 * xs)
    assert found.min() == 0.0 and found.max() == 1.0
    ridge_fit(made, "latent", xs, np.ones(60), times, waits)
    assert int(made.picks["latent"].sum()) == 1 and made.flat["latent"] == 1


def test_the_running_pca_finds_the_leading_directions_of_the_windows() -> None:
    random = np.random.default_rng(0)
    basis = np.linalg.qr(random.normal(size=(40, 3)))[0]
    windows = (random.normal(size=(300, 3)) * [9.0, 5.0, 3.0]) @ basis.T + 0.01 * random.normal(size=(300, 40)) + 2.0
    mean, directions = pca_of(windows, 3, np.random.default_rng(1))
    assert np.allclose(mean, windows.mean(axis=0))
    assert np.allclose(directions.T @ directions, np.eye(3), atol=1e-8)
    exact = np.linalg.svd(windows - windows.mean(axis=0), full_matrices=False)[2][:3].T
    assert np.allclose(np.abs(np.linalg.svd(exact.T @ directions, compute_uv=False)), 1.0, atol=1e-6)
    padded = pca_of(windows[:2], 3, np.random.default_rng(1))[1]
    assert padded.shape == (40, 3)


def test_each_start_s_network_learns_its_own_labels_with_a_squared_error_and_a_sigmoid() -> None:
    made = readouts()
    random = np.random.default_rng(0)
    x = torch.tensor(random.normal(size=(2, 32, 5)))
    y = torch.stack([(x[0, :, 0] > 0).double(), (x[1, :, 1] > 0).double()])
    before = ((net_output(made.nets["now"], x) - y) ** 2).mean(dim=1)
    for _ in range(300):
        made.steps += 1
        net_learn(made, "now", x, y, 3e-2)
    after = ((net_output(made.nets["now"], x) - y) ** 2).mean(dim=1)
    assert (after < 0.5 * before).all()
    found = net_output(made.nets["now"], x)
    assert float(found.min()) > 0.0 and float(found.max()) < 1.0


def test_the_plain_rate_and_the_table_learn_only_what_has_joined() -> None:
    made = readouts()
    assert np.allclose(plain_now(made), 0.5)
    signal = np.array([[1, 0, 1], [0, 0, 1]])
    closed = np.array([[3, 50, 3], [0, 1, 2]])
    labels = np.array([[1.0, 0.0, np.nan], [np.nan, np.nan, 1.0]])
    join_simple(made, labels, signal, closed)
    assert np.allclose(plain_now(made), [0.5, 1.0])
    found = table_now(made, signal, closed)
    assert np.isclose(found[0, 0], (1.0 + 0.5) / (1 + 1)) and np.isclose(found[0, 1], (0.0 + 0.5) / (1 + 1))
    assert np.isclose(found[0, 2], found[0, 0])
    assert np.isclose(found[1, 0], 1.0) and np.isclose(found[1, 2], (1.0 + 1.0) / 2)
    assert made.table is not None and made.table[0, 1, 0, CLOSED_CAP] == 1.0


def test_a_refit_keeps_machines_waiting_together_in_one_time_group_so_shared_labels_do_not_fool_it() -> None:
    random = np.random.default_rng(4)
    rows, times, waits, labels = [], [], [], []
    for wait in range(60):
        place, label = random.normal(size=6), float(random.random() < 0.5)
        for machine in range(3):
            for second in range(4):
                rows.append(place + 1e-3 * random.normal(size=6))
                times.append(wait * 10 + second)
                waits.append(wait * 3 + machine)
                labels.append(label)
    picks = []
    for seed in range(5):
        order = np.random.default_rng(seed).permutation(len(rows))[:400]
        made = readouts()
        ridge_fit(made, "now", np.array(rows)[order], np.array(labels)[order], np.array(times)[order], np.array(waits)[order])
        picks.append(int(np.argmax(made.picks["now"])))
    assert min(picks) >= 2


def test_the_running_pca_reaches_the_leading_directions_of_a_slowly_falling_spectrum() -> None:
    random = np.random.default_rng(2)
    basis = np.linalg.qr(random.normal(size=(200, 200)))[0]
    windows = (random.normal(size=(300, 200)) / np.sqrt(np.arange(1, 201))) @ basis.T
    exact = np.linalg.svd(windows - windows.mean(axis=0), full_matrices=False)[2][:3].T
    directions = pca_of(windows, 3, np.random.default_rng(1))[1]
    assert np.allclose(np.abs(np.linalg.svd(exact.T @ directions, compute_uv=False)), 1.0, atol=1e-3)
