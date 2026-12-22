"""Artificial clock fixtures only. The trial imports complete measured records."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import flight_impulse as fi
from scripts.context_replay import issue, verify
from scripts.dynamics_trial import Bank, Dynamics
from scripts.flight_context import Context
from scripts.impulse_data import imu_at
from scripts.impulse_trial import passes, signals as audit_signals
from scripts.inertial_stream import Stream, Windows


def signals(n: int = 500) -> dict:
    t = np.arange(n, dtype=np.int64) * 5000
    data: dict[str, np.ndarray] = {
        k: np.zeros(n, dtype=np.int64)
        for k in ("accelerometer_timestamp_relative", "gyro_clipping", "accelerometer_clipping")
    }
    data["timestamp"] = t
    for i in range(3):
        data[f"gyro_rad[{i}]"] = np.zeros(n)
        data[f"accelerometer_m_s2[{i}]"] = np.full(n, -9.81 if i == 2 else 0.0)
    return data


def test_availability_and_frame() -> None:
    d = signals()
    t = d["timestamp"]
    q = dict(timestamp=t, **{f"q[{i}]": np.full(len(t), float(i == 0)) for i in range(4)})
    x, ok = imu_at(d, q, t)
    assert ok.all() and x.abs().max() < 1e-5
    d["accelerometer_m_s2[2]"][80:] = -12
    d["accelerometer_timestamp_relative"][80:] = 5000
    d["gyro_rad[0]"][80:] = 2.0
    x, ok = imu_at(d, q, t)
    assert x[80, 2] == -2 and abs(x[80, 4]) < 1e-5
    assert x[81, 4].item() == pytest.approx(2.19, abs=1e-5)
    d["accelerometer_clipping"][82] = 1
    _, ok = imu_at(d, q, t)
    assert not ok[83]
    d["timestamp"][20] = d["timestamp"][19]
    with pytest.raises(ValueError):
        imu_at(d, q, t)


def test_no_future_sensor_or_target_dependency() -> None:
    w = Windows(torch.randn(4, 41, 6), torch.randn(4, 20, 12), torch.empty(0))
    p = fi.cues(w.series[:, :21], w.sensor)
    w.series[:, 21:] = 800
    assert torch.equal(p, fi.cues(w.series[:, :21], w.sensor))
    with pytest.raises(ValueError):
        fi.cues(w.series, w.sensor)
    with pytest.raises(ValueError):
        fi.cues(w.series[:, :21], w.sensor[:, :19])
    net = fi.Impulse("motion").eval()
    idx = torch.tensor([0, 1, 0, 0])
    x = torch.randn(4, 174)
    assert torch.equal(net(torch.cat([x, p], 1), idx)[0], net(torch.cat([x, -p], 1), idx)[0])


def test_stream_matches_offline_and_rejects_shifted_instruments(tmp_path: Path) -> None:
    w = torch.randn(121, 6)[torch.arange(5)[:, None] * 20 + torch.arange(41)]
    b = Bank(w, torch.empty(0), ["a"] * 5)
    prefix = Bank(w[:, :21], torch.empty(0), b.flights)
    enc = Dynamics().eval().requires_grad_(False)
    net = fi.Impulse("impulse").eval().requires_grad_(False)
    models: dict[str, Context] = {"attention": net}
    sensors = torch.randn(5, 20, 12)
    obs = fi.cues(w[:, :21], sensors)
    rows = [r for batch in issue(prefix, enc, models, extra=obs) for r in batch]
    from scripts.train_flight import directions

    for r, actual in zip(rows, directions(w[:, -1, :3]).tolist(), strict=True):
        r["actual"] = actual
    assert (
        verify("sample", b, rows, models, enc, tmp_path, extra=obs)["arms"]["attention"][
            "adaptive"
        ]["n"]
        == 5
    )
    with pytest.raises(ValueError):
        next(issue(prefix, enc, models, extra=obs[1:]))
    old = rows[0]["attention"]
    obs[1:] *= 50
    assert next(issue(prefix, enc, models, extra=obs))[0]["attention"] == old


def test_audit_counts_only_new_climbs_and_separates_retrospective_cues() -> None:
    series = torch.zeros(4, 41, 6)
    sensors = torch.zeros(4, 20, 12)
    series[:3, -1, 1] = 1
    series[2, 20, 1] = 1
    series[[0, 3], 15, 1] = -0.2
    series[1, 25, 1] = 0.2
    sensors[[1, 2, 3], -5:, 4] = 1
    sensors[0, -6, 4] = 8
    stream = Stream(Windows(series, sensors, torch.empty(0)), ["x"] * 4)
    audit = audit_signals(stream)
    assert audit["eligible"] == 3 and audit["starts"] == 2
    assert audit["measurements"] == {
        "velocity": dict(starts=1, falseAlarms=1),
        "imu": dict(starts=1, falseAlarms=1),
        "after": dict(starts=1, falseAlarms=0),
    }


def test_transfer_requires_support_and_both_vehicle_lower_bounds() -> None:
    m = dict(
        n=500,
        correct=450,
        accuracy=0.90,
        macroRecall=0.90,
        changed=dict(n=100, correct=90),
        steady=dict(n=400),
        confusion=torch.eye(7).tolist(),
        predictedClimbs=30,
        climbsCorrect=27,
        climbs=30,
    )
    models: dict[str, dict] = {
        key: dict(fixed=m, adaptive=m, intervals=dict(fixed=[0.9, 1], adaptive=[0.9, 1]))
        for key in fi.RULES
    }
    climbs = {mode: dict(start=dict(correct=9, n=10)) for mode in ("fixed", "adaptive")}
    assert passes("transfer", models, climbs, 10)
    assert not passes("transfer", models, climbs, 9)
    models["impulse"]["intervals"]["fixed"][0] = 0.899
    assert not passes("transfer", models, climbs, 10)
    models["impulse"]["intervals"]["fixed"][0] = 0.9
    climbs["adaptive"]["start"]["correct"] = 8
    assert not passes("transfer", models, climbs, 10)
