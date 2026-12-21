from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.flight_exposure import sample_batch, strata
from scripts.px4_instruments import align_training, complete_windows


def log():
    t = np.arange(0, 3000001, 5000)
    data = {"local_quality_timestamp_us": t}
    for k in ("v_xy_valid", "v_z_valid", "vxy_reset_counter", "vz_reset_counter"):
        data["local_quality_" + k] = np.ones(len(t), dtype=np.uint8)
    for key, x in {
        "velocity": [2, 1, -3],
        "angular_velocity": [0, 1, 0],
        "attitude": [2**-0.5, 0, 0, 2**-0.5],
        "acceleration": [1, 0, -9.81],
    }.items():
        data[key + "_value"] = np.tile(np.array(x, dtype=np.float32), (len(t), 1))
        data[key + "_timestamp_us"] = t
    return data


def test_earth_frame_conversion_and_causality():
    data = log()
    t = data["local_quality_timestamp_us"]
    x, valid = align_training(data, t)
    assert valid.all()
    torch.testing.assert_close(
        x[0],
        torch.tensor([1.0, 3.0, -2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        atol=1e-5,
        rtol=0,
    )
    a = complete_windows(x, valid)
    assert len(a.series) == 11 and not a.rpm.any()
    for k in ("velocity", "angular_velocity", "acceleration"):
        data[k + "_value"][201:] += 23.0
    b = complete_windows(*align_training(data, t))
    assert torch.equal(a.sensor[0], b.sensor[0])
    assert torch.equal(a.series[0, :21], b.series[0, :21])
    assert not torch.equal(a.series[0, -1], b.series[0, -1])


def test_missing_readings_resets_and_clock():
    data = log()
    t = data["local_quality_timestamp_us"]
    data["local_quality_vxy_reset_counter"][250:] += 1
    assert len(complete_windows(*align_training(data, t)).series) == 0
    data = log()
    data["angular_velocity_timestamp_us"] = t[1:]
    data["angular_velocity_value"] = data["angular_velocity_value"][1:]
    data["local_quality_v_z_valid"][599] = 0
    data["acceleration_value"][201, 0] = np.nan
    _, ok = align_training(data, t)
    assert not ok[[0, 201, 599]].any()
    data["attitude_timestamp_us"] = t[::-1]
    with pytest.raises(ValueError):
        align_training(data, t)


def test_strata_require_a_late_change_and_preserve_source_mix():
    s = torch.zeros(5, 41, 6)
    s[1, 31:, 1] = 0.35
    s[2, 30:, 1] = 0.8
    s[3, 35:, 0] = 0.8
    s[4, 20:, 1] = 0.9
    pools = strata(s)
    assert [x.tolist() for x in pools] == [[3], [1]]
    a = sample_batch([pools] * 3, [5] * 3, True, torch.Generator().manual_seed(19))
    assert [len(i) for i in a] == [64, 64, 32]
    for i in a:
        n = len(i) // 8
        assert (i[-n:] == 1).all() and (i[-2 * n : -n] == 3).all()


def test_trace_attestation_requires_unique_complete_keys(tmp_path):
    import json
    from scripts.exposure_trial import verify_keys
    from scripts.recorded_words import digest

    path = tmp_path / "training.keys"
    keys = [b"a" * 32, b"b" * 32]

    def register(value):
        path.write_bytes(value)
        (tmp_path / "training.json").write_text(
            json.dumps(dict(keys=digest(path), px4=dict(records=dict(f=dict(distinct=2)))))
        )

    register(b"".join(keys))
    assert verify_keys(tmp_path) == set(keys)
    path.write_bytes(b"c" * 64)
    with pytest.raises(ValueError):
        verify_keys(tmp_path)
    for bad in [keys[0] * 2, b"broken"]:
        register(bad)
        with pytest.raises(ValueError):
            verify_keys(tmp_path)


def test_stream_matches_all_three_decisions_and_rejects_stale_ticks():
    from scripts.body_attitude import pooled_forecast
    from scripts.flight_dynamics import Dynamics
    from scripts.flight_observer import PoolObserver
    from scripts.inertial_stream import Stream, Windows
    from scripts.instrument_motion import encode, Forecast

    gen = torch.Generator().manual_seed(613)
    trace = torch.randn(241, 6, generator=gen)
    h = trace[torch.arange(12)[:, None] * 20 + torch.arange(21)]
    s = torch.randn(12, 20, 12, generator=gen)
    net, model = Dynamics().eval(), Forecast("rotor").eval()
    w = Windows(h, s, torch.empty(0))
    base, gradient, adaptive = pooled_forecast(Stream(w, ["one"] * 12), encode(w, net), model)
    online = PoolObserver(net, model)
    for i in range(12):
        tick = online.issue(i, h[i], s[i])
        assert tick["updates"] == i
        assert tick["fixed"] == base[i].tolist()
        assert tick["gradient"] == int(gradient[i])
        assert tick["forecast"][-1] == int(adaptive[i])
        with pytest.raises(ValueError):
            online.issue(i, h[i], s[i])
    with pytest.raises(ValueError):
        online.issue(12, h[0], s[0])
    assert online.issue(16, h[0], s[0])["updates"] == 0
