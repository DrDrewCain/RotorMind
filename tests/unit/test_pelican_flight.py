from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.flight_jepa import MotionJEPA
from scripts import temporal_flight as tf
from scripts import pelican_flight as pel


def measurements():
    t = np.arange(500, dtype=np.float64) / 100
    pos = np.column_stack((t, t / 2, t / 4))
    return {"len": len(t), "Pos": pos, "Vel": np.diff(pos, axis=0) * 100}


def test_trailing_metres_and_clock():
    x = pel.position(measurements())
    assert x.shape == (97, 6)
    torch.testing.assert_close(x[0], torch.tensor([0.15, 0.0375, -0.075, 1.0, 0.25, -0.5]))


@pytest.mark.parametrize("defect", ["length", "invalid", "velocity", "distance"])
def test_bad_measurement(defect):
    row = measurements()
    if defect == "length":
        row["len"] += 1
    elif defect == "invalid":
        row["Pos"][2] = np.nan
    elif defect == "distance":
        row["Pos"] *= 1000
        row["Vel"] *= 1000
    else:
        row["Vel"][0] *= -1
    with pytest.raises(ValueError):
        pel.position(row)


def test_verify_release_before_parsing(tmp_path: Path):
    bad = tmp_path / "flights.mat"
    bad.write_bytes(b"unverified")
    with pytest.raises(ValueError, match="release"):
        pel.corpus(bad)


def test_prediction_keeps_smoothing_delay_out_of_features():
    # t=1.05, last available measurement at 1.00, target at 2.05.
    model = MotionJEPA().eval()
    x = torch.zeros(100, 6)
    x[40, 3] = 0.9
    x[41, 4] = 0.9
    b = pel.samples(model, x, 20)
    assert b[3].tolist() == [3, 0, 0]
    x[21:40, :] = 2.0
    other = pel.samples(model, x, 20)
    for k in [0, 1, 2, 4]:
        torch.testing.assert_close(b[k][0], other[k][0])
    dense = pel.samples(model, x, 4)
    assert torch.equal(other[3], dense[3][::5])
    torch.testing.assert_close(other[1], dense[1][::5])


def test_late_outcome_cannot_affect_immediate_next_forecast():
    logits = torch.zeros(4, 7)
    y = torch.tensor([3, 1, 0, 0])
    z = torch.tensor([2, 1, 0, 0])
    a = tf.delayed(logits, y, lag=2)
    b = tf.delayed(logits, z, lag=2)
    torch.testing.assert_close(a[:2], b[:2])
    assert a[2].argmax() == 3 and b[2].argmax() == 2
    assert tf.delayed(logits, y)[1].argmax() == 3
    with pytest.raises(ValueError):
        tf.delayed(logits, y, lag=0)


def test_release_requires_every_source_and_unchanged_euroc():
    good = dict(metrics_passed=True, enough_support=True, adaptive={"n": 448})
    keys = [f"pelican-{i:02d}" for i in range(37, 55)]
    assert pel.qualify(good, good, keys)
    assert not pel.qualify(good, dict(good, enough_support=False), keys)
    assert not pel.qualify(good, good, keys[:-1] + [keys[0]])
    assert not pel.qualify(dict(good, adaptive={"n": 447}), good, keys)
    assert not pel.qualify(dict(good, metrics_passed=False), good, keys)
