from pathlib import Path
import pytest
import torch

from scripts.flight_jepa import MotionJEPA
from scripts.temporal_flight import delayed, features, weights, join, matrix, stress


def test_temporal_features_invariant_to_future_measurements():
    torch.manual_seed(20)
    net = MotionJEPA().eval()
    data = torch.randn(521, 6)
    other = data.clone()
    other[441:] += 12
    a, b = features(net, data, 20), features(net, other, 20)
    for col in (0, 1, 2, 4):
        torch.testing.assert_close(a[col][:22], b[col][:22])
    assert not torch.equal(a[1][22:], b[1][22:])
    assert matrix(a, True).shape[1] > matrix(a, False).shape[1]


def test_feedback_update_is_delayed_and_resets():
    scores = torch.zeros(60, 7)
    labels = torch.full((60,), 3, dtype=torch.long)
    a = delayed(scores, labels)
    labels[3] = 4
    b = delayed(scores, labels)
    torch.testing.assert_close(a[:4], b[:4])
    assert not torch.equal(a[4], b[4])
    assert a[59, 3] > a[0, 3]
    torch.testing.assert_close(b, delayed(scores, labels))
    with pytest.raises(ValueError):
        delayed(scores, labels[:-1])


def test_equal_total_weight_across_sources():
    net = MotionJEPA().eval()
    a = features(net, torch.zeros(100, 6), 1)
    b = features(net, torch.randn(280, 6), 1)
    combined = join([a, b])
    w = weights([a, b])
    assert len(w) == len(combined[0])
    assert w.mean() == pytest.approx(1.0)
    assert w[: len(a[0])].sum() == pytest.approx(w[len(a[0]) :].sum())


def test_stress_requires_every_original_recording(tmp_path: Path):
    with pytest.raises(ValueError, match="90"):
        stress(tmp_path, [])
