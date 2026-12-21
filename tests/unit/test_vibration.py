"""Numeric fixtures for inertial clocks, signal bands and ablation isolation."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.flight_impulse import WIDTH
from scripts.flight_vibration import Vibration, features, band_power, WIDTH_EXTRA
from scripts.inertial_stream import arrivals, windows
from scripts.vibration_trial import SPEC, MODES, load_heads
from scripts.recorded_words import digest
from scripts.world_adapter import fingerprint


def test_prefix_is_causal_and_preserves_original_bins() -> None:
    x = torch.randn(601, 14)
    x[:, 12:] = torch.randint(0, 2, (601, 2)).float()
    rpm = torch.zeros(601, 2)
    old = windows(x[:, :12], rpm, 200)
    new = windows(x, rpm, 200)
    assert torch.equal(old.sensor, new.sensor[:, :, :12])
    assert torch.equal(new.sensor[0, :, 12:].reshape(200, 8), x[1:201, 6:])
    y = features(new.sensor)
    x[201:] = 0
    assert y.shape == (2, WIDTH_EXTRA)
    assert torch.equal(y[0], features(windows(x, rpm, 200).sensor)[0])
    with pytest.raises(ValueError):
        features(old.sensor)


def test_power_bands_and_constant_offsets() -> None:
    t = torch.arange(200) / 200
    signal = torch.sin(t * 2 * torch.pi * 30)[None, :, None]
    for n in (50, 100, 200):
        power = band_power(signal[:, -n:])
        assert power.shape == (1, 1, 5)
        assert power.argmax() == 3
        assert torch.allclose(power, band_power(signal[:, -n:] + 12), atol=1e-5)
        assert not band_power(torch.zeros_like(signal[:, -n:])).any()


def test_clocks_and_signals_are_separate() -> None:
    prefix = torch.randn(4, 174 + 7 * WIDTH)
    rates = torch.randint(0, 2, (4,))
    x = torch.randn(4, 20, 92)
    raw = x[:, :, 12:].view(4, 20, 10, 8)
    raw[..., 6:] = 1
    a = features(x)
    raw[..., :6] *= 5
    b = features(x)
    raw[:, :, ::2, 6:] = 0
    c = features(x)
    for arm in ("blind", "clock", "spectrum"):
        net = Vibration(arm).eval()
        aa, bb, cc = [net(torch.cat([prefix, h], 1), rates)[0] for h in (a, b, c)]
        assert torch.equal(aa, bb) == (arm != "spectrum")
        assert torch.equal(bb, cc) == (arm == "blind")


def test_sample_holds_are_visible_without_indices() -> None:
    indices = np.array([33, 33, 35, 35, 36], dtype=np.int64)
    assert arrivals(indices).flatten().tolist() == [0, 0, 1, 0, 1]
    assert torch.equal(arrivals(indices), arrivals(indices + 7050))
    with pytest.raises(ValueError):
        arrivals(np.empty(0))
    with pytest.raises(ValueError):
        features(torch.full((2, 20, 92), 2.0))


def test_lock_rejects_changed_model_or_training_ledger(tmp_path: Path) -> None:
    source = tmp_path / "sources.json"
    ledger = tmp_path / "train.json"
    for p in (source, ledger):
        p.write_text("{}")
    arms = {}
    for k in MODES:
        folder = tmp_path / k
        folder.mkdir()
        net = Vibration(k)
        target = folder / "vibration.pt"
        torch.save(net.state_dict(), target)
        arms[k] = dict(sha=digest(target), hash=fingerprint(net))
    lock = dict(policy=digest(SPEC), sources=digest(source), train=digest(ledger), arms=arms)
    loaded = load_heads(tmp_path, lock)
    assert set(loaded) == set(MODES)
    assert all(
        not n.training and not any(p.requires_grad for p in n.parameters()) for n in loaded.values()
    )
    ledger.write_text('{"other": true}')
    with pytest.raises(ValueError, match="trial lock"):
        load_heads(tmp_path, lock)
    ledger.write_text("{}")
    (tmp_path / "spectrum/vibration.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Altered checkpoint"):
        load_heads(tmp_path, lock)
