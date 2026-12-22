"""The research front end must apply to the stream as well as validation."""

from pathlib import Path
import json

import pytest
import torch
from torch import nn

from scripts.live_transfer import AcousticPrior
from scripts.voice_transfer import ENCODER_PARENT, Projection
from scripts.world_adapter import DriftLimit, fingerprint


def test_projection_uses_wave_only_and_verifies_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Encoder:
        def __init__(self, path: Path, device: str) -> None:
            self.encoder = nn.Linear(1, 2)

        def __call__(self, wave: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
            return wave[:, :2048]

    monkeypatch.setattr("scripts.live_transfer.SpeechFeatures", Encoder)
    source = dict(step=9, digest="a" * 64, coreStep=12, coreHash="b" * 64, start=31)
    net = Projection().eval()
    digest = fingerprint(net)
    report = dict(source=source, projection=digest, encoder=ENCODER_PARENT)
    (tmp_path / "results.json").write_text(json.dumps(report))
    torch.save(dict(model=net.state_dict(), digest=digest), tmp_path / "projection.pt")
    prior = AcousticPrior(tmp_path, tmp_path / "encoder", "cpu", source)
    b = dict(speech=torch.rand(3, 1), wave=torch.randn(3, 2400), samples=torch.full((3,), 2400))
    a = prior.features(b)
    assert a is not None and not a.requires_grad
    torch.testing.assert_close(a, net(b["wave"][:, :2048]))
    other = prior.features(dict(b, command=torch.arange(3), memory_slots=torch.ones(3)))
    assert other is not None and torch.equal(a, other)
    assert prior.features({"text": torch.zeros(1)}) is None
    with pytest.raises(ValueError, match="wave"):
        prior.features({"speech": b["speech"]})
    with pytest.raises(ValueError, match="source"):
        AcousticPrior(tmp_path, tmp_path / "encoder", "cpu", dict(source, coreStep=13))
    with torch.no_grad():
        next(net.parameters()).zero_()
    torch.save(dict(model=net.state_dict(), digest=digest), tmp_path / "projection.pt")
    with pytest.raises(ValueError, match="projection"):
        AcousticPrior(tmp_path, tmp_path / "encoder", "cpu", source)


def test_bounded_adaptation_preserves_small_steps_and_limits_drift() -> None:
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
        limit = DriftLimit(list(layer.parameters()), 0.1)
        layer.weight.add_(0.01)
        limit.project()
        torch.testing.assert_close(layer.weight, torch.full((1, 2), 0.01))
        for _ in range(4):
            layer.weight.add_(torch.tensor([[4.0, 3.0]]))
            limit.project()
            assert layer.weight.norm().item() == pytest.approx(0.1)
        assert layer.weight[0, 0] > layer.weight[0, 1] > 0


def test_checked_identity_stays_with_validation_while_training_advances(tmp_path: Path) -> None:
    from scripts.live_world import Monitor, Motion
    from scripts.world_adapter import Online

    monitor = Monitor()
    score = {"speech": (325, 360)}
    monitor.checks.append(dict(step=20, digest="a" * 64, score=score))
    online = Online.__new__(Online)
    online.digest = "b" * 64
    online.revision = 22
    online.core = None
    result = monitor.snapshot(online, score, {}, Motion(tmp_path / "missing"), 0, 2)
    assert result["checked"] == 20 and result["checkedDigest"] == "a" * 64
    assert result["step"] == 22 and result["digest"] == "b" * 64
    assert not result["gate"]["ready"] and result["validation"] == score
