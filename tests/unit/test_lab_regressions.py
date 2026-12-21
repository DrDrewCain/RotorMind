"""Check live HTTP disconnects, checkpoint replay and optional pinned robot recordings."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from scripts import live_sensors, model_gallery, robot_data, robot_lab, sensor_audit, training_monitor
from scripts.train_camera import CameraHead
from src.continual.camera_readout import CHANNELS, LATENT
from src.continual.robot_world import World
from src.continual.sensor_stream import SONAR, WRENCH, Frame, SensorModel, Stream
from src.evaluation.metrics import compute_calibration_error
from src.model.normalization import RMSNorm


@pytest.mark.parametrize("disconnect", [ConnectionResetError, BrokenPipeError])
def test_abandoned_response_closes_connection_only_on_disconnect(disconnect: type[OSError]) -> None:
    room = robot_lab.Room(World(SensorModel(SONAR)))
    handlers = [
        (live_sensors.LocalHandler, "send", (b"{}", "application/json")),
        (training_monitor.MonitorHandler, "send", (b"{}", "application/json")),
        (model_gallery.handler(dict), "send", (b"{}", "application/json")),
        (robot_lab.handler(room, b""), "validated", (200, "test", b"{}")),
    ]
    for handler, method, args in handlers:
        peer = Mock(close_connection=False, local_fonts=False)
        send = getattr(handler, method)
        send(peer, *args)
        assert peer.close_connection is False
        peer.wfile.write.side_effect = disconnect
        send(peer, *args)
        assert peer.close_connection is True
        peer.wfile.write.side_effect = OSError("unexpected write failure")
        with pytest.raises(OSError, match="unexpected write failure"):
            send(peer, *args)


def test_session_and_raw_model_load_through_the_same_checkpoint_reader(tmp_path: Path) -> None:
    stream = Stream(SensorModel(SONAR))
    stream.ingest(Frame(0, (1.,) * 24, "Move-Forward"))
    assert stream.active.revision > 0
    path = tmp_path / "checkpoint.json"
    for state in (stream.active.state(), sensor_audit.snapshot(stream)):
        path.write_text(json.dumps(state))
        assert sensor_audit.load_model(path).state() == stream.active.state()
        assert robot_lab.load_model(path).state() == stream.active.state()
    path.write_text(json.dumps(dict(sensor_audit.snapshot(stream), last_seq=9)))
    with pytest.raises(ValueError, match="last frame"):
        sensor_audit.load_model(path)


@pytest.mark.parametrize("source", [SONAR, WRENCH])
def test_pinned_recordings_replay_and_reject_altered_measurements(source: str) -> None:
    folder = robot_data.ROOT
    required = [folder / robot_data.ARCHIVES[source][0]]
    if source == SONAR:
        required.append(folder / "readout.json")
    if not all(p.is_file() for p in required):
        pytest.skip("Local robot recordings are optional. See ROBOT_LAB.md")
    base, frames = robot_data.load(source)
    monitor = sensor_audit.Monitor(Stream(base), True)
    for frame in frames:
        monitor.accept(frame)
    report = json.loads(json.dumps(monitor.audit(), allow_nan=False))
    assert report["metrics"]["frames"] == len(frames) > 2000
    assert report["metrics"]["updates"] > 0
    assert report["metrics"]["gaps"] == 0
    assert report["final"]["frozen"] == base.state()
    sensor_audit.verify(report)
    report["events"][0]["sensors"][0] += .25
    with pytest.raises(ValueError, match="does not reproduce"):
        sensor_audit.verify(report)


def test_camera_projection_matches_full_normalization() -> None:
    rng = torch.Generator().manual_seed(1218)
    hidden = torch.randn(2 * LATENT, generator=rng)
    rows = torch.randn(5, 2 * LATENT, generator=rng)
    head = CameraHead(hidden, RMSNorm(len(hidden)), rows)
    inputs = torch.randn(12, CHANNELS, generator=rng)
    with torch.no_grad():
        full = hidden.repeat(len(inputs), 1)
        full[:, -LATENT:] += head.encoder(inputs)
        torch.testing.assert_close(head(inputs), head.norm(full) @ rows.T, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.from_numpy(head.export()["head"]), rows[:, -LATENT:].T)


def test_calibration_error_on_known_probabilities_and_empty_batches() -> None:
    probs = torch.tensor([[.8, .2], [.2, .8], [.9, .1], [.1, .9]])
    labels = torch.tensor([0, 0, 0, 1])
    assert compute_calibration_error(probs, labels, num_bins=2) == pytest.approx(.1, abs=1e-6)
    with pytest.raises(ValueError):
        compute_calibration_error(probs[:0], labels[:0])
    with pytest.raises(ValueError):
        compute_calibration_error(probs, labels, num_bins=0)
