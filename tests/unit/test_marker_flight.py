from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.marker_flight import (
    MEMBERS,
    confidence,
    marker_groups,
    qualify,
    segments,
    verify_member,
)


def path(n: int = 800) -> np.ndarray:
    seconds = np.arange(n)[:, None, None] / 100
    return np.asarray(seconds * np.array([2000, -1000, 500]) + np.zeros((1, 4, 3)))


def test_measured_speed_has_correct_units_and_rotation_and_no_lookahead() -> None:
    x = path()
    [(start, b)] = segments(x, 100)
    assert start == 0
    assert len(b) == len(x) // 5 - 3
    torch.testing.assert_close(b[:, 3:], torch.tensor([2.0, 0.5, 1.0]).expand(len(b), -1))
    x[316:] += 800
    [(start, changed)] = segments(x, 100)
    assert torch.equal(changed[:61], b[:61])
    assert not torch.equal(changed[61], b[61])


def test_occlusion_splits_the_entire_constellation() -> None:
    x = path()
    x[315, 2, 0] = np.nan
    pieces = list(segments(x, 100))
    assert [i for i, _ in pieces] == [0, 316]
    assert sum(len(t) for _, t in pieces) < len(path()) // 5 - 3
    assert all(t.isfinite().all() for _, t in pieces)
    assert not list(segments(path(215), 100))


def test_identity_and_marker_validation() -> None:
    labels = ["Dron" + str(i) for i in range(4)]
    assert list(marker_groups(labels, 1)) == ["single"]
    birds = [f"{k}:{name}" for k in ["A", "B"] for name in labels]
    assert marker_groups(birds + ["*3"], 2) == {"A": [0, 1, 2, 3], "B": [4, 5, 6, 7]}
    for invalid in (birds[:-1], birds + [birds[0]], labels):
        with pytest.raises(ValueError):
            marker_groups(invalid, 2)
    with pytest.raises(ValueError):
        list(segments(path(), 19))


def test_reject_simulation_and_damaged_capture(tmp_path: Path) -> None:
    file = tmp_path / "wrong"
    file.write_bytes(b"broken")
    with pytest.raises(ValueError, match="real DPJAIT"):
        verify_member("Simulated_Data/R01_D2/R01_D2.c3d", file)
    with pytest.raises(ValueError, match="Unverified"):
        verify_member(next(iter(MEMBERS)), file)


def test_clustered_uncertainty_and_release_gate() -> None:
    rows = [dict(file="R1/A/0", actual=1, adaptive=1), dict(file="R1/B/0", actual=2, adaptive=1)]
    assert confidence(rows) == []
    assert confidence(rows + [dict(file="R2/A/0", actual=0, adaptive=0)]) == [0.5, 1.0]
    scores = dict(enough_support=True, metrics_passed=True)
    manifest = {k: dict(drones=[dict(forecasts=100)]) for k in MEMBERS}
    assert qualify(scores, manifest)
    assert not qualify(scores | dict(enough_support=False), manifest)
    assert not qualify(scores | dict(metrics_passed=False), manifest)
    manifest.pop(next(iter(manifest)))
    assert not qualify(scores, manifest)
