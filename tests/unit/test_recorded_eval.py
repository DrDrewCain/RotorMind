import json
from pathlib import Path

import pytest
import torch

from scripts.recorded_eval import EUROC, trajectory
from scripts.score_cases import cases, rate
from scripts.speech_transfer import partition
from scripts.train_recorded_motion import FOLDS


def reference(change_at: int = 401) -> bytes:
    header = "#timestamp p_RS_R_x p_RS_R_y p_RS_R_z q_RS_w q_RS_x q_RS_y q_RS_z v_RS_R_x v_RS_R_y v_RS_R_z".split()
    rows = [",".join(header + ["bias"] * 6)]
    for i in range(401):
        state = [0, 0, 0, 1, 0, 0, 0, 0, 1, 0] if i < change_at else [2, 0, 0, 0, 1, 0, 0, 1, 0, 0]
        rows.append(",".join(map(str, [i * 5_000_000, *state, *([0] * 6)])))
    return "\n".join(rows).encode()


@pytest.mark.parametrize("inertial", [False, True])
def test_one_second_forecast_excludes_every_future_sample(inertial: bool) -> None:
    x, velocity, target, label = trajectory(reference(), inertial=inertial)
    y, v, different, expected = trajectory(reference(201), inertial=inertial)
    assert torch.equal(x, y) and torch.equal(v, velocity)
    assert v.tolist() == [[0.0, 0.0, -1.0]]
    assert label.item() == 6 and expected.item() == 1
    assert target.tolist() == [[0.0, 0.0, 0.0]] and different.tolist() == [[2.0, 0.0, 0.0]]


def test_rotation_applies_to_velocity_target_and_class() -> None:
    _, v, target, label = trajectory(reference(201), inertial=True, yaw=torch.pi / 2)
    assert v[0].tolist() == pytest.approx([-1.0, 0.0, 0.0])
    assert target[0].tolist() == pytest.approx([0.0, 0.0, -2.0])
    assert label.item() == 6


def test_incomplete_or_bad_samples_fail() -> None:
    with pytest.raises(ValueError, match="irregular"):
        trajectory(reference().replace(b"5000000,", b"1000000,", 1))
    with pytest.raises(ValueError, match="quaternions"):
        trajectory(reference().replace(b",1,", b",2,", 1), inertial=True)
    with pytest.raises(ValueError, match="columns"):
        trajectory(reference().replace(b"q_RS_w", b"q_RS_x"))


def test_complete_disjoint_folds() -> None:
    assert sorted(n for _, _, test in FOLDS for n in test) == sorted(EUROC)
    for train, validation, test in FOLDS:
        assert sorted((*train, *validation, *test)) == sorted(EUROC)


def test_speech_split_uses_speaker_identity() -> None:
    speakers = [f"person{i}" for i in range(200)]
    known = {s: partition(s) for s in speakers}
    assert set(known.values()) == {"train", "validation", "test"}
    assert all(known[s] == partition(s) for s in reversed(speakers))


def test_case_integrity_and_unrounded_threshold(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    row = json.dumps(dict(mode="audio", case=34000)) + "\n"
    path.write_text(row * 2)
    with pytest.raises(ValueError, match="repeated"):
        list(cases(path, "audio", 34000, 2, ""))
    path.write_text(row)
    with pytest.raises(ValueError, match="Incomplete"):
        list(cases(path, "audio", 34000, 2, ""))
    assert not rate(89999, 100000)["passed"]
    assert not rate(0, 0)["passed"]
    assert rate(9, 10)["passed"]
