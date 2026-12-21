from pathlib import Path
from zipfile import ZipInfo

import pytest
import torch

from scripts.fetch_rotor_audio import download, take_number
from scripts.rotor_presence import aggregate, crop, passed, replay, verify_ranges
from scripts.world_adapter import fingerprint


def example(aircraft: int, group: str) -> list[dict]:
    return [dict(aircraft=aircraft, group=group, speech=i >= 5) for i in range(10)]


def test_adaptation_waits_until_the_entire_position_has_been_scored():
    net = torch.nn.Linear(4, 1)
    before = fingerprint(net)
    rows = example(14, "A") + example(14, "B") + example(15, "A")
    x = torch.arange(120).float().reshape(30, 4) / 100
    a = replay(net, x, rows)
    b = replay(net, x, [dict(r, speech=True) for r in rows[:10]] + rows[10:])
    assert all(u["adaptive"] == v["adaptive"] for u, v in zip(a[:10], b[:10], strict=True))
    assert a[10]["before"] == a[0]["after"] != b[10]["before"]
    assert a[20]["before"] == b[20]["before"] == fingerprint(net) == before
    assert a == replay(net, x, rows)


@pytest.mark.parametrize(
    "rows", [example(14, "A") * 2, example(15, "A") + example(14, "A"), example(14, "A")[:-1]]
)
def test_rejects_repeated_positions_aircraft_reentry_and_missing_feedback(rows):
    with pytest.raises(ValueError):
        replay(torch.nn.Linear(2, 1), torch.ones(len(rows), 2), rows)


def test_preserves_rejection_support_and_regression_requirements():
    yes = dict(speech=True, adaptive=0.9, fixed=0.85, energy=0)
    no = dict(speech=False, adaptive=0.01, fixed=0.01, energy=1)
    assert not passed(aggregate([yes] * 99 + [no] * 100))
    assert passed(aggregate([yes] * 100 + [no] * 100))
    assert not passed(aggregate([yes] * 99 + [dict(yes, adaptive=0.2)] + [no] * 100))
    assert not passed(aggregate([yes] * 100 + [no] * 98 + [dict(no, fixed=0.6, adaptive=0.6)] * 2))


def test_takes_use_recording_number_even_when_labeled_as_a_sequence():
    assert take_number(ZipInfo("S/230418_0035_sekwencja.WAV")) == 35
    assert take_number(ZipInfo("S/230418_0034.WAV")) == 34


def test_truncated_wrong_and_out_of_range_data_fail_closed(tmp_path: Path):
    with pytest.raises(ValueError):
        crop(b"PK", "audio.wav", 0)
    with pytest.raises(ValueError):
        download(tmp_path / "range", 1, -1, 10)
    (tmp_path / "1").mkdir()
    path = tmp_path / "1/100.range"
    path.write_bytes(b"x" * 458000)
    with pytest.raises(ValueError):
        verify_ranges(tmp_path, [dict(aircraft=1, crc=100)])
