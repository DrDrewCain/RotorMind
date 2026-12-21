from pathlib import Path

import pytest
import torch

from scripts.media_requests import select, take, training_data


def request(text: str, n: int = 1) -> dict:
    return {
        "sentence": text,
        "scenario": "play",
        "slurp_id": n,
        "recordings": [
            {"file": f"audio-{n}.flac", "status": "correct"},
            {"file": f"audio-{n}-headset.flac", "status": "correct"},
        ],
    }


def test_one_microphone_and_priority_per_take() -> None:
    selected = select([request("resume playback"), request("blue lights please", 2)], set())
    assert len(selected) == 2
    assert selected["audio-1-headset.flac"].priority
    assert not selected["audio-2-headset.flac"].priority
    assert take("audio--123-headset.flac") == "audio--123.flac"
    with pytest.raises(ValueError):
        take("synthetic-123.flac")


def test_preserve_every_previous_evaluation_take() -> None:
    assert not select([request("resume playback")], {"audio-1.flac"})
    assert not select([request("stop the music"), request("resume", 2)], set())
    assert not select([request("play music"), request("play the music")], set())
    for phrase in ("fly home", "find the blue parcel"):
        with pytest.raises(ValueError, match="Cannot supervise"):
            select([request(phrase)], set())


def test_training_requires_all_unique_requests(tmp_path: Path) -> None:
    bank = tmp_path / "input.pt"
    torch.save(dict(features=torch.ones(1, 2048), rows=[dict(count=1, priority=False)]), bank)
    with pytest.raises(ValueError, match="Incomplete"):
        training_data(bank)
