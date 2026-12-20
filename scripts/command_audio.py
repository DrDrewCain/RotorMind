"""Generate fixed simulator phrases locally. Hold out entire voice families."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from src.speech.audio import RATE, decode, pcm_bytes, synthesize_many

VOICES = {
    "train": [
        "Daniel",
        "Karen",
        "Samantha",
        "Tessa",
        "Fred",
        "Tara",
        "Aman",
        *(
            f"{name} (English ({area}))"
            for name in ("Flo", "Grandma", "Grandpa", "Reed", "Shelley", "Eddy")
            for area in ("US", "UK")
        ),
    ],
    "validation": ["Rocko (English (UK))", "Kathy", "Rishi"],
    "test": ["Moira", "Sandy (English (US))", "Albert"],
}
NEGATIVES = [
    "Don't stop",
    "Do not fly home",
    "Don't resume",
    "Don't survey the area",
    "Do not find the red parcel",
    "Don't go home",
    "Do not resume",
    "Don't find the green parcel",
    "Find the pink parcel",
    "Find the black parcel",
    "Find the white parcel",
    "Find the gray parcel",
    "Fly to New York",
    "Where is the drone",
    "Can you hear me",
    "Show me the map",
    "One two three",
    "How long will it take",
    "Never mind",
    "What is the weather",
]


def phrases() -> list[tuple[int, str]]:
    groups = [
        NEGATIVES,
        ["Stop", "Stop now", "Hold position", "Please stop", "Pause", "Hover"],
        ["Resume", "Continue", "Resume flight", "Please resume", "Keep going", "Continue flying"],
        [
            "Fly home",
            "Return home",
            "Go home",
            "Return to base",
            "Fly back home",
            "Go back to base",
        ],
        [
            "Survey",
            "Survey the area",
            "Start surveying",
            "Scan the area",
            "Patrol the area",
            "Patrol",
        ],
    ]
    for color in ("red", "blue", "green", "yellow", "purple", "orange"):
        groups.append(
            [
                f"Find the {color} parcel",
                f"Find the {color} package",
                f"Locate the {color} parcel",
                f"Look for the {color} box",
                f"{color} parcel",
                f"Find the {color} box",
            ]
        )
    return [(label, phrase) for label, texts in enumerate(groups) for phrase in texts]


def collect(folder: Path, speech: Path | None) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    seen: set[str] = set()
    rows: list[dict] = []

    def store(clip: np.ndarray, speaker: str, text: str, label: int, source: str) -> None:
        data = pcm_bytes(clip)
        key = hashlib.sha256(data).hexdigest()
        if key in seen or not 0.12 <= len(clip) / RATE <= 5:
            raise ValueError(f"Duplicate or invalid clip from {speaker}, {text}")
        seen.add(key)
        (folder / (key + ".pcm")).write_bytes(data)
        rows.append(
            dict(split=split, speaker=speaker, text=text, label=label, source=source, sha256=key)
        )

    speakers = sorted((speech / "train-clean-100").glob("[0-9]*")) if speech else []
    random.Random(417).shuffle(speakers)
    if speech and len(speakers) < 50:
        raise ValueError("Expected a local train-clean-100 folder with at least 50 speakers")
    for split, voices in VOICES.items():
        for voice in voices:
            for rate in (148, 182, 212) if split == "train" else (158, 193):
                lines = phrases()
                for i in range(0, len(lines), 16):
                    group = lines[i : i + 16]
                    texts = [text for _, text in group]
                    try:
                        clips = synthesize_many(texts, voice, rate)
                    except ValueError:
                        clips = [synthesize_many([text], voice, rate)[0] for text in texts]
                    for (label, text), clip in zip(group, clips, strict=True):
                        store(clip, voice, text, label, "synthetic")
            print(split, voice, len(rows), flush=True)
        # Real audiobook excerpts supply background speech only. Keep dev-clean sealed.
        for _ in range({"train": 30, "validation": 10, "test": 10}[split] if speech else 0):
            speaker = speakers.pop()
            for track in sorted(speaker.glob("*/*.flac"))[:10]:
                audio = decode(track)
                length = min(len(audio), RATE + int(track.stem.split("-")[-1]) % 4 * RATE // 2)
                start = (len(audio) - length) // 2
                store(audio[start : start + length], speaker.name, "", 0, "audiobook")
    (folder / "index.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--speech", type=Path)
    args = parser.parse_args()
    collect(args.folder, args.speech)
