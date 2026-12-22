"""Prequential command transfer with the original VoCub microphone recordings.

VoCub, B. Higy et al., https://doi.org/10.5281/zenodo.834934. Use the
original local archive without extracting or redistributing it. Return to
home position is a proxy for a robot reset, not proof of flight competence.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from typing import Iterator
import wave

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from src.speech.audio import pcm_bytes
from src.speech.command_encoder import MAX_SAMPLES, TEMPERATURE, THRESHOLD
from .home_transfer import recordings
from .industrial_voice import observations
from .real_voice_eval import audit
from .recorded_words import digest
from .voice_experiment import encode, microphone
from .voice_transfer import Projection, SpeechFeatures
from .world_adapter import fingerprint

ARCHIVE = "0ecaaf13d238d6846fcfb96aeb985e24b11907540c930b5bf2a89d7e62b76a4a"
HOME = "return to home position"
HALT = ("stop it", "hold on")
RESET = "go back to initial state"


def canonical(text: str) -> str:
    return " ".join(re.sub("[^a-z ]", "", text.lower()).split())


def label(phrase: str) -> int:
    if phrase == HOME:
        return 3
    return 1 if phrase in HALT else 0


def read_wave(blob: bytes) -> Tensor:
    from scipy.signal import resample_poly

    with wave.open(BytesIO(blob)) as w:
        if w.getnchannels() != 1 or w.getframerate() != 48000 or w.getsampwidth() != 2:
            raise ValueError("Expected mono 48 kHz PCM16")
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        if len(samples) != w.getnframes() or not 768 <= len(samples) <= 48_000 * 30:
            raise ValueError("Unexpected audio length")
    return torch.from_numpy(
        np.ascontiguousarray(resample_poly(samples.astype(np.float32) / 32768, 1, 3))
    )


def existing(root: Path) -> set[str]:
    ext = root / "external"
    seen = {r["sha256"] for r in json.loads((root / "commands/index.json").read_bytes())}
    for fold in audit(ext / "words"):
        seen.update(
            r["sha256"] for r in json.loads((ext / "words" / (fold + ".json")).read_bytes())
        )
    seen.update(r[0] for r in recordings(ext / "mivia-source", seen))
    _, factory = observations(ext / "testset.zip", seen)
    seen.update(r["pcm"] for r in factory)
    return seen


def read_bank(archive: Path, known: set[str]) -> tuple[list[dict], list[Tensor]]:
    if digest(archive) != ARCHIVE:
        raise ValueError("Unexpected VoCub release")
    labels: dict[str, str] = {}
    signals: dict[str, Tensor] = {}
    speakers: dict[str, str] = {}
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if not item.name.endswith((".wav", ".dot")):
                continue
            match = re.fullmatch(r"(tr|dt|et)/(\d{3})/((\d{3})_[1-4]_\d{3})\.(dot|wav)", item.name)
            if not match or not item.isfile() or item.size > 3_000_000:
                raise ValueError("Bad recording member")
            fold, speaker, key, prefix, kind = match.groups()
            if prefix != speaker or speakers.setdefault(speaker, fold) != fold:
                raise ValueError("Mismatched speaker")
            f = tar.extractfile(item)
            assert f is not None
            if kind == "dot":
                phrase, _, ident = f.read().decode().strip().rpartition("(")
                if ident != key + ")" or key in labels or not canonical(phrase):
                    raise ValueError("Mismatched transcript")
                labels[key] = canonical(phrase)
            else:
                if key in signals:
                    raise ValueError("Duplicate signal")
                signals[key] = read_wave(f.read())
    if len(speakers) != 29 or signals.keys() != labels.keys():
        raise ValueError("Incomplete archive")
    rows, waves = [], []
    seen: set[str] = set()
    for key, audio in sorted(signals.items()):
        raw = audio.numpy()
        h = sha256(pcm_bytes(raw)).hexdigest()
        alt = sha256(
            np.clip(np.rint(raw * 32768), -32768, 32767).astype("<i2").tobytes()
        ).hexdigest()
        if h in known or alt in known or h in seen:
            raise ValueError("Repeated or overlapping microphone recording")
        seen.add(h)
        rows.append(dict(key=key, speaker=key[:3], pcm=h, phrase=labels[key], samples=len(audio)))
        waves.append(audio)
    return rows, waves


def decide(logits: Tensor) -> tuple[int, float]:
    if logits.shape != (1, 11) or not logits.isfinite().all():
        raise ValueError("Invalid command scores")
    p, i = logits.detach().softmax(1).max(1)
    return (int(i) if p >= THRESHOLD else 0, float(p))


def replay(net: Projection, keys: Tensor, x: Tensor, rows: list[dict]) -> Iterator[dict]:
    """Reset per speaker. Never update the control or learn from an overlength utterance."""
    previous: str | None = None
    finished: set[str] = set()
    if len(rows) != len(x) or not rows:
        raise ValueError("Incomplete replay")
    net.eval()
    for row, vector in zip(rows, x, strict=True):
        if row["speaker"] != previous:
            previous = row["speaker"]
            if not previous or previous in finished:
                raise ValueError("Non-contiguous speaker")
            finished.add(previous)
            candidate = deepcopy(net).eval()
            candidate.requires_grad_(False)
            readout = candidate.project[-1].requires_grad_(True)
            opt = torch.optim.SGD(readout.parameters(), lr=0.02)
        valid = row["samples"] <= MAX_SAMPLES
        if valid:
            with torch.no_grad():
                frozen, confidence = decide(TEMPERATURE * net(vector[None]) @ keys.T)
            logits = TEMPERATURE * candidate(vector[None]) @ keys.T
            prediction, probability = decide(logits)
        else:
            frozen, prediction, confidence, probability = -1, -1, 0.0, 0.0
        # The transcript and label become available only after the prediction.
        target = label(row["phrase"])
        changed = False
        if valid:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits, torch.tensor([target]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0, error_if_nonfinite=True)
            before = [p.detach().clone() for p in readout.parameters()]
            opt.step()
            changed = any(
                not torch.equal(old, new)
                for old, new in zip(before, readout.parameters(), strict=True)
            )
        yield dict(
            **row,
            target=target,
            frozen=frozen,
            frozen_probability=confidence,
            adaptive=prediction,
            probability=probability,
            changed=changed,
            valid=valid,
        )


def measure(events: list[dict], mode: str, *, literal: bool = False) -> dict:
    def counts(group: list[dict], target: int) -> list[int]:
        return [sum(e[mode] == target for e in group), len(group)]

    def truth(e: dict) -> int:
        return 3 * int(e["phrase"] == HOME) if literal else int(e["target"])

    def metric(target: int) -> list[int]:
        return counts([e for e in events if truth(e) == target], target)

    return dict(
        home=metric(3),
        stop=metric(1),
        rejection=metric(0),
        outside=sum(not e["valid"] for e in events),
        false_activations=sum(e[mode] > 0 and truth(e) == 0 for e in events),
        phrases={
            phrase: counts([e for e in events if e["phrase"] == phrase], label(phrase))
            for phrase in (HOME, *HALT, RESET)
        },
    )


def speaker_groups(rows: list[dict]) -> dict[str, list[int]]:
    """Official VoCub speaker split. The extra phrases occur in the test group only."""
    groups = {}
    for key, start, count in (("train", 1, 21), ("dev", 101, 4), ("test", 201, 4)):
        people = {f"{i:03d}" for i in range(start, start + count)}
        ids = [i for i, row in enumerate(rows) if row["speaker"] in people]
        if {rows[i]["speaker"] for i in ids} != people:
            raise ValueError("Incomplete VoCub speaker split")
        groups[key] = ids
    if sum(map(len, groups.values())) != len(rows) or len({r["pcm"] for r in rows}) != len(rows):
        raise ValueError("Unknown speaker or duplicate recording")
    return groups


def subset_passed(scores: dict) -> bool:
    """A two-intent check cannot establish accuracy on the full ten commands."""
    for name in ("home", "stop"):
        hits, support = scores[name]
        if support < 100 or hits * 10 < support * 9:
            return False
    ok, n = scores["rejection"]
    return bool(n > 0 and ok * 100 >= 99 * n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "encoder", "head", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = torch.load(args.head, weights_only=True, map_location="cpu")
    net = Projection()
    net.load_state_dict(state["model"])
    net.eval()
    if fingerprint(net) != state["digest"]:
        raise ValueError("Projection changed")
    known = existing(args.root)
    archive = args.root / "external/vocub.tar.gz"
    rows, waves = read_bank(archive, known)
    groups = speaker_groups(rows)
    trained = state.get("vocub_training", False)
    if trained:
        rows = [rows[i] for i in groups["test"]]
        waves = [waves[i] for i in groups["test"]]
    args.output.mkdir(exist_ok=False)
    encoder = SpeechFeatures(args.encoder, args.device)
    total = len(set(r["speaker"] for r in rows))
    print(json.dumps(dict(epoch=0, train=len(rows), validation=total)), flush=True)
    x = torch.cat([encode(encoder, microphone(waves[i : i + 40])) for i in range(0, len(rows), 40)])
    events = []
    with (args.output / "events.jsonl").open("x") as file:
        for i, event in enumerate(replay(net, state["keys"], x, rows)):
            events.append(event)
            print(json.dumps(event, allow_nan=False), file=file)
            if i == len(rows) - 1 or rows[i + 1]["speaker"] != event["speaker"]:
                file.flush()
                scores = measure(events, "adaptive")

                def fraction(name: str) -> float:
                    a, b = scores[name]
                    return float(a / max(1, b))

                print(
                    json.dumps(
                        dict(
                            epoch=len(set(e["speaker"] for e in events)),
                            epochs=total,
                            recall=fraction("home"),
                            rejection=fraction("rejection"),
                            events=len(events),
                            updates=sum(e["changed"] for e in events),
                        )
                    ),
                    flush=True,
                )
    if fingerprint(net) != state["digest"]:
        raise ValueError("Control was modified")
    result = dict(
        sha256=ARCHIVE,
        encoder=digest(args.encoder),
        checkpoint=digest(args.head),
        projection=state["digest"],
        n=len(rows),
        speakers=total,
        compared_hashes=len(known),
        updates=sum(e["changed"] for e in events),
        counts=Counter(e["target"] for e in events),
        vocub_training=trained,
        authority=False,
        all_commands_verified=False,
        minimum_positives=100,
        min_recall=0.9,
        min_rejection=0.99,
        confidence=THRESHOLD,
        semantic={k: measure(events, k) for k in ("frozen", "adaptive")},
        literal={k: measure(events, k, literal=True) for k in ("frozen", "adaptive")},
    )
    result["subset_passed"] = all(subset_passed(s) for s in result["semantic"].values())
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
