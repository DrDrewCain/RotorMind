"""Fit a stop and home research head with only recorded audio as supervision."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from typing import Iterable

import torch
from torch import Tensor
from torch.nn import functional as F

from src.speech.audio import from_pcm
from src.speech.command_encoder import MAX_SAMPLES
from .home_transfer import partition, recordings
from .live_world import initialize
from .real_voice_eval import audit
from .recorded_words import V2, digest, pcm
from .robot_voice_replay import existing, label, read_bank, speaker_groups
from .voice_experiment import Bank, bank, encode, fit, microphone, recorded, score
from .voice_transfer import ENCODER_PARENT, SpeechFeatures
from .world_adapter import fingerprint
from .world_batches import Batch, Inputs


def words(archive: Path, folder: Path, known: set[str]) -> dict[str, list[tuple[int, Tensor]]]:
    """Restore original PCM from the verified v2 release in the original stream order."""
    if digest(archive) != V2:
        raise ValueError("Unexpected archive")
    folds = audit(folder)
    pending: dict[str, tuple[str, dict]] = {}
    for split in folds:
        for r in json.loads((folder / (split + ".json")).read_bytes()):
            if r["sha256"] in known or r["clip"] in pending:
                raise ValueError("Overlapping or duplicated recording")
            pending[r["clip"]] = split, r
    groups: dict[str, list[tuple[int, Tensor]]] = {k: [] for k in folds}
    with tarfile.open(archive, "r|gz") as f:
        for member in f:
            name = member.name.removeprefix("./")
            if name not in pending:
                continue
            if not member.isfile() or member.size > 100_000:
                raise ValueError("Unexpected speech member")
            split, row = pending.pop(name)
            file = f.extractfile(member)
            assert file is not None
            data = pcm(file.read())
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Changed recording")
            groups[split].append((int(row["word"] == "stop"), torch.from_numpy(from_pcm(data))))
    if pending:
        raise ValueError("Incomplete speech bank")
    return groups


def utterances(rows: list[tuple[int, Tensor]]) -> Iterable[Batch]:
    for i in range(0, len(rows), 40):
        part = rows[i : i + 40]
        b = microphone([wave for _, wave in part])
        b["command"] = torch.tensor([label for label, _ in part])
        yield b


def add_robot_examples(
    root: Path,
    encoder: SpeechFeatures,
    train: Bank,
    dev: Bank,
) -> tuple[Bank, Bank]:
    rows, waves = read_bank(root / "external/vocub.tar.gz", existing(root))
    groups = speaker_groups(rows)

    def augment(name: str, source: Bank) -> Bank:
        x, y, valid = source
        indices = groups[name]
        added = [waves[i] for i in indices]
        targets = torch.tensor([label(rows[i]["phrase"]) for i in indices])
        if set(targets.tolist()) != {0, 3}:
            raise ValueError("Expected home requests and non-commands")
        features = torch.cat(
            [encode(encoder, microphone(added[i : i + 40])) for i in range(0, len(added), 40)]
        )
        mask = torch.tensor([len(w) <= MAX_SAMPLES for w in added])
        return torch.cat((x, features)), torch.cat((y, targets)), torch.cat((valid, mask))

    return augment("train", train), augment("dev", dev)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "initial", "shift", "encoder", "external", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    parser.add_argument(
        "--with-vocub", action="store_true", help="Follow-up with the official speaker split"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    src = Inputs(args.root, args.root / "world-frames")
    online, source = initialize(src, args.initial, None)
    shift = torch.load(args.shift, map_location="cpu", weights_only=True)
    keys = F.normalize(online.model.semantic.keys.detach() + shift, dim=1)
    encoder = SpeechFeatures(args.encoder, args.device)
    external = args.external
    known = {r["sha256"] for fold in src.audio.values() for r in fold}
    human = recordings(external / "mivia-source", known)
    home = partition(human)
    google = words(external / "speech02.tgz", external / "words", known | {r[0] for r in human})
    args.output.mkdir(exist_ok=False)
    training = bank(encoder, recorded(home["train"]))
    development = bank(encoder, recorded(home["dev"]))
    if args.with_vocub:
        if external.resolve() != (args.root / "external").resolve():
            raise ValueError("VoCub overlap checks require the same source folder")
        training, development = add_robot_examples(args.root, encoder, training, development)
    net, selected = fit(
        keys,
        bank(encoder, utterances(google["train"])),
        training,
        bank(encoder, utterances(google["validation"])),
        development,
        stop_only=True,
    )
    model_hash = fingerprint(net)
    torch.save(
        dict(
            model=net.state_dict(),
            keys=keys,
            digest=model_hash,
            selected=selected,
            vocub_training=args.with_vocub,
        ),
        args.output / "projection.pt",
    )
    print(json.dumps(dict(selected=selected["epoch"])), flush=True)
    result = dict(
        source=source,
        encoder=ENCODER_PARENT,
        projection=model_hash,
        selected=selected,
        stop=score(net, keys, bank(encoder, utterances(google["test"]))),
        university=score(net, keys, bank(encoder, recorded(home["exam"]))),
        vocub_training=args.with_vocub,
        coverage=[1, 3],
        full_commands_verified=False,
        deployed=False,
    )
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
