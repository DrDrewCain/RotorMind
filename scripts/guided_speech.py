"""Research-only test on VoiceStick (Henry et al., CC BY-NC 4.0, Zenodo 20354233).

Detect an isolated 'stop' against single-direction orders. Never train on
manually annotated speakers or export updated weights. This is not a test of
multilingual command execution. No word splicing, synthesized voices or noise.
"""

from __future__ import annotations
import argparse
import csv
import io
import json
import warnings
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from src.speech.command_encoder import MAX_SAMPLES, FFT, THRESHOLD, sample_frames, spectrum
from .real_voice_eval import audit, decisions
from .recorded_words import digest
from .stop_expert import STOP, load, network, normalize

ARCHIVE = "fdbd62f6fbba76fd83bfafafa0bb3014047eb8d5ea9333d7c845581b850a2113"
INDEX = "1493c2bab9f478ee6b30d84ad04b5e89d14b9f6f3d91fb8665161428c163be45"
MOVES = frozenset("forward backward up down left right yaw_left yaw_right".split())


def label(text: str, action: str) -> int | None:
    text = text.strip().casefold()
    if text == "stop" and action == "none":
        return 1
    if text and "stop" not in text and action in MOVES:
        return 0
    return None


def partition(rows: list[dict]) -> tuple[set[str], set[str]]:
    groups = {
        key: {row["speaker_id"] for row in rows if row["manually_annotated"] == key}
        for key in ("False", "True")
    }
    train, test = groups["False"], groups["True"]
    if (
        not train
        or not test
        or train & test
        or any(row["manually_annotated"] not in groups for row in rows)
    ):
        raise ValueError("Missing or overlapping speaker group")
    return train, test


def samples(
    folder: Path, english: Path
) -> tuple[list[tuple[Tensor, Tensor]], list[list[tuple[str, int, int]]], dict]:
    from scipy.io.wavfile import read, WavFileWarning

    index = folder / "voicestick.csv"
    archive = folder / "audio.zip"
    if digest(index) != INDEX or digest(archive) != ARCHIVE:
        raise ValueError("Changed VoiceStick recordings")
    with index.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    train, test = partition(rows)
    if len(rows) != 4219 or (len(train), len(test)) != (19, 10):
        raise ValueError("Wrong speaker inventory")
    known = {
        r["sha256"]
        for split in ("train", "validation", "test")
        for r in json.loads((english / (split + ".json")).read_bytes())
    }
    seen: set[str] = set()
    features: list[list[Tensor]] = [[], []]
    labels: list[list[int]] = [[], []]
    order: list[list[tuple[str, int, int]]] = [[], []]
    skipped = [0, 0]
    with ZipFile(archive) as z, warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Chunk .non-data. not understood.*", category=WavFileWarning
        )
        for row in rows:
            rate, x = read(io.BytesIO(z.read(Path(row["filename"]).name)))
            if rate != 16000 or x.dtype != np.float32 or x.ndim != 1 or not np.isfinite(x).all():
                raise ValueError("Invalid recorded waveform")
            key = sha256(x.tobytes()).hexdigest()
            quantized = np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")
            if key in seen or sha256(quantized.tobytes()).hexdigest() in known:
                raise ValueError("Duplicate audio")
            seen.add(key)
            y = label(row["transcript"], row["semantic_label"])
            if y is None:
                continue
            i = int(row["speaker_id"] in test)
            if not FFT <= len(x) <= MAX_SAMPLES:
                skipped[i] += 1
                continue
            power = spectrum(torch.from_numpy(x.copy()))
            features[i].append(power[sample_frames(power)])
            labels[i].append(y)
            order[i].append((row["speaker_id"], int(row["trial_id"]), int(row["utt_index"])))
    sets = [(torch.stack(x), torch.tensor(y)) for x, y in zip(features, labels, strict=True)]
    return (
        sets,
        order,
        dict(
            recordings=len(seen),
            speakers=[len(train), len(test)],
            eligible=[len(y) for _, y in sets],
            stops=[sum(y) for y in labels],
            out_of_length=skipped,
        ),
    )


@torch.no_grad()
def assess(net: nn.Module, data: tuple[Tensor, Tensor]) -> dict:
    x, y = data
    logits = torch.cat([net.eval()(normalize(p)) for p in x.split(96)])
    if not logits.isfinite().all():
        raise ValueError("Invalid stop logits")
    return decisions(logits.softmax(-1)[:, STOP] >= THRESHOLD, y * STOP)


def experiment(folder: Path, english: Path, checkpoint: Path) -> dict:
    torch.set_num_threads(3)
    torch.manual_seed(836)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state["source"] != digest(english / "source.json"):
        raise ValueError("Wrong source manifest")
    audit(english)
    ((x, y), manual), _, inventory = samples(folder, english)
    original = network()
    original.load_state_dict(state["model"])
    net = network()
    net.load_state_dict(original.state_dict())
    u, v = load(english, "train")
    dx, dy = load(english, "validation")
    dev = (dx, (dy == STOP).long())
    print(
        json.dumps(dict(epoch=0, train=len(y), validation=len(dy), inventory=inventory)), flush=True
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00015)
    # Fixed dose. Keep the English word loss on an equally sized replay batch.
    epochs = 8
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(y)).split(48):
            rid = torch.randint(len(v), (len(idx),))
            joint = net(normalize(torch.cat([x[idx], u[rid]])))
            z, english_logits = joint.chunk(2)
            odds = z[:, STOP] - torch.cat((z[:, :STOP], z[:, STOP + 1 :]), dim=1).logsumexp(1)
            loss = F.binary_cross_entropy_with_logits(
                odds, y[idx].float(), pos_weight=torch.tensor(6.0)
            )
            loss = loss + F.cross_entropy(english_logits, v[rid])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
        d = assess(net, dev)
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    epochs=epochs,
                    recall=d["stop"][0] / d["stop"][1],
                    rejection=d["rejection"][0] / d["rejection"][1],
                )
            ),
            flush=True,
        )
    tx, ty = load(english, "test")
    return dict(
        scope="isolated stop versus unambiguous movements",
        archive=ARCHIVE,
        checkpoint=digest(checkpoint),
        inventory=inventory,
        min_recall=0.90,
        min_rejection=0.99,
        threshold=THRESHOLD,
        epochs=epochs,
        manual_before=assess(original, manual),
        manual_after=assess(net, manual),
        english_retention=assess(net, (tx, (ty == STOP).long())),
        full_commands_verified=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("folder", "english", "checkpoint", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    result = experiment(args.folder, args.english, args.checkpoint)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
