"""Independent human caption transfer, with no connection to the flight controller.

SpokenCOCO by Hsu et al. https://sls.csail.mit.edu/downloads/placesaudio/
Audio mirror whybe-choi/SpokenCOCOA2IRetrieval at 72731c49562b73ea7e1cbd296c40f3924a4e5fad.
Use the real recordings, not the similarly named synthesized Speech-COCO corpus.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import wave
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

from src.speech.command_encoder import TEMPERATURE
from .caption_bank import features
from .endpoint_audio import windows
from .endpoint_voice import decide, INTENT_TENSOR_SHA256
from .recorded_words import digest
from .spoken_colors import Bank, Slot, target, report, replay, predict
from .voice_transfer import Projection, SpeechFeatures
from .world_adapter import fingerprint

OFFICIAL = "1b8a71182ac8ec3a44f8200af27d109a5d33e0ecebb69e3bae612f165f4f5dff"
LABELS = "2936464de413a8647d6431f6dfb93c6d6b918a47f285e7faff1c9b8f2fb83e11"
TRAIN = "70dea2f26ff13303bd8a935c9f41c486a6cabd22a2eb924f479458a1d8400628"
SHARDS = {
    "qrels-test-00000-of-00001.parquet": "c66e9ab8e27fa13826a89b7316a304ab61713eab33a564fa0ec22fe4d41a0a37",
    "queries-test-00000-of-00007.parquet": "71b27149cfed2724c34e08ec710a7979f4ce3c1c1e19952a31fe8545824a0979",
    "queries-test-00001-of-00007.parquet": "5e22d3b4a21aa49aad8395ab801df056938a2a1a3c7e647947525c43007f7e14",
    "queries-test-00002-of-00007.parquet": "b4d7c7262803123fd61d75dad6700cfb624a61dd3e849978782ad4c4d19d5a4f",
    "queries-test-00003-of-00007.parquet": "f13058e5de62450d5eea364c874590b751e78cec6a06e310ed980cab933c3b4d",
    "queries-test-00004-of-00007.parquet": "8da863a4ed91f386808054d50eaf97b547e0ab88f23e886fdbad0d0aa5d9ff0e",
    "queries-test-00005-of-00007.parquet": "25fe3d713a61cb0967aa0afea65bf6b4470029ebf003ced66bba6c28a19a03b2",
    "queries-test-00006-of-00007.parquet": "78f2fd3fb6eb65e5efcba4889160715b7c9ae8f48aeb7799c9b4b2ff8f8a9f4a",
}
PRIOR = "f12fafecf2e0333590706cd1fb7c515a8d6e60a6eabd33e2116a0c14994b1eb2"
FLICKR = "c50d1ae02fa555c1181d6507661998ed2a8b8b2a2b785a3598fb2c323ee183fb"
ANCHOR = "8e08b2738aafb095b8b7b40b89a8af1201d7cdc2654070b4d7a8e6a8a0ae838e"
MODELS = {
    "global": "4f25e83aee1bec562065c936c0827bcad57be825c082e6980eea0887db5cae0e",
    "temporal": "20b30b4d97ffb2b39fa99727a8a0085f6ffd8a19c60b0752041ea73b58270939",
}


def log(**data: object) -> None:
    print(json.dumps(data, allow_nan=False), flush=True)


def read_pcm(key: str, audio: dict) -> bytes:
    if audio["path"] != key + ".wav":
        raise ValueError("Utterance identity changed")
    with wave.open(BytesIO(audio["bytes"]), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 16000) or wav.getcomptype() != "NONE":
            raise ValueError("Unexpected microphone encoding")
        n = wav.getnframes()
        pcm = wav.readframes(n)
        if len(pcm) != 2 * n or n < 256:
            raise ValueError("Truncated recording")
        return pcm


def exclude(rows: list[dict], previous: set[str], text: set[str]) -> dict[str, int]:
    count = Counter(r["pcm"] for r in rows)
    for r in rows:
        if count[r["pcm"]] != 1:
            reason = "duplicate"
        elif r["pcm"] in previous:
            reason = "audio"
        elif r["text"] in text:
            reason = "text"
        elif r["y"] is None:
            reason = "multiple"
        else:
            reason = ""
        r["exclude"] = reason
    return dict(Counter(r["exclude"] for r in rows if r["exclude"]))


def check_order(rows: list[dict], observed: list[tuple[str, str]]) -> None:
    if [(r["key"], r["pcm"]) for r in rows] != observed:
        raise ValueError("Recording membership or waveform changed")


def pool(x: Tensor, lengths: list[int], *, temporal: bool) -> Tensor:
    if x.ndim != 2 or sum(lengths) != len(x) or min(lengths) < 0:
        raise ValueError("Recording windows are misaligned")
    zero = x.new_zeros(x.shape[1])
    return torch.stack([
        (t.amax(0) if temporal else t.mean(0)) if len(t) else zero
        for t in x.split(lengths)
    ])


def inputs(folder: Path) -> tuple[dict[str, dict], list[Path]]:
    import pyarrow.parquet as pq

    metadata = folder / "SpokenCOCO_val.json"
    if digest(metadata) != LABELS:
        raise ValueError("Unrecognized release")
    files = []
    for name, checksum in SHARDS.items():
        path = folder / name
        if digest(path) != checksum:
            raise ValueError("Changed parquet shard")
        files.append(path)
    links = pq.read_table(files[0]).to_pylist()
    images = {r["query-id"]: r["corpus-id"] for r in links if r["score"] == 1}
    if len(links) != 25031 or len(images) != len(links) or len(set(images.values())) != 5000:
        raise ValueError("Missing or duplicate links")
    labels: dict[str, dict] = {}
    train = folder / "SpokenCOCO_train.json"
    if digest(train) != TRAIN:
        raise ValueError("Unrecognized training partition labels")
    for split, source in (("val", metadata), ("train", train)):
        for image in json.loads(source.read_bytes())["data"]:
            pic = Path(image["image"]).stem.split("_")[-1]
            for r in image["captions"]:
                k = r["uttid"]
                if split == "train" and k not in images:
                    continue
                if (
                    k in labels or not k.startswith(r["speaker"] + "-")
                    or Path(r["wav"]).stem != k or images.get(k, pic) != pic
                ):
                    raise ValueError("Caption alignment error")
                words = re.findall("[a-z0-9]+", r["text"].lower())
                labels[k] = dict(
                    key=k, speaker=r["speaker"], image=pic, y=target(r["text"]), split=split,
                    text=sha256(" ".join(words).encode()).hexdigest(), stop="stop" in words,
                    mirror=k in images,
                )
    if not images.keys() <= labels.keys() or len(labels) != 47098 or len(files) != 8:
        raise ValueError("Unmatched labels")
    return labels, files[1:]


def stream(files: list[Path], official: dict[str, str]) -> Iterator[list[tuple[str, bytes]]]:
    import pyarrow.parquet as pq
    import soundfile as sf

    queued = official.copy()
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=32, use_threads=False):
            pairs = [(r["id"], read_pcm(r["id"], r["audio"])) for r in batch.to_pylist()]
            for k, pcm in pairs:
                if k in queued and queued.pop(k) != sha256(pcm).hexdigest():
                    raise ValueError("Shared recording differs across sources")
            yield pairs
    if len(queued) != 22067:
        raise ValueError("Incorrect shared caption count")
    pending = []
    for k, checksum in queued.items():
        if not re.fullmatch("[a-f0-9]{64}", checksum):
            raise ValueError("Malformed digest")
        x, rate = sf.read(files[0].parent / "val" / (checksum + ".flac"), dtype="int16")
        pcm = x.astype("<i2", copy=False).tobytes()
        if rate != 16000 or x.ndim != 1 or len(x) < 256 or sha256(pcm).hexdigest() != checksum:
            raise ValueError("Invalid lossless recording")
        pending.append((k, pcm))
        if len(pending) == 32:
            yield pending
            pending = []
    if pending:
        yield pending


def audit(root: Path, official: dict[str, str]) -> tuple[list[dict], list[Path], dict]:
    previous = root / "external/captions/previous.json"
    bank = root / "color-01/bank.pt"
    if digest(previous) != PRIOR or digest(bank) != FLICKR:
        raise ValueError("Prior audio inventory changed")
    old = torch.load(bank, mmap=True, map_location="cpu", weights_only=True)
    seen = set(json.loads(previous.read_bytes()))
    texts = set()
    for group in old.values():
        for r in group["rows"]:
            seen.add(r["pcm"])
            texts.add(r["text"])
    labels, files = inputs(root / "external/spoken-coco")
    if set(official) != {key for key, row in labels.items() if row["split"] == "val"}:
        raise ValueError("Incorrect official validation inventory")
    rows = []
    for batch in stream(files, official):
        for key, pcm in batch:
            rows.append(dict(**labels.pop(key), pcm=sha256(pcm).hexdigest(), samples=len(pcm) // 2))
    if labels:
        raise ValueError("Incomplete audio")
    skipped = exclude(rows, seen, texts)
    data = dict(total=len(rows), speakers=len({r["speaker"] for r in rows}), excluded=skipped,
                prior=len(seen), eligible=sum(not r["exclude"] for r in rows),
                repeated_text=len(rows) - len({r["text"] for r in rows}),
                overlength=sum(r["samples"] > 480000 for r in rows))
    return rows, files, data


@torch.no_grad()
def extract(root: Path, rows: list[dict], files: list[Path], official: dict, device: str) -> dict[str, Tensor]:
    enc = SpeechFeatures(root / "external/voice-audit-weights/base.en.pt", device)
    weights = torch.load(root / "voice-full/projection.pt", map_location="cpu", weights_only=True)
    keys = weights["keys"]
    anchor = Projection().eval()
    anchor.load_state_dict(weights["model"])
    if fingerprint(anchor) != ANCHOR or sha256(keys.numpy().tobytes()).hexdigest() != INTENT_TENSOR_SHA256:
        raise ValueError("Unexpected command reference")
    models = {}
    for name, checksum in MODELS.items():
        path = root / f"color-{name}/slot.pt"
        if digest(path) != checksum:
            raise ValueError("Unexpected color projection")
        net = Slot(keys, name == "temporal").eval()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models[name] = net

    scores: dict[str, list[Tensor]] = {name: [] for name in [*MODELS, "command"]}
    start = 0
    rejected = 0
    for index, batch in enumerate(stream(files, official)):
        end = start + len(batch)
        check_order(rows[start:end], [(key, sha256(pcm).hexdigest()) for key, pcm in batch])
        lengths, clips = [], []
        for _, pcm in batch:
            x = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768)
            parts = windows(x) if len(x) <= 480000 else []
            clips.extend(parts)
            lengths.append(len(parts))
        whole, local, mask = features(enc, clips)
        counts = torch.tensor(lengths)
        cmd = torch.full((len(batch),), -1)
        cmd[counts > 0] = decide(TEMPERATURE * anchor(whole) @ keys.T, counts[counts > 0])
        scores["command"].append(cmd)
        rejected += int((cmd == 0).sum())
        globals_ = pool(whole, lengths, temporal=False)
        base = Bank([], globals_, local, mask)
        scores["global"].append(models["global"](base, torch.arange(len(batch))))
        frame = models["temporal"](base, torch.arange(len(clips)))
        scores["temporal"].append(pool(frame, lengths, temporal=True))
        start = end
        if index % 16 == 0 or end == len(rows):
            log(stage="encoding", seen=end, total=len(rows), rejected=rejected)
    if start != len(rows):
        raise ValueError("Incomplete inference")
    return {name: torch.cat(values) for name, values in scores.items()}


def score(rows: list[dict], logits: Tensor, stream_file: Path | None = None) -> dict:
    events = []
    for e in replay(rows, logits):
        events.append(e)
        if stream_file and len(events) % 2048 == 0:
            block = events[-2048:]
            log(stage="feedback", seen=len(events), total=len(rows),
                fixed=sum(v['fixed'] == v['actual'] for v in block) / len(block),
                online=sum(v['adaptive'] == v['actual'] for v in block) / len(block))
    if stream_file:
        with stream_file.open("x") as f:
            for event in events:
                f.write(json.dumps(event, allow_nan=False) + "\n")
    target_y = torch.tensor([v["actual"] for v in events])
    repeated = Counter(r["text"] for r in rows)
    unique = torch.tensor([repeated[r["text"]] == 1 for r in rows])
    out: dict = {}
    for arm in ("fixed", "adaptive"):
        pred = torch.tensor([v[arm] for v in events])
        out[arm] = report(target_y, pred)
        out[arm + "_unique"] = report(target_y[unique], pred[unique])
    out["changes"] = sum(v["fixed"] != v["adaptive"] for v in events)
    a, b = out["fixed"], out["adaptive"]
    out["pass_color"] = bool(a["meets_thresholds"] and b["meets_thresholds"]
                             and b["accuracy"] >= a["accuracy"] and b["rejection"] >= a["rejection"])
    return out


def evaluate(rows: list[dict], scores: dict[str, Tensor], out: Path | None = None) -> dict:
    if set(scores) != {"command", *MODELS} or any(len(v) != len(rows) for v in scores.values()):
        raise ValueError("Unaligned predictions")
    ordered = sorted(range(len(rows)), key=lambda i: (rows[i]["speaker"], rows[i]["key"]))
    groups = {
        "combined": ordered,
        "official_val": [i for i in ordered if rows[i]["split"] == "val"],
        "official_train": [i for i in ordered if rows[i]["split"] == "train"],
        "mirror": [i for i in ordered if rows[i]["mirror"]],
    }
    results = {}
    for name, indices in groups.items():
        valid = [i for i in indices if not rows[i]["exclude"]]
        commands = scores["command"][indices]
        stop = torch.tensor([rows[i]["stop"] for i in indices])
        summary = dict(
            n=len(indices), rejected=int((commands == 0).sum()),
            rejection=float((commands == 0).double().mean()),
            mentions=int(stop.sum()), accepted_stop_mentions=int((commands[stop] > 0).sum()),
            # Count accepts, scoring failures and rejections separately.
            decisions={str(k): n for k, n in Counter(commands.tolist()).items()},
        )
        group = {"negative": summary}
        for model in MODELS:
            path = out / f"{model}.jsonl" if name == "combined" and out else None
            group[model] = score([rows[i] for i in valid], scores[model][valid], path)
        results[name] = group
    return results


def negative_margin(scores: Tensor, labels: Tensor) -> float:
    """One-sided development quantile. This has no guarantee under distribution shift."""
    if (
        scores.shape != (len(labels), 7) or labels.ndim != 1 or not scores.isfinite().all()
        or (scores[:, 0] != 0).any() or (labels < 0).any() or (labels > 6).any()
    ):
        raise ValueError("Invalid development examples")
    negatives = scores[labels == 0, 1:].amax(1)
    rank = math.ceil((len(negatives) + 1) * 0.99)
    if rank > len(negatives):
        raise ValueError("Too few development negatives for calibration")
    return max(0.0, float(negatives.kthvalue(rank).values))


def recalibrate(root: Path, original: Path, out: Path) -> None:
    """Diagnostic only. No updates on the evaluation recordings before scoring."""
    torch.set_num_threads(2)
    folder = root / "color-01/bank.pt"
    path = root / "color-temporal/slot.pt"
    if digest(folder) != FLICKR or digest(path) != MODELS["temporal"]:
        raise ValueError("Changed caption model or development corpus")
    src = torch.load(folder, weights_only=True, map_location="cpu", mmap=True)
    model = Slot(torch.zeros(11, 896), True)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    dev = Bank(**src["dev"])
    margin = negative_margin(predict(model, dev), dev.labels)
    n = int((dev.labels == 0).sum())
    log(stage="calibrated", development=n, margin=margin)
    test = Bank(**src["test"])
    raw = json.loads((original / "results.json").read_bytes())
    if raw["models"] != MODELS or raw["raw_inventory"] != OFFICIAL:
        raise ValueError("Incompatible previous model")
    for name, key in (("predictions.pt", "logits"), ("inventory.json", "labels")):
        if digest(original / name) != raw[key]:
            raise ValueError("Altered evaluation record")
    selected = json.loads((original / "inventory.json").read_bytes())
    indices = sorted((i for i, r in enumerate(selected) if not r["exclude"]),
                     key=lambda i: (selected[i]["speaker"], selected[i]["key"]))
    if len(indices) != 46686:
        raise ValueError("Caption membership changed")
    out.mkdir(exist_ok=False)
    predictions = torch.load(original / "predictions.pt", map_location="cpu", weights_only=True)
    data = {"flickr": (test.rows, predict(model, test)),
            "coco": ([selected[i] for i in indices], predictions["temporal"][indices])}
    results = {}
    for name, (rows, z) in data.items():
        adjusted = z.clone()
        adjusted[:, 0] = margin
        measured = score(rows, adjusted, out / (name + ".jsonl"))
        if score(rows, adjusted) != measured:
            raise ValueError("Diagnostic does not replay")
        results[name] = measured
        log(stage=name, **measured["adaptive"])
    result = dict(margin=margin, development=n, independent=False, deployed=False, scores=results)
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def run(root: Path, out: Path, device: str) -> None:
    torch.set_num_threads(2)
    manifest = root / "external/spoken-coco/mit-pcm.json"
    if digest(manifest) != OFFICIAL:
        raise ValueError("Changed validation PCM inventory")
    official = json.loads(manifest.read_bytes())
    log(stage="checking", seen=0, total=47098)
    rows, files, inventory = audit(root, official)
    log(stage="verified", seen=len(rows), **inventory)
    out.mkdir(exist_ok=False)
    labels = out / "inventory.json"
    labels.write_text(json.dumps(rows))
    scores = extract(root, rows, files, official, device)
    path = out / "predictions.pt"
    torch.save(scores, path)
    metrics = evaluate(rows, scores, out)
    if evaluate(rows, torch.load(path, weights_only=True, map_location="cpu")) != metrics:
        raise ValueError("Replay mismatch")
    m = metrics["combined"]
    result = dict(
        raw_inventory=digest(manifest), labels=digest(labels), logits=digest(path),
        models=MODELS, command_reference=ANCHOR, inventory=inventory, scores=metrics,
        replay_identical=True, captions_only=True, deployed=False,
        passed=m["negative"]["rejection"] >= 0.99 and m["temporal"]["pass_color"],
    )
    temp = out / "results.tmp"
    temp.write_text(json.dumps(result, allow_nan=False, indent=2))
    temp.replace(out / "results.json")
    log(stage="complete", seen=len(rows), total=len(rows), passed=result["passed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    cli.add_argument("--calibrate-from", type=Path, help="Diagnostic replay of a completed run")
    args = cli.parse_args()
    if args.calibrate_from:
        recalibrate(args.root, args.calibrate_from, args.out)
    else:
        run(args.root, args.out, args.device)
