"""First transfer test on UAVLoc reconstructed pose tracks, isolated from training."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tarfile
import time

import numpy as np
import torch
from torch import Tensor

from .chain_data import sources
from .chain_trial import predict
from .direction_chain import Chain, observe
from .dynamics_trial import Bank, Dynamics, pack
from .flight_recall import report
from .maneuver_memory import History, SPEC as MEMORY
from .motion_experts import qualifies
from .recorded_words import digest
from .sequence_flight import context, correct_step
from .train_flight import directions
from .trajectory_memory import LATENT, load_inputs
from .transition_trial import record, splits
from .turn_trial import save
from .util_field import cohort, motion_keys
from .util_trial import intervals, subset
from .world_adapter import fingerprint

SPEC = MEMORY.with_name("uavloc-field.json")
PIN = "a42c18d6d6ada4f3217ab39d513b2708f8824a9006f9e9962348077415793aab"
ARMS = ("raw", "short", "long")


def _unique(items: list[tuple[str, list]]) -> dict:
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("Repeated pose timestamp")
    return data


def decode(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    poses = json.loads(raw, object_pairs_hook=_unique)
    if (
        not isinstance(poses, dict)
        or len(poses) < 2
        or not all(re.fullmatch(r"[0-9]{1,10}\.\d{1,2}", s) for s in poses)
    ):
        raise ValueError("Expected centisecond pose keys")
    t = np.rint(np.array(list(poses), dtype=np.float64) * 100).astype(np.int64)
    x = np.asarray(list(poses.values()), dtype=np.float64)
    if np.any(np.diff(t) <= 0) or x.shape != (len(t), 12) or not np.isfinite(x).all():
        raise ValueError("Invalid or disordered pose stream")
    x = x.reshape(-1, 3, 4)
    r = x[:, :, :3]
    if (
        not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-6)
        or not np.allclose(np.linalg.det(r), 1)
        or np.any(r[:, 2, 2] >= 0)
    ):
        raise ValueError("Invalid rotation or unexpected LiDAR mounting")
    return t, x


def split(t: np.ndarray, x: np.ndarray) -> tuple[list[Tensor], dict]:
    gaps = np.flatnonzero(np.diff(t) > 10) + 1
    blocks = []
    skipped = 0
    for idx in np.split(np.arange(len(t)), gaps):
        ticks = np.arange(t[idx[0]], t[idx[-1]] + 1, 5)
        if len(ticks) < 44:
            skipped += len(idx)
            continue
        ids = idx[np.searchsorted(t[idx], ticks, side="right") - 1]
        dt = t[ids[3:]] - t[ids[:-3]]
        if np.any(t[ids] > ticks) or np.any(dt <= 0):
            raise ValueError("Invalid pose support")
        v = (x[ids[3:], :, 3] - x[ids[:-3], :, 3]) * 100 / dt[:, None]
        up = -x[ids[3:], :, 2]
        data = np.column_stack((v, up))[:, [0, 2, 1, 3, 5, 4]] * [1, 1, -1, 1, 1, -1]
        blocks.append(torch.tensor(data, dtype=torch.float32))
    return blocks, dict(gaps=len(gaps), segments=len(blocks), shortPoses=skipped)


def fetch(path: Path, name: str, config: dict) -> None:
    """Read the first member only. Never unpack arbitrary paths or retain point clouds."""
    import requests

    url = f"{config['source']}/resolve/{config['revision']}/{name}.tar.gz"
    limit = 4 * 1024 * 1024
    with requests.get(
        url,
        headers={"Range": f"bytes=0-{limit-1}", "Accept-Encoding": "identity"},
        stream=True,
        timeout=40,
    ) as response:
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes 0-{limit-1}/"
        ):
            raise ValueError("Archive prefix unavailable")
        prefix = response.raw.read(limit)
    with tarfile.open(fileobj=io.BytesIO(prefix), mode="r|gz") as archive:
        for entry in archive:
            if entry.isdir():
                continue
            if (
                entry.name != name + "/LiDAR-pose.txt"
                or not entry.isfile()
                or not 0 < entry.size < 6500000
            ):
                raise ValueError("Unexpected first archive member")
            stream = archive.extractfile(entry)
            if stream is None:
                break
            raw = stream.read()
            if sha256(raw).hexdigest() != config["files"][name]["sha"]:
                raise ValueError("Pose file digest mismatch")
            with path.open("xb") as f:
                f.write(raw)
            return
    raise ValueError("No pose file")


def load(folder: Path, config: dict, download: bool) -> tuple[Bank, dict]:
    parts = {}
    audit = {}
    seen: set[str] = set()
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for name, meta in config["files"].items():
        path = folder / (name + ".txt")
        if download and not path.exists():
            fetch(path, name, config)
        raw = path.read_bytes()
        key = sha256(raw).hexdigest()
        if key != meta["sha"] or key in seen:
            raise ValueError("Changed or duplicate pose file")
        seen.add(key)
        t, x = decode(raw)
        blocks, stats = split(t, x)
        if not blocks or len(t) != meta["poses"]:
            raise ValueError("Missing flight or unexpected pose count")
        count = 0
        for i, h in enumerate(blocks):
            starts = torch.arange(0, len(h) - 40, 20)
            windows = h[starts[:, None] + torch.arange(41)]
            parts[f"{name}/{i}"] = (windows, h.new_empty(len(starts), 0))
            count += len(starts)
        audit[name] = dict(**stats, **meta, n=count)
    return pack(parts), audit


def check_overlap(b: Bank, previous: list[Bank]) -> dict:
    keys = motion_keys(b)
    v = (b.series[:, :, :3] * 1000).round().int()
    moving = int((v.amax(1) != v.amin(1)).any(1).sum())
    if len(keys) != moving:
        raise ValueError("Found duplicate moving window")
    old: set[bytes] = set()
    for source in previous:
        old.update(motion_keys(source))
    if not keys or keys.intersection(old):
        raise ValueError("Missing movement or overlap with known flights")
    return dict(distinctMoving=moving, constant=len(v) - moving, checkedAgainst=len(old), overlap=0)


class Stream:
    """One pending correction per continuous sequence. State cannot cross a gap."""

    def __init__(self) -> None:
        self.memory = {k: History(span) for k, span in (("short", 20), ("long", 360))}
        self.t = 0
        self.weights = torch.zeros(13)
        self.last: Tensor
        self.features: Tensor
        self.distribution: Tensor

    def issue(self, h: Tensor, logp: Tensor) -> dict:
        if (
            h.shape != (21, 6)
            or logp.shape != (7,)
            or not torch.isfinite(h).all()
            or not torch.isfinite(logp).all()
        ):
            raise ValueError("Missing observed history or forecast")
        now = directions(h[-1:, :3])[0]
        if self.t:
            if not torch.equal(self.last, h[0]):
                raise ValueError("Disconnected motion")
            self.weights = correct_step(self.weights, self.distribution, self.features, now)
        self.last = h[-1].clone()
        self.features = context(h[-1:, :3], logp[None], h.new_zeros(1, 7, 1))[0]
        self.distribution = (logp + (self.features @ self.weights).clamp(-1.5, 1.5)).softmax(0)
        raw = [int(logp.argmax()), int(self.distribution.argmax())]
        row = dict(
            t=self.t,
            now=int(now),
            observed=int(now),
            feedback=self.t - 1 if self.t else None,
            raw=raw,
            weights=sha256(self.weights.numpy().tobytes()).hexdigest(),
        )
        for arm, history in self.memory.items():
            r = history.issue(self.t, h[:, :3].numpy(), raw[0], raw[1])
            row[arm] = [r.fixed, r.adaptive]
            row[arm + "Delay"] = r.vote.delay if r.vote else None
        self.t += 1
        return row


@torch.inference_mode()
def observe_stream(b: Bank, encoder: Dynamics, model: Chain, realtime: bool) -> Iterator[dict]:
    # Each segment has its own clock. Only issue from the latest measured second.
    streams: dict[str, list[int]] = {}
    for i, key in enumerate(b.flights):
        streams.setdefault(key, []).append(i)
    readers = {k: Stream() for k in streams}
    start = time.monotonic()
    for tick in range(max(map(len, streams.values()))):
        if realtime:
            time.sleep(max(0, start + tick - time.monotonic()))
        keys = [k for k, v in streams.items() if len(v) > tick]
        indices = [streams[key][tick] for key in keys]
        h = b.series[indices, :21]
        x, ids = observe(Bank(h, torch.empty(0), keys), encoder)
        logp = model(x, ids, h[:, -1, :3]).prob[:, -1].clamp_min(1e-12).log()
        for k, i, frame, p in zip(keys, indices, h, logp, strict=True):
            yield dict(file=k, index=i, **readers[k].issue(frame, p))


def passes(arms: dict, flights: int, support: list[int]) -> bool:
    if flights != 13 or len(support) != 7 or min(support) <= 0:
        return False
    for mode in ("fixed", "adaptive"):
        for arm in ("raw", "long"):
            a = arms[arm][mode]
            if (
                a["n"] < 3000
                or a["climbs"] < 30
                or a["changed"]["n"] < 300
                or not qualifies(a)
                or arms[arm]["intervals"][mode][0] < 0.9
            ):
                return False
        if arms["long"][mode]["correct"] < max(
            arms["long"][mode]["steady"]["n"],
            arms["raw"][mode]["correct"],
            arms["short"][mode]["correct"],
            arms["long"]["fixed"]["correct"],
        ):
            return False
    return True


def check_inputs(
    root: Path, folder: Path, config: dict, download: bool
) -> tuple[Bank, Dynamics, Chain, dict]:
    encoder, known = load_inputs(root)
    banks = [b for group in splits(root, known) for b in group]
    util, _ = cohort(root / "external/util-field/poses", banks)
    banks.append(util)
    extra, melon, phantom, _ = sources(root / "external", banks)
    banks.extend([extra, melon, phantom])
    data, audit = load(root / "external/uavloc21", config, download)
    screening = check_overlap(data, banks)
    path = folder / "expanded.pt"
    lock = config["modelPin"]
    if (
        digest(path) != lock["sha"]
        or LATENT != config["encoder"]
        or digest(MEMORY) != config["memory"]
    ):
        raise ValueError("Unverified checkpoint or retrieval policy")
    model = Chain(True).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if fingerprint(model) != lock["hash"]:
        raise ValueError("Changed chain")
    return (
        data,
        encoder,
        model,
        dict(files=audit, **screening, source=config["source"], revision=config["revision"]),
    )


def replay(b: Bank, enc: Dynamics, model: Chain, out: Path, realtime: bool) -> list[dict]:
    pending: dict[str, dict] = {}
    scores = {k: [0, 0] for k in ARMS}
    counts = dict(n=0, updates=0, persistence=0, changes=0, climbs=0)
    entries: list[dict] = []
    last = -1
    start = time.monotonic()
    total = len(b.flights)

    def settle(prev: dict, label: int) -> None:
        counts["n"] += 1
        counts["changes"] += int(prev["now"] != label)
        counts["climbs"] += int(label == 3)
        counts["persistence"] += int(prev["now"] == label)
        for arm in ARMS:
            for i in range(2):
                scores[arm][i] += int(prev[arm][i] == label)

    def progress() -> None:
        save(
            out,
            "progress",
            dict(
                **counts,
                issued=len(entries),
                total=total,
                elapsed=time.monotonic() - start,
                scores=scores,
                realtime=realtime,
            ),
        )

    with (out / "journal.jsonl").open("x") as f:
        for event in observe_stream(b, enc, model, realtime):
            if event["t"] != last:
                last = event["t"]
                f.flush()
                progress()
            k = event["file"]
            if k in pending:
                prev = pending[k]
                if event["feedback"] != prev["t"]:
                    raise ValueError("Delayed feedback missing")
                settle(prev, event["observed"])
                counts["updates"] += 1
            pending[k] = event
            entries.append(event)
            f.write(
                json.dumps(dict(**event, elapsed=time.monotonic() - start), allow_nan=False) + "\n"
            )
        f.flush()
        if realtime:
            time.sleep(max(0, start + last + 1 - time.monotonic()))
        # Only after all forecasts have been persisted, settle the final item of each stream.
        for event in pending.values():
            i = event["index"]
            label = int(directions(b.series[i : i + 1, -1, :3])[0])
            settle(event, label)
            f.write(
                json.dumps(
                    dict(
                        file=event["file"],
                        terminal=True,
                        t=event["t"] + 1,
                        observed=label,
                        elapsed=time.monotonic() - start,
                    )
                )
                + "\n"
            )
        progress()
    return sorted(entries, key=lambda v: v["index"])


def verify(b: Bank, encoder: Dynamics, model: Chain, rows: list[dict], out: Path) -> dict:
    hidden = Bank(b.series[:, :21], torch.empty(0), b.flights)
    repeat = sorted(observe_stream(hidden, encoder, model, False), key=lambda e: e["index"])
    if rows != repeat:
        raise ValueError("Withholding future changed forecasts")
    x, ids = observe(hidden, encoder)
    base = predict(model, x, ids, hidden.series[:, -1, :3], hidden.flights)
    actual = directions(b.series[:, -1, :3])
    nfiles = len({k.split("/")[0] for k in b.flights})
    for i, (r, k) in enumerate(zip(rows, b.flights, strict=True)):
        if r["index"] != i or r["file"] != k or r["raw"] != [int(s[i].argmax()) for s in base]:
            raise ValueError("Different batch and stream decisions")
        if r["t"] and (r["now"] != int(actual[i - 1]) or b.flights[i - 1] != k):
            raise ValueError("Misaligned feedback")
    arms = {}
    stats = json.loads((out / "progress.json").read_bytes())
    for name in ARMS:
        trace = [
            dict(
                file=r["file"],
                t=r["t"],
                now=r["now"],
                feedback=r["feedback"],
                actual=label,
                fixed=r[name][0],
                adaptive=r[name][1],
            )
            for r, label in zip(rows, actual.tolist(), strict=True)
        ]
        m = subset(trace)
        if [m[k]["correct"] for k in ("fixed", "adaptive")] != stats["scores"][name]:
            raise ValueError("Live and final counts differ")
        m["intervals"] = intervals(trace)
        m["matches"] = sum(r.get(name + "Delay") is not None for r in rows)
        m["updates"] = len(rows) - len(set(b.flights))
        m["byFlight"] = {
            k: subset([r for r in trace if r["file"].split("/")[0] == k])
            for k in sorted({f.split("/")[0] for f in b.flights})
        }
        arms[name] = record("uavloc", name, out, m, trace, None)
    support = torch.bincount(actual, minlength=7).tolist()
    return dict(
        arms=arms,
        support=support,
        passed=passes(arms, nfiles, support),
        flights=nfiles,
        progress=stats,
    )


def run(root: Path, folder: Path, out: Path, download: bool, realtime: bool) -> None:
    if digest(SPEC) != PIN:
        raise ValueError("Changed test plan")
    config = json.loads(SPEC.read_bytes())
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    b, encoder, model, audit = check_inputs(root, folder, config, download)
    save(out, "inputs", audit)
    report(windows=len(b.series), overlap=audit["overlap"], reference=audit["checkedAgainst"])
    rows = replay(b, encoder, model, out, realtime)
    results = verify(b, encoder, model, rows, out)
    if (
        digest(SPEC) != PIN
        or fingerprint(model) != config["modelPin"]["hash"]
        or fingerprint(encoder) != LATENT
    ):
        raise ValueError("Changed model or protocol")
    save(
        out,
        "results",
        dict(
            **results,
            policy=PIN,
            inputs=digest(out / "inputs.json"),
            journal=digest(out / "journal.jsonl"),
            source=config["source"],
            revision=config["revision"],
            encoder=LATENT,
            model=config["modelPin"],
            reconstructed=True,
            deployed=False,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "training", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--realtime", action="store_true")
    args = cli.parse_args()
    run(args.root, args.training, args.out, args.download, args.realtime)
