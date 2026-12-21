"""Prepare the historical and new motion-capture tracks on the same prediction clock."""

from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import torch
from .dynamics_trial import Bank, pack
from .periodic_trial import POLICY, STEP, load_files, sample
from .recorded_words import digest
from .swarm_field import check_training, moving
from .util_field import motion_keys


def bank(parts: dict) -> Bank:
    data = {}
    for key, (velocity, (obs, _, target)) in parts.items():
        ticks = torch.arange(0, len(velocity) - 40, 20)
        v = velocity[ticks[:, None] + torch.arange(41)]
        if not torch.equal(v[:, :21], obs[:, 21:]) or not torch.equal(v[:, 25::5], target):
            raise ValueError("Changed UnCal clock")
        # Only the first 21 orientation samples are observed. Targets need velocity alone.
        series = torch.cat([v, torch.nn.functional.pad(obs[:, :21], (0, 0, 0, 20))], 2)
        data[key] = (series, torch.empty(len(v), 0))
    if not data:
        raise ValueError("Missing recording")
    return pack(data)


def recordings(root: Path, prior: list[Bank], spec: Path) -> tuple[dict[str, Bank], dict]:
    policy = json.loads(POLICY.read_bytes())
    old, manifest = load_files(root, policy)
    groups = {name: bank(parts) for name, parts in old.items()}
    if len(groups["vertical"].flights) != 57:
        raise ValueError("Lost vertical decisions")
    checked = set().union(*(motion_keys(b) for b in prior + list(groups.values())))
    hashes = {r["bag"] for r in manifest["files"].values()}
    config = json.loads(spec.read_bytes())
    pins = json.loads(spec.with_name("context-files.json").read_bytes())
    seen: set[bytes] = set()
    new = {}
    for key, size, name, title in config["files"]:
        pin = pins[str(key)]
        p = root / "external/multi-uav" / f"muse-{key}.json"
        if digest(p) != pin["extracted_sha256"]:
            raise ValueError("Unknown poses")
        raw = json.loads(p.read_bytes())
        if (
            raw["size"] != size
            or raw["sha"] != pin["sha256"]
            or raw["sha"] in hashes
            or raw["url"] != pin["source"]
            or not raw["chunks"]
            or name in groups
        ):
            raise ValueError("Unverified or duplicate recording")
        hashes.add(raw["sha"])
        t = np.asarray([r[0] for r in raw["rows"]], dtype=np.int64)
        values = np.asarray([r[1:] for r in raw["rows"]])
        if len(set(t)) != len(t):
            raise ValueError("Repeated pose timestamps")
        parts = {}
        for j, idx in enumerate(
            np.split(np.arange(len(t)), np.flatnonzero((np.diff(t) <= 0) | (np.diff(t) > STEP)) + 1)
        ):
            if len(idx) < 2:
                continue
            xyz, v, w = sample(t[idx], values[idx])
            if len(xyz) >= 100:
                keys = moving(xyz[::2]) | moving(xyz[1::2])
                if keys & seen:
                    raise ValueError("Repeated position trace")
                seen.update(keys)
            if w is not None:
                parts[f"{name}/{j}"] = (v, w)
        b = bank(parts)
        motions = motion_keys(b)
        if not motions or motions & checked:
            raise ValueError("Repeated or missing motion")
        new[name] = dict(
            bag=raw["sha"],
            source=raw["url"],
            title=title,
            poses=len(t),
            segments=len(parts),
            forecasts=len(b.flights),
            moving=len(motions),
            compared=len(checked),
            overlap=0,
        )
        checked.update(motions)
        groups[name] = b
    if len(new) != len(pins) or not seen:
        raise ValueError("Insufficient pose traces")
    check_training(root, seen)
    return groups, dict(previous=manifest, new=new, positions=len(seen))
