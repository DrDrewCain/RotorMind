"""Read the 16 held-out three-aircraft MILUV archives, grouped by experiment.

From each URL in miluv-fleet.json extract only ifo00[1-3]/{mocap,imu_px4}.csv
to external/fleet15/<archive stem>/ifo00N/. No robot receives peer measurements.
"""

from __future__ import annotations
import json
from pathlib import Path
import re
import torch

from .dynamics_trial import Bank
from .inertial_stream import Stream, join
from .miluv_field import SPEC as SINGLE, known_motion, read_flights
from .util_field import motion_keys

FILES = ("mocap.csv", "imu_px4.csv")
AIRFRAMES = ("ifo001", "ifo002", "ifo003")
CATALOG = SINGLE.with_name("miluv-fleet.json")


def index(spec: dict, prior: set[str]) -> dict:
    records = {}
    used = prior.copy()
    if len(spec) != 16:
        raise ValueError("Incomplete archive set")
    for name, record in spec.items():
        if not re.fullmatch(r"[a-zA-Z0-9]+_3_[a-zA-Z0-9_]+", name) or set(record) != {
            "url",
            *AIRFRAMES,
        }:
            raise ValueError("Unexpected experiment name or set of aircraft")
        if record["url"] in used:
            raise ValueError("Repeated archive")
        used.add(record["url"])
        for air in AIRFRAMES:
            pair = record[air]
            if (
                set(pair) != set(FILES)
                or len(set(pair.values())) != 2
                or not used.isdisjoint(pair.values())
            ):
                raise ValueError("Missing or duplicate telemetry source")
            used.update(pair.values())
            records[name + "/" + air] = pair
    return records


def fleet(root: Path, single: Stream, audit: dict) -> tuple[Stream, dict]:
    sources = json.loads(SINGLE.read_bytes())["records"]
    known = {v[k] for v in sources.values() for k in ("archive", *FILES)}
    records = index(json.loads(CATALOG.read_bytes()), known)
    prior = known_motion(root)
    prior.update(motion_keys(Bank(single.data.series, torch.empty(0), [])))
    normalized = {bytes.fromhex(v["trajectory"]) for v in audit["records"].values()}
    parts, meta = read_flights(root / "external/fleet15", records, prior, normalized)
    for name, entry in meta["records"].items():
        entry.pop("family")
        entry["session"], entry["airframe"] = name.split("/")
    return join(parts), meta
