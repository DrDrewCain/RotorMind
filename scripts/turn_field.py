"""External flight measurements. Read only numeric pose traces from the pinned release."""

from __future__ import annotations

from hashlib import sha256
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from .arpl_trial import inventory
from .recorded_words import digest
from .sequence_flight import Window
from .swarm_field import check_training, moving
from .tilt_flight import px4_normal


def measure(a: np.ndarray) -> tuple[np.ndarray, Window]:
    if a.ndim != 2 or a.shape[1] != 8 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Missing Blackbird pose")
    t = a[:, 0].astype(np.int64)
    if not np.array_equal(t, a[:, 0]) or np.diff(t).min() < 2000 or np.diff(t).max() > 12000:
        raise ValueError("Invalid motion capture clock")
    grid = np.arange(t[0], t[-1] + 1, 50_000, dtype=np.int64)
    if len(grid) < 43:
        raise ValueError("Incomplete Blackbird segment")
    idx = t.searchsorted(grid, side="right") - 1
    xyz = a[idx][:, [2, 3, 1]] * [1, -1, -1]
    v = torch.tensor((xyz[2:] - xyz[:-2]) * 10, dtype=torch.float32)
    normal, fresh = px4_normal(t, a[:, 4:], grid[2:])
    origin = torch.arange(20, len(v) - 20, 20)
    h = origin[:, None] + torch.arange(-20, 1)
    future = origin[:, None] + torch.arange(5, 21, 5)
    history = torch.cat([normal[h], v[h]], 1)
    y = v[future]
    if not fresh.all() or not torch.equal(y[:-1, -1], history[1:, -1]):
        raise ValueError("Incomplete observations or feedback before measurement")
    return xyz, (history, torch.ones_like(history[:, :, 0], dtype=torch.bool), y)


def external(root: Path, policy: dict) -> tuple[dict[str, dict[str, Window]], dict]:
    archive = root / "external/flight-bank/blackbird.zip"
    if digest(archive) != policy["sha256"]:
        raise ValueError("Unexpected Blackbird archive")
    seen: set[bytes] = set()
    records: dict[str, Window] = {}
    files = {}
    spans: list[tuple[int, int]] = []
    with ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith("/groundTruthPoses.csv"))
        for path in names:
            _, part, flight, *_ = path.split("/")
            if flight == policy["exclude"]:
                continue
            key = flight + "/" + part
            raw = z.read(path)
            a = np.loadtxt(io.BytesIO(raw), delimiter=",", ndmin=2)
            xyz, window = measure(a)
            start, end = int(a[0, 0]), int(a[-1, 0])
            if any(start <= hi and end >= lo for lo, hi in spans):
                raise ValueError("Overlapping motion capture intervals")
            spans.append((start, end))
            checks = moving(xyz[::2]) | moving(xyz[1::2])
            if checks & seen or key in records:
                raise ValueError("Repeated Blackbird segment")
            seen.update(checks)
            records[key] = window
            files[path] = dict(
                session=flight,
                sha=sha256(raw).hexdigest(),
                samples=len(a),
                forecasts=len(window[0]),
                start_us=start,
                end_us=end,
            )
    if len(names) != 20 or len(records) != 17 or len({f["session"] for f in files.values()}) != 9:
        raise ValueError("Unexpected Blackbird inventory")
    check_training(root, seen)
    fields, arpl = inventory(root)
    fields["blackbird"] = records
    return fields, dict(arpl=arpl, blackbird=dict(**policy, files=files, moving_windows=len(seen)))
