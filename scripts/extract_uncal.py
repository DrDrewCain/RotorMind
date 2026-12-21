"""Extract pinned UnCal pose streams without retaining image or IMU payloads.

Pipe a complete uncompressed ROS1 bag to
python -m scripts.extract_uncal ROOT FILE_ID. Only verified poses are written.
"""

from __future__ import annotations
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import sys
from typing import BinaryIO, Iterator

CONFIG = Path(__file__).resolve().parents[1] / "configs/replay"
TOPIC = b"/rogx2/mavros/mocap/pose"


def field(stream: BinaryIO, limit: int) -> bytes:
    raw = stream.read(4)
    if len(raw) != 4:
        raise ValueError("Truncated record length")
    n = struct.unpack("<I", raw)[0]
    if n > limit:
        raise ValueError("Oversized record")
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated data")
    return data


def header(raw: bytes) -> dict[bytes, bytes]:
    stream = io.BytesIO(raw)
    fields = {}
    while stream.tell() < len(raw):
        key, val = field(stream, 65536).split(b"=", 1)
        if not key or key in fields:
            raise ValueError("Invalid field name")
        fields[key] = val
    return fields


def messages(chunk: bytes) -> Iterator[tuple[dict[bytes, bytes], bytes]]:
    stream = io.BytesIO(chunk)
    while stream.tell() < len(chunk):
        yield header(field(stream, 65536)), field(stream, 32 << 20)


def extract(stream: BinaryIO, size: int) -> dict:
    magic = b"#ROSBAG V2.0\n"
    if stream.read(len(magic)) != magic:
        raise ValueError("Expected ROS1 bag")
    h = sha256(magic)
    n = len(magic)
    chunks = 0
    pose = None
    rows: list[tuple[int, float, float, float, float, float, float, float]] = []
    while n < size:
        raw, data = field(stream, 65536), field(stream, 32 << 20)
        for blob in (raw, data):
            n += 4 + len(blob)
            h.update(struct.pack("<I", len(blob)))
            h.update(blob)
        info = header(raw)
        if info.get(b"op") != b"\x05":
            continue
        if info.get(b"compression") != b"none":
            raise ValueError("Expected uncompressed bag")
        chunks += 1
        for msg, payload in messages(data):
            op = msg.get(b"op")
            if op == b"\x07" and msg.get(b"topic") == TOPIC:
                if (
                    header(payload).get(b"type") != b"geometry_msgs/PoseStamped"
                    or len(msg.get(b"conn", b"")) != 4
                ):
                    raise ValueError("Wrong pose stream")
                pose = msg[b"conn"]
            if pose is None or op != b"\x02" or msg.get(b"conn") != pose:
                continue
            if len(payload) < 72:
                raise ValueError("Short pose message")
            _, sec, ns, frame = struct.unpack_from("<4I", payload)
            if ns >= 10**9 or len(payload) != 72 + frame or len(rows) >= 1000000:
                raise ValueError("Invalid pose message")
            x, y, z, qx, qy, qz, qw = struct.unpack_from("<7d", payload, 16 + frame)
            rows.append((sec * 10**9 + ns, x, y, z, qw, qx, qy, qz))
    if not rows or n != size or stream.read(1):
        raise ValueError("Missing poses or wrong bag size")
    return dict(size=n, sha=h.hexdigest(), chunks=chunks, rows=rows)


def main() -> None:
    specs = json.loads((CONFIG / "uncal-files.json").read_bytes())
    specs.update(json.loads((CONFIG / "context-files.json").read_bytes()))
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("key", choices=list(specs))
    args = parser.parse_args()
    spec = specs[args.key]
    files = json.loads((CONFIG / "periodic-policy.json").read_bytes())["files"]
    sizes = {str(k): size for k, size, _ in files}
    extra = json.loads((CONFIG / "flight-context.json").read_bytes())["files"]
    sizes.update({str(k): size for k, size, _, _ in extra})
    data = extract(sys.stdin.buffer, sizes[args.key])
    raw = json.dumps(dict(url=spec["source"], **data), allow_nan=False).encode()
    if data["sha"] != spec["sha256"] or sha256(raw).hexdigest() != spec["extracted_sha256"]:
        raise ValueError("Unknown bag or mismatched extracted pose stream")
    folder = args.root / "external/multi-uav"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("muse-poses.json" if args.key == str(files[0][0]) else f"muse-{args.key}.json")
    with path.open("xb") as f:
        f.write(raw)


if __name__ == "__main__":
    main()
