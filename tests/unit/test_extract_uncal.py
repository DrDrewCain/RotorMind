import io
import struct
import pytest
from scripts.extract_uncal import extract


def field(x):
    return struct.pack("<I", len(x)) + x


def header(**values):
    return b"".join(field(k.encode() + b"=" + v) for k, v in values.items())


def fixture():
    conn = struct.pack("<I", 7)
    connect = field(header(op=b"\x07", conn=conn, topic=b"/rogx2/mavros/mocap/pose")) + field(
        header(type=b"geometry_msgs/PoseStamped")
    )
    reading = field(header(op=b"\x02", conn=conn)) + field(
        struct.pack("<4I7d", 1, 2, 3, 0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0)
    )
    return (
        b"#ROSBAG V2.0\n"
        + field(header(op=b"\x05", compression=b"none"))
        + field(connect + reading)
    )


def test_extract_only_complete_pose_logs():
    raw = fixture()
    m = extract(io.BytesIO(raw), len(raw))
    assert m["chunks"] == 1
    assert m["rows"] == [(2000000003, 4.0, 5.0, 6.0, 1.0, 0.0, 0.0, 0.0)]
    for bad in (
        raw[:-1],
        raw + b"x",
        raw.replace(b"none", b"bzip"),
        raw.replace(b"mocap", b"other"),
    ):
        with pytest.raises(ValueError):
            extract(io.BytesIO(bad), len(bad))
