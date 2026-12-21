"""Publish local evaluation progress from independent POSIX workers."""

import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def publish(path: Path, key: str, value: dict) -> None:
    """Serialize the complete read/modify/replace operation, including final results."""
    # Lock a stable sibling. Replacing the JSON also changes its inode.
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = json.loads(path.read_bytes()) if path.exists() else {}
        current[key] = value
        data = json.dumps(current, allow_nan=False)
        with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
