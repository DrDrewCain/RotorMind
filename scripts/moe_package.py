"""Shape and provenance checks for the 896-wide RotorMind browser ABI."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

WIDTH = 896
INNER = 3584
LAYERS = 16
DENSE = 190_698_368
EXPERT = 3 * WIDTH * INNER
FORMAT = "minimac-13-q8-v1"
PIN = re.compile(r"[0-9a-f]{64}")


def capacity(counts: list[int] | tuple[int, ...]) -> dict[str, int]:
    if (not isinstance(counts, (list, tuple)) or len(counts) != LAYERS or
            any(type(n) is not int or n < 1 for n in counts)):
        raise ValueError("Expected a positive expert count for each of 16 layers")
    experts = sum(counts)
    active = DENSE + WIDTH * experts
    return dict(total=active + EXPERT * (experts - LAYERS), active_per_token=active,
                experts=experts, selected_per_token=LAYERS)


def approved_growth(folder: Path, digest: str, config: dict) -> dict[str, int]:
    """Only a completed, reload-checked candidate can replace the default package."""
    if not isinstance(digest, str) or not PIN.fullmatch(digest):
        raise ValueError("Invalid model SHA-256")
    report = json.loads((folder / "metrics.json").read_bytes())
    if not isinstance(report, dict) or report.get("model_sha256") != digest or not all(
        report.get(k) is True for k in ("complete", "eligible", "reload_match")
    ):
        raise ValueError("Growth checkpoint did not pass its training and reload checks")
    expected = dict(d_model=WIDTH, d_ff=INNER, num_layers=LAYERS, num_query_heads=14,
                    num_kv_heads=2, vocab_size=8000, tie_embeddings=True, bias=False,
                    norm_type="rmsnorm", ff_type="swiglu", norm_eps=1e-6, rope_base=10000.)
    if not isinstance(config, dict) or any(
        config.get(k) != v or (type(v) is bool and config.get(k) is not v)
        for k, v in expected.items()
    ):
        raise ValueError("Incompatible browser architecture")
    size = capacity(config.get("expert_counts", []))
    if report.get("capacity") != size:
        raise ValueError("Reported and measured expert capacity differ")
    if not isinstance(report.get("tokenizer"), dict):
        raise ValueError("Missing evaluated tokenizer")
    for name in ("config.json", "vocab.json", "merges.json"):
        actual = hashlib.sha256((folder / "tokenizer" / name).read_bytes()).hexdigest()
        if report.get("tokenizer", {}).get(name) != actual:
            raise ValueError("Tokenizer changed after evaluation")
    return size


def verify_package(raw: bytes | None, pin: str) -> dict[str, int]:
    """A local operator supplies the pin independently of the requested files."""
    if not raw or not isinstance(pin, str) or not PIN.fullmatch(pin) or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("The configured model manifest does not match its SHA-256")
    meta = json.loads(raw)
    if not isinstance(meta, dict) or meta.get("format") != FORMAT or not isinstance(meta.get("checkpoint"), str) or not PIN.fullmatch(meta["checkpoint"]):
        raise ValueError("Unknown browser package")
    counts = meta.get("experts", [])
    size = capacity(counts)
    files = meta.get("files")
    if (meta.get("parameters") != size["total"] or not isinstance(files, dict) or
            len(files) != 3 + LAYERS + size["experts"]):
        raise ValueError("Manifest capacity or file count mismatch")
    names = {"vocab.bin","dot.wasm","bpe.json"}
    for i,n in enumerate(counts):
        names.add(f"layer-{i}.bin")
        names.update(f"expert-{i}-{j}.bin" for j in range(n))
    if names != files.keys() or not all(isinstance(v,str) and PIN.fullmatch(v) for v in files.values()):
        raise ValueError("Unexpected package paths or hashes")
    return size
