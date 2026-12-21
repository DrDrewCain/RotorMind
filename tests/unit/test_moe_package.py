import json
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.moe_package import FORMAT, approved_growth, capacity, verify_package

PIN = "a" * 64


@pytest.mark.parametrize("experts, total", [(101, 1_009_661_184), (516, 5_008_056_704), (1040, 10_056_633_216)])
def test_top_one_capacity(experts: int, total: int) -> None:
    size = capacity([experts // 16 + int(i < experts % 16) for i in range(16)])
    assert size == dict(total=total, experts=experts, selected_per_token=16,
                        active_per_token=190_698_368 + experts * 896)


@pytest.mark.parametrize("counts", [[1] * 15, [1] * 17, [0] * 16, [True] * 16, [2.0] * 16])
def test_invalid_expert_layout(counts: list[int]) -> None:
    with pytest.raises(ValueError):
        capacity(counts)


def test_host_requires_exact_package_and_pinned_digest() -> None:
    counts = [2] * 16
    files = dict.fromkeys(["vocab.bin", "dot.wasm", "bpe.json"], PIN)
    for i, n in enumerate(counts):
        files[f"layer-{i}.bin"] = PIN
        for j in range(n):
            files[f"expert-{i}-{j}.bin"] = PIN

    def manifest() -> bytes:
        return json.dumps(dict(format=FORMAT, checkpoint=PIN, experts=counts,
                               parameters=capacity(counts)["total"], files=files)).encode()

    raw = manifest()
    assert verify_package(raw, sha256(raw).hexdigest()) == capacity(counts)
    with pytest.raises(ValueError, match="SHA-256"):
        verify_package(raw, PIN)
    files["../untrusted.bin"] = files.pop("expert-0-0.bin")
    with pytest.raises(ValueError, match="paths"):
        verify_package(manifest(), sha256(manifest()).hexdigest())
    del files["../untrusted.bin"]
    with pytest.raises(ValueError, match="count"):
        verify_package(manifest(), sha256(manifest()).hexdigest())


def test_export_requires_eligible_reloaded_candidate_and_same_tokenizer(tmp_path: Path) -> None:
    counts = [8] * 16
    config = dict(d_model=896, d_ff=3584, num_layers=16, num_query_heads=14, num_kv_heads=2,
                  vocab_size=8000, tie_embeddings=True, bias=False, norm_type="rmsnorm",
                  ff_type="swiglu", norm_eps=1e-6, rope_base=10000., expert_counts=counts)
    folder = tmp_path / "tokenizer"
    folder.mkdir()
    hashes = {}
    for name in ("config.json", "vocab.json", "merges.json"):
        (folder / name).write_bytes(b"{}")
        hashes[name] = sha256(b"{}").hexdigest()
    report = dict(model_sha256=PIN, eligible=True, complete=True, reload_match=True,
                  capacity=capacity(counts), tokenizer=hashes)
    path = tmp_path / "metrics.json"
    for field in ("eligible", "complete", "reload_match", "model_sha256", "capacity", "tokenizer"):
        path.write_text(json.dumps({**report, field: None}))
        with pytest.raises(ValueError):
            approved_growth(tmp_path, PIN, config)
    path.write_text(json.dumps(report))
    assert approved_growth(tmp_path, PIN, config) == capacity(counts)
    with pytest.raises(ValueError, match="architecture"):
        approved_growth(tmp_path, PIN, {**config, "d_model": 768})
    (folder / "vocab.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Tokenizer"):
        approved_growth(tmp_path, PIN, config)
