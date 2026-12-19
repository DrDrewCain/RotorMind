import json
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from scripts.train_panorama import FACES, INPUT, encoder, masked, observations, split, train
from scripts.world_lab import VISION_BYTES


def test_encoder_ignores_the_missing_view() -> None:
    sample = torch.rand(3, FACES, 16)
    before = masked(sample, 2)
    sample[:, 2] += 7
    torch.testing.assert_close(before, masked(sample, 2))
    assert not torch.equal(before, masked(sample, 3))


def test_rejects_unseen_split_overlap_and_partial_frames(tmp_path: Path) -> None:
    first, second = tmp_path / "One.rgb", tmp_path / "Two.rgb"
    first.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Incomplete"):
        observations(first)
    first.write_bytes(bytes(FACES * INPUT * 8))
    second.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="overlap"):
        split(tmp_path, "Two")


@pytest.mark.skipif(shutil.which("node") is None, reason="JavaScript runtime required")
def test_browser_matches_reloaded_encoder(tmp_path: Path) -> None:
    generator = torch.Generator().manual_seed(83)
    for name in ("One.rgb", "Two.rgb"):
        data = torch.randint(256, (12, FACES, INPUT), generator=generator, dtype=torch.uint8)
        (tmp_path / name).write_bytes(data.numpy().tobytes())
    out = tmp_path / "weights"
    train(tmp_path, "Two", out, 2, 83)
    exported = (out / "vision.bin").read_bytes()
    assert len(exported) == VISION_BYTES
    report = json.loads((out / "training.json").read_text())
    assert report["sha256"] == sha256(exported).hexdigest()
    net = encoder()
    net.load_state_dict(torch.load(out / "training.pt", weights_only=True)["encoder"])
    source = tmp_path / "Two.rgb"
    expected = net(observations(source)[:1]).flatten()
    module = (Path(__file__).parents[2] / "scripts" / "panorama.js").as_uri()
    js = f"""
      import {{encodeViews}} from {json.dumps(module)};
      import {{readFileSync}} from 'node:fs';
      const weights=Uint8Array.from(readFileSync(process.argv[1]));
      const views=readFileSync(process.argv[2]).subarray(0,1152);
      console.log(JSON.stringify([...encodeViews(views,new Float32Array(weights.buffer))]));
    """
    result = subprocess.check_output(["node", "--input-type=module", "-e", js, out / "vision.bin", source])
    torch.testing.assert_close(torch.tensor(json.loads(result)), expected, rtol=0, atol=1e-6)
    with pytest.raises(FileExistsError):
        train(tmp_path, "Two", out, 2, 83)
