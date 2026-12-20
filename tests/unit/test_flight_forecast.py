import json
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.panorama_match import edges, metrics
from scripts.train_flight import INPUTS, examples, expert, local_actions, local_frame
from scripts.world_lab import FLIGHT_BYTES


def test_future_only_changes_the_label_and_target() -> None:
    track = torch.zeros((3, 13))
    track[:, 0] = torch.arange(3)
    sensors = torch.zeros((3, 33))
    x, v, _, label = examples(track, 0.25, sensors)
    track[-1, 1] = 0.5
    track[-1, 5] = 1.0
    sensors[-1] = 1.0
    after, velocity, target, changed = examples(track, 0.25, sensors)
    assert torch.equal(x, after) and torch.equal(v, velocity)
    assert not torch.equal(label, changed) and target[0, 0] == 2
    track[-1, 0] = 3
    with pytest.raises(ValueError, match="intervals"):
        examples(track, 0.25, sensors)


def test_seams_see_only_neighbours_and_full_ties_lose() -> None:
    for face in range(6):
        pixels = torch.rand(5, 6, 8, 8, 3)
        original, candidate = edges(pixels, face)
        pixels[:, face] = 0.0
        after, changed = edges(pixels, face)
        assert torch.equal(original, after)
        assert not torch.equal(candidate, changed)
    assert metrics(torch.ones(6, 64, 64))["top5"] == 0


def test_browser_and_python_agree_for_both_experts_and_every_axis(tmp_path: Path) -> None:
    torch.manual_seed(876)
    nets = nn.ModuleList([expert(), expert()])
    binary = b"".join(p.detach().numpy().astype("<f4").tobytes() for p in nets.parameters())
    assert len(binary) == FLIGHT_BYTES
    filename = tmp_path / "test.bin"
    filename.write_bytes(binary)
    cases = []
    for velocity in (
        [0, 0, 0],
        [1, 0, 0],
        [-1, 0, 0.3],
        [0, -1, 0],
        [0, 1, 0],
        [0, 0.4, -1],
        [0, 0, 1],
    ):
        track = torch.zeros((3, 13))
        track[:, 0] = torch.arange(3)
        track[1, 5:8] = torch.tensor(velocity)
        track[1, 8] = 65
        track[1, 10:13] = torch.tensor([-3, 2, 5])
        sensors = torch.rand((3, 33))
        x, v, _, _ = examples(track, 0.25, sensors)
        local, axes, signs = local_frame(x, v)
        assert local.shape == (1, INPUTS)
        actions = local_actions(axes, signs)
        assert actions[0].sort().values.tolist() == list(range(7))
        pred = nets[int(bool(v.abs().max()))](local)[0]
        expected = torch.zeros_like(v).scatter(1, axes, signs * pred[7:]) + v
        reading = {
            "velocity": velocity,
            "target": [-3, 2, 5],
            "charge": 65,
            "position": [0, 0, 0],
            "instruments": sensors[1].tolist(),
        }
        cases.append((reading, int(actions[0, pred[:7].argmax()]), expected[0].tolist()))
    source = """
        import {readFileSync} from 'node:fs';
        import {flightModel} from './scripts/flight_forecast.js';
        const predict=flightModel(Uint8Array.from(readFileSync(process.argv[1])).buffer);
        const rows=JSON.parse(process.argv[2]);
        const past={position:[0,0,0],velocity:[0,0,0],target:[0,0,0]};
        console.log(JSON.stringify(rows.map(r=>predict(past,r,.25))));
    """
    result = subprocess.check_output(
        ["node", "--input-type=module", "-e", source, filename, json.dumps([r[0] for r in cases])],
        cwd=Path(__file__).parents[2],
    )
    for row, (_, action, displacement) in zip(json.loads(result), cases, strict=True):
        assert row["action"] == action
        assert row["displacement"] == pytest.approx(displacement, abs=1e-6)
