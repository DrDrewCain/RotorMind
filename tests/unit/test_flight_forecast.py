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


@pytest.mark.parametrize("motion_only", [False, True])
def test_browser_and_python_agree_for_both_experts_and_every_axis(tmp_path: Path, motion_only: bool) -> None:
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
        x, v, _, _ = examples(track, 0.25, sensors, motion_only=motion_only)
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
        const predict=flightModel(Uint8Array.from(readFileSync(process.argv[1])).buffer,JSON.parse(process.argv[3]));
        const rows=JSON.parse(process.argv[2]);
        const past={position:[0,0,0],velocity:[0,0,0],target:[0,0,0]};
        console.log(JSON.stringify(rows.map(r=>predict(past,r,.25))));
    """
    result = subprocess.check_output(
        ["node", "--input-type=module", "-e", source, filename, json.dumps([r[0] for r in cases]), json.dumps(motion_only)],
        cwd=Path(__file__).parents[2],
    )
    for row, (_, action, displacement) in zip(json.loads(result), cases, strict=True):
        assert row["action"] == action
        assert row["displacement"] == pytest.approx(displacement, abs=1e-6)


def test_bootstrap_preserves_conditions_and_resamples_whole_fleets() -> None:
    from scripts.evaluate_flight import episode_intervals

    rows = [
        {"site": "A", "weather": True, "actions": {"all": [4, 4]}},
        {"site": "A", "weather": True, "actions": {"all": [0, 4], "starting": [1, 2]}},
        {"site": "A", "weather": False, "actions": {"all": [2, 2]}},
    ]
    result = episode_intervals(rows, draws=1000)
    assert result == episode_intervals(rows, draws=1000)
    assert result["strata"] == 2
    assert result["groups"]["all"]["accuracy"] == pytest.approx(0.6)
    assert result["groups"]["all"]["p025_p975"] == [0.2, 1.0]
    assert result["groups"]["starting"]["p025_p975"] == [0.5, 0.5]
    assert 0 < result["groups"]["starting"]["valid_draws"] < 1000
    assert "stopping" not in result["groups"]
    with pytest.raises(ValueError):
        episode_intervals([])


def test_gate_rejects_missing_slices_and_subthreshold_scores_before_rounding() -> None:
    from scripts.evaluate_flight import ACTIONS, GROUPS, accuracy_gate

    def condition() -> dict:
        return {
            "forecast": {
                k: {"count": 10, "learned": {"action": 0.9, "within_metre": 0.9}}
                for k in (*GROUPS, *ACTIONS)
            },
            "orders": {
                "coverage": {"multiple": 10},
                "agreementMultiple": {"learned": 9},
                "targets": ["seconds", "energy"],
                "calibrated": {"count": 10, "both": 0.9, "within10pct": [0.9, 0.9]},
            },
        }

    run = {"holdout": condition(), "weather": condition()}
    assert accuracy_gate(run)["passed"]
    del run["weather"]["forecast"]["starting"]
    run["holdout"]["forecast"]["turning"]["learned"]["action"] = 0.89999
    run["weather"]["orders"]["coverage"]["multiple"] = 0
    result = accuracy_gate(run)
    assert not result["passed"]
    assert set(result["failed"]) == {"weather.starting", "weather.dispatch_agreement", "holdout.turning"}


def test_motion_only_has_no_route_or_job_features() -> None:
    track = torch.zeros((6, 13))
    track[:, 0] = torch.arange(6)
    sensors = torch.zeros((6, 33))
    first = examples(track, 1., sensors, motion_only=True)
    track[:, 2] += 100
    track[:, 8:] = torch.randn(6, 5)
    sensors[:, 3:] = torch.randn(6, 30)
    second = examples(track, 1., sensors, motion_only=True)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
