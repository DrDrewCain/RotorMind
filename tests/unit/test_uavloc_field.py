from __future__ import annotations

import json
import numpy as np
import pytest
import torch
from scripts.uavloc_field import decode, split, observe_stream, check_overlap, passes
from scripts.direction_chain import Chain, observe
from scripts.chain_trial import predict
from scripts.dynamics_trial import Bank, Dynamics


def poses(n=120):
    r = np.diag([1.0, -1.0, -1.0])
    return {
        f"{i*.05:.2f}": np.column_stack([r, [0.0, 0.0, i * 0.05]]).ravel().tolist()
        for i in range(n)
    }


def test_past_pose_only_and_reset_after_gap():
    p = poses()
    t, x = decode(json.dumps(p).encode())
    chunks, meta = split(t, x)
    assert len(chunks) == 1 and meta["gaps"] == 0
    expected = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    torch.testing.assert_close(chunks[0], expected.expand_as(chunks[0]))
    # A 10 ms late pose must not influence the preceding 50 ms grid point.
    t[24] += 1
    x[24, 0, 3] = 99
    delayed = split(t, x)[0][0]
    assert delayed[21, 0] == 0 and delayed[22, 0] == 0
    x[24, 0, 3] = 0
    t[60:] += 200
    blocks, meta = split(t, x)
    assert len(blocks) == 2 and meta["gaps"] == 1
    assert sum(len(z) for z in blocks) == 114


def test_refuse_duplicate_keys_and_invalid_rotations():
    p = poses(3)
    raw = json.dumps(p)
    with pytest.raises(ValueError):
        decode((raw[:-1] + "," + raw[1:]).encode())
    p["0.05"][0] = 0
    with pytest.raises(ValueError):
        decode(json.dumps(p).encode())
    with pytest.raises(ValueError):
        decode(b"{}")


def test_reject_duplicate_windows_with_distinct_ids():
    series = torch.randn(2, 41, 6)
    b = Bank(series, torch.empty(0), ["a", "b"])
    with pytest.raises(ValueError, match="overlap"):
        check_overlap(b, [Bank(series.clone(), torch.empty(0), ["c", "d"])])
    with pytest.raises(ValueError, match="duplicate"):
        check_overlap(Bank(series[[0, 0]], torch.empty(0), ["a", "b"]), [])


def test_stream_scores_before_learning_with_no_future_inputs():
    g = torch.Generator().manual_seed(92)
    track = torch.randn(241, 6, generator=g)
    batch = track[torch.arange(11)[:, None] * 20 + torch.arange(41)]
    group = Bank(batch, torch.empty(0), ["a/0"] * 8 + ["a/1"] * 3)
    enc = Dynamics().eval()
    model = Chain(True).eval()
    x, ids = observe(group, enc)
    scores = predict(model, x, ids, batch[:, 20, :3], group.flights)
    events = list(observe_stream(group, enc, model, False))
    ordered = sorted(events, key=lambda e: e["index"])
    assert len(ordered) == 11 and ordered[8]["feedback"] is None
    for i, row in enumerate(ordered):
        assert row["raw"] == [int(s[i].argmax()) for s in scores]
        assert row["observed"] == row["now"]
        assert row["feedback"] == (row["t"] - 1 if row["t"] else None)
        assert "actual" not in row
    hidden = batch.clone()
    hidden[:, 21:] = torch.nan
    repeat = list(observe_stream(Bank(hidden, torch.empty(0), group.flights), enc, model, False))
    assert repeat == events


def test_gate_rejects_high_accuracy_on_steady_motion_alone():
    score = dict(
        n=4000,
        accuracy=0.99,
        macroRecall=0.98,
        correct=3960,
        climbs=45,
        climbsCorrect=44,
        changed=dict(n=320, correct=301),
        steady=dict(n=3680, correct=3659),
    )
    item = dict(
        fixed=score, adaptive=score, intervals=dict(fixed=[0.96, 0.99], adaptive=[0.96, 0.99])
    )
    arms = dict(raw=item, short=item, long=item)
    assert passes(arms, 13, [100] * 7)
    assert not passes(arms, 12, [100] * 7)
    score["changed"]["correct"] = 280
    assert not passes(arms, 13, [100] * 7)


def test_clock_closes_terminal_forecasts_without_double_updates(tmp_path):
    from scripts.uavloc_field import replay, verify

    track = torch.randn(181, 6, generator=torch.Generator().manual_seed(7))
    batch = track[torch.arange(8)[:, None] * 20 + torch.arange(41)]
    group = Bank(batch, torch.empty(0), ["a/0"] * 3 + ["b/0"] * 4 + ["b/1"])
    enc, model = Dynamics().eval(), Chain(True).eval()
    rows = replay(group, enc, model, tmp_path, False)
    result = verify(group, enc, model, rows, tmp_path)
    assert result["progress"]["n"] == 8
    assert result["progress"]["updates"] == 5
    assert result["flights"] == 2
    assert not result["passed"]
    assert (
        sum(
            json.loads(v).get("terminal", False)
            for v in (tmp_path / "journal.jsonl").read_text().splitlines()
        )
        == 3
    )
    rows[0]["long"][0] = -1
    with pytest.raises(ValueError, match="Withholding"):
        verify(group, enc, model, rows, tmp_path)
