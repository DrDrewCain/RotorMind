"""Small fixtures for clock, embargo and model isolation checks only."""

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.public_flight import trajectories, hardware
from scripts.context_trial import examples, fit
from scripts.dynamics_trial import Bank, Dynamics
from scripts.flight_context import Context
from scripts.world_adapter import fingerprint


def measured(n: int = 101) -> tuple[dict, dict, dict, dict]:
    t = np.arange(n, dtype=np.int64) * 50000
    one = np.ones(n, dtype=np.int32)
    z = one * 0
    a = dict(
        timestamp=t,
        vx=z,
        vy=t / 1e6,
        vz=one,
        v_xy_valid=one,
        v_z_valid=one.copy(),
        vxy_reset_counter=z.copy(),
        vz_reset_counter=z.copy(),
    )
    q = dict(
        timestamp=t,
        quat_reset_counter=z.copy(),
        **{f"q[{i}]": one if not i else z for i in range(4)},
    )
    return (
        a,
        q,
        dict(timestamp=t, landed=z.copy()),
        dict(timestamp=t, hil_state=z, is_vtol=z, vehicle_type=one, arming_state=2 * one),
    )


def test_causal_trajectory_clock_and_reset() -> None:
    d = measured()
    (s,) = trajectories(*d)
    assert s.shape == (4, 41, 6)
    assert torch.equal(s[:-1, 20:], s[1:, :21])
    assert s[0, 20].tolist() == [1, -1, 0, 0, 1, 0]
    d[0]["vy"][21:] = 99
    (altered,) = trajectories(*d)
    assert torch.equal(s[0, :21], altered[0, :21])
    d[1]["quat_reset_counter"][50:] += 1
    assert [len(x) for x in trajectories(*d)] == [1, 1]


@pytest.mark.parametrize(
    "idx,key,value",
    [(0, "vxy_reset_counter", 1), (0, "v_z_valid", 0), (2, "landed", 1), (3, "arming_state", 1)],
)
def test_no_bridge(idx: int, key: str, value: int) -> None:
    d = measured(79)
    d[idx][key][39] = value
    assert not trajectories(*d)


def test_time_gaps_and_hardware() -> None:
    d = measured(79)
    for k, v in d[1].items():
        d[1][k] = np.delete(v, [38, 39, 40])
    assert not trajectories(*d)
    d[3]["hil_state"] = np.ones(79)
    with pytest.raises(ValueError):
        trajectories(*d)
    assert hardware("PX4_FMU_V6X", 0)
    assert not any(hardware(n, h) for n, h in (("SITL", 0), ("PX4_SIM", 0), ("FMU", 1), ("", 0)))


def test_joint_updates_and_immutable_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scripts.context_trial.EPOCHS", 1)
    monkeypatch.setattr("scripts.context_trial.STEPS", 1)
    p = Context().eval().requires_grad_(False)
    enc = Dynamics().eval().requires_grad_(False)
    before = [fingerprint(m) for m in (p, enc)]
    data = torch.randn(350, 6)[torch.arange(16)[:, None] * 20 + torch.arange(41)]
    group = examples(Bank(data, torch.empty(0), ["a"] * 16), enc, 1)
    child = Dynamics()
    child.load_state_dict(enc.state_dict())
    model = fit([group], "attention", tmp_path, parent=p, joint=child, series=[data])
    assert before == [fingerprint(m) for m in (p, enc)]
    assert before[0] != fingerprint(model)
    for m, original in zip(
        (child.encoder, child.step, child.velocity), (enc.encoder, enc.step, enc.velocity)
    ):
        assert fingerprint(m) != fingerprint(original)


def test_transfer_requires_both_modes_and_enough_independent_support() -> None:
    from scripts.public_trial import passes, RULES
    from scripts.util_trial import subset

    rows = [dict(now=(i + 1) % 7, actual=i % 7, fixed=i % 7, adaptive=i % 7) for i in range(700)]
    scores = {rule: subset(rows) for rule in RULES}
    scores["joint"]["intervals"] = {"fixed": [0.90, 1.0], "adaptive": [0.90, 1.0]}
    assert passes(scores, "transfer", 10)
    assert not passes(scores, "transfer", 9)
    scores["joint"]["intervals"]["fixed"][0] = 0.899
    assert not passes(scores, "transfer", 10)
    scores["joint"]["intervals"]["fixed"][0] = 0.91
    scores["joint"]["adaptive"]["predictedClimbs"] = 112
    assert not passes(scores, "transfer", 10)
    scores["joint"]["adaptive"]["predictedClimbs"] = 100
    scores["joint"]["fixed"]["changed"]["correct"] = 629
    assert not passes(scores, "transfer", 10)


def test_preserve_causal_feedback_across_separate_encoders(tmp_path: Path) -> None:
    from scripts.context_climb import compare_streams
    from scripts.public_trial import RULES

    data = torch.randn(81, 6)[torch.arange(3)[:, None] * 20 + torch.arange(41)]
    bank = Bank(data, torch.empty(0), ["log/0"] * 3)
    models = {rule: (Dynamics().eval(), Context().eval()) for rule in RULES}
    for rule in models:
        (tmp_path / rule).mkdir()
    results = compare_streams(tmp_path, models, {"euroc": bank}, False)
    assert results["total"] == results["n"] == results["tick"] == 3
    assert set(results["scores"]["euroc"]) == set(RULES)
    for rule in RULES:
        assert (tmp_path / rule / "euroc-attention.jsonl").is_file()


def test_motion_overlap_and_probes_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from hashlib import sha256
    from scripts import public_flight as public

    key = "f" * 36
    name = sha256(key.encode()).hexdigest()[:16]
    folder = tmp_path / "transfer"
    folder.mkdir()
    plan = [dict(partition="transfer", group="position", log_id=key)]
    payload = folder / (name + ".npz")
    payload.write_bytes(b"x")
    meta = dict(
        id=name,
        group="position",
        partition="transfer",
        source="https://review.px4.io/plot_app?log=" + key,
        hardware="PX4_FMU_V6",
        hitl=0,
        size=1,
        sha="c" * 64,
        payload=public.digest(payload),
    )
    (folder / (name + ".json")).write_text(json.dumps(meta))
    (series,) = trajectories(*measured())
    monkeypatch.setattr(public, "read_windows", lambda _: [series])
    with pytest.raises(ValueError, match="Probes"):
        public.cohort(tmp_path, plan, "probe", [])
    with pytest.raises(ValueError, match="Repeated motion"):
        public.cohort(
            tmp_path, plan, "transfer", [Bank(series, torch.empty(0), ["old"] * len(series))]
        )
    payload.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unverified log"):
        public.cohort(tmp_path, plan, "transfer", [])


def test_world_velocity_scores_and_clock() -> None:
    from scripts.public_trial import vector_report, check_history

    (series,) = trajectories(*measured())
    bank = Bank(series, torch.empty(0), ["flight"] * len(series))
    check_history(bank)
    scored = vector_report(bank, series[:, 25::5, :3])
    assert [r["ms"] for r in scored] == [250, 500, 750, 1000]
    assert all(r["skill"] == 1.0 and r["vector_rmse"] == 0.0 for r in scored)
    repeated = vector_report(bank, series[:, 20:21, :3].expand(-1, 4, -1))
    assert repeated[-1]["skill"] == 0.0
    assert repeated[-1]["vector_rmse"] == 1.0
    series[2, 4, 1] += 1.0
    with pytest.raises(ValueError, match="clock"):
        check_history(bank)


def test_boundary_batch_equals_separate_causal_replays() -> None:
    from scripts.flight_context import update
    from scripts.public_edges import boundary_group
    from scripts.flight_update import segments

    (a,) = trajectories(*measured(281))
    names = ["a"] * 2 + ["b"] * (len(a) - 2)
    b = Bank(a, torch.empty(0), names)
    g = boundary_group(b, Dynamics().eval().requires_grad_(False))
    assert len(g.clips) == len(names)
    assert g.clips[-1, :4].tolist() == [len(names) - 1, 0, 1, 2]
    assert g.episodes is not None
    series = g.episodes[g.clips[-1:]]
    past = g.past[g.clips[-1:]]
    base = torch.randn(1, 16, 4, 7)
    q, k = torch.randn(2, 1, 16, 7, 16)
    combined = update(base, q, k, past, True, episodes=series)
    groups = series[0].diff(prepend=series[0, :1]).ne(0).cumsum(0)
    for i, j in segments([str(g) for g in groups.tolist()]):
        expected = update(base[:, i:j], q[:, i:j], k[:, i:j], past[:, i:j], True)
        torch.testing.assert_close(combined[:, i:j], expected)


def test_climb_start_is_measured_from_observed_direction() -> None:
    from scripts.public_trial import climb_breakdown

    entries = [
        dict(now=3, actual=3, fixed=3, adaptive=3),
        dict(now=0, actual=3, fixed=3, adaptive=0),
        dict(now=4, actual=1, fixed=3, adaptive=0),
        dict(now=3, actual=0, fixed=3, adaptive=3),
    ]
    s = climb_breakdown(entries)
    assert s["adaptive"]["start"] == dict(correct=0, n=1, falseAlarms=0)
    assert s["fixed"]["start"] == dict(correct=1, n=1, falseAlarms=1)
    assert s["adaptive"]["ongoing"] == dict(correct=1, n=1, falseAlarms=1)
    assert s["fixed"]["ongoing"] == s["adaptive"]["ongoing"]


def test_armed_diagnostic_preserves_liftoff_but_never_stitches_disarmed_samples():
    from scripts.public_flight import tracks

    a, q, land, status = measured(101)
    land["landed"][:55] = 1
    normal = tracks(a, q, land, status)
    full = tracks(a, q, land, status, include_ground=True)
    assert len(normal) == len(full) == 1
    assert normal[0][0][0] == 55 * 50000
    assert full[0][0][0] == 0
    assert torch.equal(normal[0][1], full[0][1][55:])
    status["arming_state"][50] = 1
    parts = tracks(a, q, land, status, include_ground=True)
    assert [len(t) for t, _ in parts] == [50, 50]
    land["landed"][35] = 3
    assert len(tracks(a, q, land, status, include_ground=True)) == 1
