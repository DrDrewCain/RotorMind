import torch
import pytest
from torch.nn import functional as F
from scripts.flight_update import update, clips, past_outcomes, replay


def inputs():
    gen = torch.Generator().manual_seed(153)
    base = torch.randn(2, 8, 4, 7, generator=gen)
    keys = F.normalize(torch.randn(2, 8, 7, 24, generator=gen), dim=-1)
    observed = torch.randint(7, (2, 8, 4), generator=gen)
    return base, keys, observed


def test_update_uses_only_completed_feedback_and_learns_through_it():
    b, k, y = inputs()
    k.requires_grad_()
    a = update(b, k, y)
    torch.testing.assert_close(a[:, 0], b[:, 0])
    error = F.one_hot(y[:, 1], 7) - b[:, 0].softmax(-1)
    fast = 0.55 * k[:, 0].transpose(1, 2) @ error.transpose(1, 2)
    torch.testing.assert_close(
        a[:, 1], b[:, 1] + (fast.transpose(1, 2) @ k[:, 1].transpose(1, 2)).clamp(-2, 2)
    )
    a[:, -1].square().mean().backward()
    assert k.grad is not None and k.grad[:, 0].abs().sum() > 0
    y[:, 0] = 0
    y[:, 4:] = 0
    b[:, 4:] = 0
    torch.testing.assert_close(a[:, :4], update(b, k, y)[:, :4])


def test_stream_resets_and_rejects_interleaved_segments():
    b, k, y = inputs()
    ids = ["a"] * 8 + ["b"] * 8
    out = replay(b.flatten(0, 1), k.flatten(0, 1), y.flatten(0, 1), ids)
    torch.testing.assert_close(out, update(b, k, y).flatten(0, 1))
    with pytest.raises(ValueError):
        replay(b.flatten(0, 1), k.flatten(0, 1), y.flatten(0, 1), ids[:-1] + ["a"])
    with pytest.raises(ValueError):
        update(b, k, y[:, :7])


def test_observations_end_at_issue_never_use_future_labels():
    x = torch.zeros(2, 41, 6)
    x[:, [5, 10, 15, 20], 1] = torch.tensor([1.0, -1.0, 0.0, 1.0])
    x[:, 21:] = torch.nan
    torch.testing.assert_close(past_outcomes(x), torch.tensor([[3, 4, 0, 3], [3, 4, 0, 3]]))


def test_sampling_preserves_cadence_and_flight_boundaries():
    idx = clips(["a"] * 302 + ["b"] * 300 + ["c"] * 301)
    assert idx.shape == (3, 16)
    assert torch.equal(idx[:, 0], torch.tensor([0, 1, 602]))
    assert (idx.diff(dim=1) == 20).all()
    with pytest.raises(ValueError):
        clips(["a"] * 300)


def test_fleet_split_requires_all_aircraft_and_rejects_repeated_sources():
    from scripts.fleet_field import index, AIRFRAMES
    import copy

    spec = {
        f"test_3_random_{i}": {
            "url": f"archive{i}",
            **{air: {k: f"{air}{i}{k}" for k in ("mocap.csv", "imu_px4.csv")} for air in AIRFRAMES},
        }
        for i in range(16)
    }
    assert len(index(spec, set())) == 48
    duplicate = copy.deepcopy(spec)
    duplicate["test_3_random_1"]["ifo003"] = spec["test_3_random_0"]["ifo001"]
    with pytest.raises(ValueError):
        index(duplicate, set())
    del duplicate["test_3_random_1"]["ifo003"]
    with pytest.raises(ValueError):
        index(duplicate, set())
    with pytest.raises(ValueError):
        index(spec, {"ifo0011mocap.csv"})
    with pytest.raises(ValueError):
        index({**spec, "../wrong": spec.pop("test_3_random_0")}, set())


def test_fleet_gate_uses_whole_sessions_and_each_airframe():
    from scripts.update_trial import passes
    from copy import deepcopy

    m = dict(
        accuracy=0.91,
        correct=3640,
        macroRecall=0.91,
        climbs=44,
        climbsCorrect=40,
        changed=dict(n=500, correct=450),
        steady=dict(n=3500),
    )
    arm = dict(
        fixed=m, adaptive=deepcopy(m), intervals=dict(fixed=[0.90, 0.93], adaptive=[0.90, 0.93])
    )
    scores = {a: deepcopy(arm) for a in ("learned", "control", "rotor")}
    support = dict(sessions=16, tracks=48, n=4000, classes=7, airframes=[0.92] * 6)
    assert passes(scores, support)
    for param, value in [
        ("sessions", 15),
        ("n", 2900),
        ("classes", 6),
        ("tracks", 47),
        ("airframes", [0.92] * 5 + [0.89]),
    ]:
        assert not passes(scores, {**support, param: value})
    scores["learned"]["intervals"]["adaptive"][0] = 0.89
    assert not passes(scores, support)
    scores["learned"]["intervals"]["adaptive"][0] = 0.90
    scores["control"]["adaptive"]["correct"] += 1
    assert not passes(scores, support)


def test_incremental_observer_agrees_with_unroll_and_cannot_consume_twice():
    from scripts.flight_update import Learner
    from scripts.flight_observer import Observer
    from scripts.flight_dynamics import Dynamics
    from scripts.instrument_motion import encode
    from scripts.inertial_stream import Windows

    gen = torch.Generator().manual_seed(297)
    x = torch.randn(121, 6, generator=gen)
    h = x[torch.arange(6)[:, None] * 20 + torch.arange(21)]
    s = torch.randn(6, 20, 12, generator=gen)
    net = Dynamics().eval()
    model = Learner().eval()
    signals = encode(Windows(h, s, torch.empty(0)), net)
    raw = model.model(signals).logits
    batch = update(raw[None], model.keys(signals, raw)[None], past_outcomes(h)[None])[0]
    online = Observer(net, model)
    for i in range(len(h)):
        item = online.issue(i, h[i], s[i])
        assert item["updates"] == i
        assert item["forecast"] == batch[i].argmax(1).tolist()
        assert item["feedback"] == (i - 1 if i else None)
        with pytest.raises(ValueError):
            online.issue(i, h[i], s[i])
    with pytest.raises(ValueError):
        online.issue(6, h[1], s[1])
    with pytest.raises(ValueError):
        online.issue(6, x[:41], s[-1])
    with pytest.raises(ValueError):
        online.issue(6, h[-1], s[-1] * torch.nan)
    reset = online.issue(10, h[0], s[0])
    assert (
        reset["updates"] == 0
        and reset["feedback"] is None
        and reset["forecast"] == raw[0].argmax(1).tolist()
    )


def test_feedback_rejects_mismatched_intermediate_points():
    from scripts.inertial_stream import Stream, Windows
    from scripts.update_trial import validate_history

    series = torch.zeros(3, 41, 6)
    g = Stream(Windows(series, torch.zeros(3, 20, 12), torch.empty(0)), ["a", "a", "b"])
    series[2, 5, 0] = 1.0
    validate_history(g)
    series[1, 5, 0] = 1.0
    with pytest.raises(ValueError):
        validate_history(g)
