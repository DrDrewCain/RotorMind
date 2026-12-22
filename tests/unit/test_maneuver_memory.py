import numpy as np
import pytest
from scripts.maneuver_memory import History, match


def test_long_memory_recovers_an_unseen_continuation_from_earlier_in_this_flight():
    rng = np.random.default_rng(2)
    period = rng.normal(size=(300, 3))
    period[210] = [0, 2, 0]
    past = np.concatenate([period, period[:201]])
    assert match(past, 20) is None
    suggestion = match(past, 360)
    assert suggestion is not None
    assert suggestion.direction == 3 and suggestion.delay == 300
    # Two equally good previous matches disagree, so the learner should defer.
    other = period.copy()
    other[210] = [0, -2, 0]
    assert match(np.concatenate([other, past]), 360) is None
    assert match(np.zeros((1000, 3)), 360) is None


def test_one_issued_event_per_second_and_cold_restart():
    h = np.zeros((21, 3))
    m = History(20)
    for i in range(50):
        x = m.issue(i, h, 1, 2)
        assert (x.fixed, x.adaptive) == (1, 2)
        assert len(m.track) <= 361
    assert len(m.track) == 361
    with pytest.raises(ValueError):
        m.issue(49, h, 0, 0)
    with pytest.raises(ValueError):
        m.issue(50, h + 1, 0, 0)
    with pytest.raises(ValueError):
        m.issue(50, np.zeros((41, 3)), 0, 0)
    assert m.last == 49
    m.issue(51, h + 1, 1, 1)
    assert len(m.track) == 11 and m.pending is None


def test_only_measurement_after_issue_can_settle_a_disagreement():
    rng = np.random.default_rng(17)
    track = rng.normal(size=(300, 3))
    track[210] = [0, 1, 0]
    stream = np.tile(track, (2, 1))
    m = History(360)
    for i in range(50):
        h = np.repeat(stream[i * 10 : i * 10 + 11], 2, axis=0)[:21]
        r = m.issue(i, h, 0, 0)
    assert r.vote.direction == 3
    pending = m.pending
    assert pending is not None
    assert pending[1] == 3
    prev = m.counts.copy()
    m.issue(50, np.repeat(stream[500:511], 2, axis=0)[:21], 0, 0)
    np.testing.assert_allclose(m.counts[pending[0]], prev[pending[0]] * 0.98 + [1, 0])


def test_forecast_is_settled_by_the_end_of_the_next_measured_window(tmp_path):
    import torch
    import json
    from scripts.maneuver_trial import evaluate
    from scripts.recorded_words import digest

    # Last measurements are 1,2,3. Compare to the endpoints at 2,3,4.
    v = torch.zeros(81, 3)
    v[:, 0] = torch.arange(81) / 20
    h = torch.stack([v[i : i + 21] for i in (0, 20, 40)])
    y = v[[40, 60, 80]]
    p = tmp_path / "base.jsonl"
    p.write_text(
        "".join(
            json.dumps(
                dict(
                    file="x",
                    t=i,
                    feedback=i - 1 if i else None,
                    now=1,
                    actual=1,
                    fixed=1,
                    adaptive=1,
                )
            )
            + "\n"
            for i in range(3)
        )
    )
    r = evaluate("unit", h, y, ["x"] * 3, p, digest(p), tmp_path)
    assert r["long"]["adaptive"]["correct"] == 3
    with pytest.raises(ValueError, match="alignment"):
        evaluate("unit", h, y + 1, ["x"] * 3, p, digest(p), tmp_path)


def test_online_observer_retains_only_completed_maneuvers_and_resets():
    import torch
    from scripts.flight_dynamics import Dynamics
    from scripts.flight_observer import MemoryObserver
    from scripts.flight_rollout import Rollout

    rng = torch.Generator().manual_seed(12)
    track = torch.randn(600, 6, generator=rng).repeat(2, 1)
    sensors = torch.randn(20, 12, generator=rng)
    observer = MemoryObserver(Dynamics().eval(), Rollout(supervise=True).eval(), "long")
    expected = History(360)
    for i in range(51):
        h = track[i * 20 : i * 20 + 21]
        row = observer.issue(i, h, sensors)
        vote = expected.issue(i, h[:, :3].numpy(), row["baseFixed"][-1], row["baseAdaptive"])
        assert row["forecast"][-1] == vote.adaptive and row["fixed"][-1] == vote.fixed
        assert row["vote"] == (vote.vote._asdict() if vote.vote else None)
    assert row["vote"]["delay"] == 300
    row = observer.issue(52, track[:21], sensors)
    assert row["updates"] == 0 and row["vote"] is None
    assert row["feedback"] is None and len(observer.history.track) == 11
