import numpy as np
import pytest

from scripts.cycle_memory import Cycle, find_cycle


def test_alternating_axis_and_matching_axis_produce_one_prediction() -> None:
    t = np.arange(81) / 20
    v = np.stack([np.cos(np.pi * t), np.sin(2 * np.pi * t), np.sin(np.pi * t)], 1)
    match = find_cycle(v, True)
    assert match is not None and match.direction == 2
    assert match.lag == 20 and match.signs == (-1, 1, -1)
    assert find_cycle(v[:60], True) is None
    assert find_cycle(np.ones_like(v), True) is None


def test_missing_clock_and_invalid_velocity_rejected() -> None:
    model = Cycle(True)
    h = np.ones((21, 3))
    result = model.issue(h, 1, 1)
    assert result.fixed == result.adaptive == 1 and result.feedback is None
    with pytest.raises(ValueError):
        model.issue(h * 2, 2, 2)
    with pytest.raises(ValueError):
        model.issue(h * np.nan, 0, 0)
    with pytest.raises(ValueError):
        model.issue(h, 1, 7)


def test_feedback_is_once_and_comes_only_from_next_observation() -> None:
    model = Cycle(True)
    x = np.arange(121) / 20
    v = np.column_stack([np.cos(np.pi * x), np.zeros_like(x), np.sin(np.pi * x)])
    issued = [model.issue(v[i : i + 21], 0, 0) for i in range(0, 100, 20)]
    assert [r.feedback for r in issued] == [None, 0, 1, 2, 3]
    assert issued[2].adaptive == 1
    assert issued[2].wins == 0
    assert issued[3].wins == 1
    v[100:] = 0
    assert issued[3].wins == 1


def test_motion_buffer_is_bounded_and_ignores_constant_velocities() -> None:
    model = Cycle(True)
    h = np.ones((21, 3))
    for _ in range(40):
        model.issue(h, 1, 1)
    assert len(model.track) <= 521
    assert model.pending is None and model.wins == model.losses == 0


def test_disable_on_persistent_losses(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import cycle_memory

    match = cycle_memory.Match(2, 20, (1, 1, 1), 0.0)
    monkeypatch.setattr(cycle_memory, "find_cycle", lambda v, reflect: match)
    model = Cycle(True)
    h = np.tile([1.0, 0.0, 0.0], (21, 1))
    rows = [model.issue(h, 1, 1) for _ in range(5)]
    assert rows[0].adaptive == 2 and rows[0].losses == 0
    assert rows[-1].adaptive == 1 and rows[-1].fixed == 2
    assert rows[-1].losses > 3


def test_stream_prefix_reset_and_interleaving_guards() -> None:
    import torch
    from scripts.cycle_trial import replay

    h = torch.ones((6, 21, 3))
    controls = [(2, 1)] * 6
    keys = ["a"] * 3 + ["b"] * 3
    rows = replay(h, keys, controls, True)
    assert [r["feedback"] for r in rows] == [None, 0, 1, None, 0, 1]
    assert rows[:3] == replay(h[:3], keys[:3], controls[:3], True)
    with pytest.raises(ValueError):
        replay(h, ["a", "b", "a", "a", "b", "c"], controls, False)
    with pytest.raises(ValueError):
        replay(torch.ones((6, 41, 3)), keys, controls, True)
