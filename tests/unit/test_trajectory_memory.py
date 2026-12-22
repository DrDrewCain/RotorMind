import pytest
import torch
from scripts.trajectory_memory import profile, replay


def test_memory_only_sees_resolved_targets_and_resets() -> None:
    x = torch.ones(60, 2)
    y = torch.ones(60, 3)
    q = torch.zeros(3, 2)
    now = torch.tensor([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    target = torch.tensor([[2.0, 0.0, 1.0], [3.0, 0.0, 0.0], [-3.0, 0.0, 0.0]])
    fixed, adaptive = replay(x, y, q, now, target, ["one", "one", "two"])
    assert torch.equal(fixed[0], adaptive[0]) and torch.equal(fixed[2], adaptive[2])
    assert not torch.equal(fixed[1], adaptive[1])
    changed = target.clone()
    changed[1:] *= -1
    assert torch.equal(adaptive, replay(x, y, q, now, changed, ["one", "one", "two"])[1])
    with pytest.raises(ValueError, match="Unconfirmed"):
        replay(x, y, q, now, target.flip(0), ["one", "one", "two"])


def test_history_blocks_outcome_and_rejects_nonfinite_values() -> None:
    history = torch.rand(51, 21, 6)
    z = torch.rand(51, 64)
    a, b = profile(history, z, 50)
    z[-1] *= 500
    c, d = profile(history, z, 50)
    assert torch.equal(a, c) and torch.equal(b[:-1], d[:-1]) and not torch.equal(b[-1], d[-1])
    with pytest.raises(ValueError):
        profile(torch.rand(51, 41, 6), z, 50)
    history[3, 1, 0] = float("nan")
    with pytest.raises(ValueError):
        profile(history, z, 50)


def test_outcome_cannot_change_an_earlier_estimate() -> None:
    gen = torch.Generator().manual_seed(81)
    x = torch.randn(50, 4, generator=gen)
    y = torch.randn(50, 3, generator=gen)
    q = torch.randn(7, 4, generator=gen)
    v = torch.randn(8, 3, generator=gen)
    full = replay(x, y, q, v[:-1], v[1:], ["A"] * 7)
    partial = replay(x, y, q[:4], v[:4], v[1:5], ["A"] * 4)
    for a, b in zip(full, partial, strict=True):
        torch.testing.assert_close(a[:4], b)


def test_holdout_discards_whole_course_before_scaling() -> None:
    from scripts.course_transfer import folds
    from scripts.tii_dynamics import COURSES

    train = [str(i) + "-" + k for k in COURSES for i in range(4)]
    test = [str(i) + "-" + k for k in COURSES for i in range(4, 6)]
    seen = []
    for course, training, query in folds(train, test):
        assert len(training) == 8 and len(query) == 2
        assert all(not train[j].endswith(course) for j in training)
        assert all(test[j].endswith(course) for j in query)
        seen.extend(query.tolist())
    assert sorted(seen) == list(range(6))
    with pytest.raises(ValueError):
        list(folds(train, test[:-1] + [train[0]]))
