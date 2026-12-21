import pytest
import torch

from scripts.path_history import history


@pytest.mark.parametrize("stride", [1, 20])
def test_history_integrates_only_observed_velocity_and_resets(stride: int) -> None:
    stream = torch.zeros(125, 3)
    stream[:, 0] = 1
    h = stream.unfold(0, 21, stride).transpose(1, 2)
    n = len(h)
    old = history(h, ["a"] * n, stride)
    assert old.shape == (n, 50)
    assert old[0, :10].sinh().tolist() == pytest.approx([0.5, 0, 0, -0.5, 0, 0, 0, 0, 0, 0.5], abs=1e-6)
    assert old[-1, 0].sinh().item() == pytest.approx(1)
    moved = h.clone()
    moved[-1, -1, :] = 9
    assert torch.equal(old[:-1], history(moved, ["a"] * n, stride)[:-1])
    both = history(torch.cat([h, h]), ["a"] * n + ["b"] * n, stride)
    assert torch.equal(old, both[n:])


def test_history_checks_the_clock_and_rejects_future_frames() -> None:
    rows = torch.zeros(4, 21, 3)
    rows[2, 0, 1] = 0.5
    with pytest.raises(ValueError):
        history(rows, ["same"] * 4, 20)
    with pytest.raises(ValueError):
        history(torch.zeros(4, 41, 3), ["same"] * 4, 20)
    with pytest.raises(ValueError):
        history(rows, ["a", "b", "b", "a"], 20)


def test_entire_course_is_absent_from_both_training_groups() -> None:
    from scripts.path_courses import partition
    from scripts.dynamics_trial import Bank
    from scripts.tii_dynamics import COURSES

    for k in ("piloted", "autonomous"):

        def sample(n: int, offset: int) -> Bank:
            files = [f"{k}-{i+offset}-{c}" for c in COURSES for i in range(n)]
            return Bank(torch.zeros(len(files), 41, 6), torch.zeros(len(files), 4, 25), files)

        fit, held = partition(sample(4, 0), sample(2, 4), COURSES[1])
        assert len(fit.flights) == 8 and len(held.flights) == 2
        assert all(not f.endswith(COURSES[1]) for f in fit.flights)
        assert all(f.endswith(COURSES[1]) for f in held.flights)
        with pytest.raises(ValueError):
            partition(sample(4, 0), sample(2, 0), COURSES[1])


def test_path_control_masks_only_new_inputs() -> None:
    from scripts.path_history import inputs

    x = torch.randn(15, 160)
    z = torch.randn(15, 64)
    y = x.clone()
    first, features = inputs((x, z), "control")
    assert torch.equal(first[:, :110], x[:, :110])
    assert torch.count_nonzero(first[:, 110:]) == 0
    assert torch.equal(features, z)
    assert torch.equal(inputs((x, z), "history")[0], y)


def test_pass_requires_recall_and_no_regression_in_each_mode() -> None:
    from scripts.path_history import passes

    def results() -> dict:
        return {
            arm: {
                mode: dict(
                    n=448,
                    correct=410,
                    accuracy=410 / 448,
                    macroRecall=0.91,
                    climbsCorrect=14,
                    climbs=15,
                    changed=dict(correct=199, n=218),
                )
                for mode in ("fixed", "adaptive")
            }
            for arm in ("control", "history")
        }

    assert passes(results(), "euroc")
    for key, value in [
        ("climbsCorrect", 13),
        ("macroRecall", 0.89),
        ("changed", dict(n=218, correct=196)),
    ]:
        s = results()
        s["history"]["fixed"][key] = value
        assert not passes(s, "euroc")
    s = results()
    s["control"]["adaptive"]["correct"] = 411
    assert not passes(s, "euroc")
