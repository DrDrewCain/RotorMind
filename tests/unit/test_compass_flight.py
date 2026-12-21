import pytest
import torch
from torch.nn.functional import normalize

from scripts.compass_flight import Compass, compass_inputs, turn, turn_ids, world_frame
from scripts.flight_context import update
from scripts.force_flight import Force, history, integrate, objective, labels
from scripts.flight_dynamics import Dynamics
from scripts.flight_update import past_outcomes
from scripts.motion_experts import features, route
from scripts.train_flight import directions


def sample():
    torch.manual_seed(912)
    track = torch.randn(8, 41, 6)
    track[:, :, 3:] = normalize(track[:, :, 3:], dim=-1)
    track[:4, :, :3] *= 2
    return track


def test_quarter_turns_preserve_vertical_and_original_target_frame():
    v = sample()[:, :21, :3].reshape(-1, 3)
    for angle in range(4):
        w = turn(v, angle)
        torch.testing.assert_close(w[:, 1], v[:, 1])
        torch.testing.assert_close(turn(w, -angle), v, rtol=0, atol=0)
        assert torch.equal(directions(w), turn_ids(angle)[directions(v)])
    with pytest.raises(ValueError):
        turn(v[:, :2], 1)


def test_native_model_keeps_original_scores_and_requires_only_history():
    s = sample()
    h = s[:, :21]
    enc = Dynamics().eval()
    head = Force("learned").eval()
    base = Compass(False).eval()
    base.load_state_dict(head.state_dict())
    x, r = compass_inputs(h, enc)
    torch.testing.assert_close(x[:, :110], features(h))
    torch.testing.assert_close(x[:, 174:185], history(h))
    assert torch.equal(r, route(h))
    for before, after in zip(head.estimate(x[:, :185], r), base.estimate(x, r), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    with pytest.raises(ValueError):
        compass_inputs(s, enc)
    with pytest.raises(ValueError):
        base(x[:, :-1], r)


def test_fixed_velocity_and_adaptive_direction_follow_the_same_frame():
    h = sample()[:, :21]
    enc = Dynamics().eval()
    head = Compass(True).eval()
    # Exercise nonzero correction terms that are zero at initialization.
    with torch.no_grad():
        head.scorer[-1].weight.normal_(std=0.05)
        head.effect[-1].weight.normal_(std=0.05)

    def predict(scene):
        x, r = compass_inputs(scene, enc)
        logits, q, k, z = head.estimate(x, r)
        after = update(logits[None], q[None], k[None], past_outcomes(scene)[None], True)
        return logits, after[0], integrate(history(scene), z, "learned")

    fixed, adaptive, speed = predict(h)
    for i in range(1, 4):
        f, a, v = predict(turn(h.reshape(-1, 3), i).reshape_as(h))
        torch.testing.assert_close(f[:, :, turn_ids(i)], fixed, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a[:, :, turn_ids(i)], adaptive, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v, turn(speed, i), atol=1e-5, rtol=1e-5)


def test_four_views_leave_one_supervised_example_and_backpropagate():
    s = sample()
    x, r = compass_inputs(s[:, :21], Dynamics().eval())
    head = Compass(True)
    y, q, k, z = head.estimate(x, r)
    assert y.shape == (8, 4, 7) and q.shape == k.shape == (8, 7, 16)
    assert z.shape == (8, 4, 8)
    (y.square().mean() + objective(z, labels(s, None), x[:, 174:185])).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())
    with pytest.raises(ValueError):
        world_frame(z[:, :, :-1], 1)


@torch.inference_mode()
def test_diagnostic_counts_each_history_once_and_rejects_an_unmatched_trace():
    from scripts.compass_trial import consistency

    x, expert = compass_inputs(sample()[:, :21], Dynamics().eval())
    model = Compass(True).eval()
    logits, _, _ = model(x, expert)
    rows = [{"fixed": int(y)} for y in logits[:, -1].argmax(1)]
    report = consistency(model, x, expert, rows)
    assert report["n"] == 8 and report["disagree"] == 0
    assert report["maxDifference"] < 1e-5
    rows[-1]["fixed"] = (rows[-1]["fixed"] + 1) % 7
    with pytest.raises(ValueError, match="original prediction"):
        consistency(model, x, expert, rows)


def test_change_audit_distinguishes_bad_timing_from_wrong_alternative():
    from scripts.compass_errors import breakdown

    # Two steady endpoints, one early change, one late change and one change at 500 ms.
    path = torch.zeros(5, 21, dtype=torch.long)
    path[1, 3] = 1
    path[2, 1:] = 1
    path[3, 11:] = 2
    path[4, 10:] = 3
    logits = torch.zeros(5, 7)
    logits[:, 0] = 2
    logits[:, 1] = 1
    logits[1, 1] = 3
    logits[4, 3] = 3
    result = breakdown(logits, path)
    assert result["correct"] == 2
    assert result["falseChange"] == 1
    assert result["missedChange"] == 2
    assert result["wrongAlternative"] == 1
    assert result["perfectSwitch"] == 4
    assert result["late"] == {"n": 1, "correct": 0, "bestAlternative": 0}
    assert result["early"] == {"n": 2, "correct": 1, "bestAlternative": 2}
    with pytest.raises(ValueError):
        breakdown(logits, path[:, :-1])
    logits[0, 3] = torch.nan
    with pytest.raises(ValueError):
        breakdown(logits, path)


def test_feedback_changes_neither_an_earlier_issue_nor_the_next_aircraft():
    from scripts.compass_errors import delayed

    torch.manual_seed(913)
    base = torch.randn(5, 4, 7)
    keys = torch.randn(5, 7, 16)
    past = torch.zeros(5, 4, dtype=torch.long)
    ids = ["first"] * 3 + ["second"] * 2
    before = delayed(base, keys, keys, past, ids)
    past[2, -1] = 1
    after = delayed(base, keys, keys, past, ids)
    torch.testing.assert_close(before[:2], after[:2])
    torch.testing.assert_close(before[3:], after[3:])
    torch.testing.assert_close(after[[0, 3]], base[[0, 3], -1])
    assert not torch.equal(before[2], after[2])
