import pytest
import torch
from torch import nn

from scripts.flight_jepa import MotionJEPA
from scripts.flight_recall import HZ, assess, encode, features, neighbors, replay
from scripts.recall_logs import px4


def test_completed_keys_only_and_prefix_invariant():
    torch.manual_seed(31)
    x = torch.randn(101, 6)
    b = x.clone()
    b[41:] *= 10
    model = MotionJEPA().eval()
    a = encode(model, x, HZ)
    other = encode(model, b, HZ)
    for k in ("plain", "sparse", "dense", "jepa", "now"):
        torch.testing.assert_close(getattr(a, k)[:2], getattr(other, k)[:2])
    for step in (1, HZ):
        found = neighbors(x[:41], torch.tensor([20, 40]), step)
        torch.testing.assert_close(found, neighbors(x, torch.tensor([20, 40]), step))
        # Exactly one completed transition at t=1.
        assert torch.equal(found[0, :, 6], nn.functional.one_hot(a.now[0], 7).float())
        assert found[0, 0, 8] == 1


@pytest.mark.parametrize("tick", [19, 61])
def test_missing_history_is_rejected(tick: int):
    with pytest.raises(ValueError):
        neighbors(torch.zeros(61, 6), torch.tensor([tick]), 1)


def test_feedback_affects_only_later_decisions_and_is_discarded():
    torch.manual_seed(51)
    s = encode(MotionJEPA().eval(), torch.randn(151, 6), HZ)
    direct = nn.Linear(features(s, "direct").size(2), 1)
    net = nn.Linear(features(s, "dense").size(2), 1)
    first = list(replay(direct, net, s))
    assert first == list(replay(direct, net, s))
    assert first[0]["weights"] == [0.25] * 4
    s.actual[1] = (s.actual[1] + 1) % 7
    other = list(replay(direct, net, s))
    assert first[:2] == other[:2]
    assert first[2]["weights"] != other[2]["weights"]
    for r in first:
        assert sum(r["probabilities"]) == pytest.approx(1.0)
        assert sum(r["weights"]) == pytest.approx(1.0)


def test_steady_success_is_not_change_success():
    a = {k: 1 for k in ("now", "jepa", "sparse", "dense", "adaptive", "direct")}
    r = assess([dict(**a, actual=1)] * 99 + [dict(**a, actual=3)])
    assert not r["metrics_passed"]
    assert r["adaptive"]["accuracy"] == 0.99
    assert r["adaptive"]["changed"] == {"n": 1, "correct": 0}


def log(bad: int = -1, reset: int = 999) -> bytes:
    header = "timestamp,x,y,z,vx,vy,vz,xy_valid,z_valid,v_xy_valid,v_z_valid,xy_reset_counter,z_reset_counter,vxy_reset_counter,vz_reset_counter"
    rows = [f"{i*20000},1,2,3,4,5,6,1,{int(i!=bad)},1,1,0,0,0,{int(i>=reset)}" for i in range(340)]
    return ("\n".join([header] + rows) + "\n").encode()


def test_invalid_and_estimator_reset_are_boundaries():
    tracks, meta = px4(log(110, 222))
    assert meta["segments"] == 3 and meta["invalid"] == 1
    assert tracks[0][0].tolist() == [2, -3, -1, 5, -6, -4]
    assert [len(t) for t in tracks] == [44, 45, 47]


def test_reject_duplicate_clock():
    with pytest.raises(ValueError):
        px4(log().replace(b"\n20000,", b"\n0,"))
