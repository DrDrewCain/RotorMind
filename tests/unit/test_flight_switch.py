from pathlib import Path

import pytest
import torch

from scripts.delivery_flight import features
from scripts.flight_jepa import MotionJEPA
from scripts.flight_switch import Head, distribution, events, measure, replay, signals
from scripts.multirate_flight import Samples
from scripts.viral_replay import HEADER, audit, tracks
from scripts.world_adapter import fingerprint


def _csv(repeat: int = 0, gap: int = 0, delay: int = 0) -> bytes:
    lines = [",".join(HEADER)]
    for i in range(150):
        t = 50_000_000 * i + 10_000_000_000 + (gap if i >= 75 else 0)
        stamp = t + (delay if i == 38 else 0)
        lines.append(f"{stamp},{i},{t},{i},0,0,0,0,0,1")
        if i == repeat:
            lines.append(lines[-1])
    return ("\n".join(lines) + "\n").encode()


def test_viral_resets_at_missing_coverage_and_excludes_duplicates():
    blocks, meta = tracks(_csv(repeat=40, gap=2_000_000_000))
    assert (meta["gaps"], meta["duplicates"], meta["segments"]) == (1, 1, 2)
    assert len(blocks) == 2
    for rows, dt in blocks:
        assert len(rows) == 3
        assert dt.tolist() == [1.0]
        torch.testing.assert_close(rows[:, 3], torch.full((3,), 20.0))
        assert rows[0, 0].item() == 18


def test_latest_measurement_must_already_have_arrived():
    regular = tracks(_csv())[0][0][0]
    late = tracks(_csv(delay=1_000_000))[0][0][0]
    assert (regular[1, 0], late[1, 0]) == (38, 37)
    torch.testing.assert_close(late[2:], regular[2:])


def test_bad_clocks_and_missing_files_fail_closed(tmp_path: Path):
    with pytest.raises(ValueError):
        tracks(_csv(delay=-1))
    with pytest.raises(ValueError):
        tracks(_csv(delay=50_000_000))
    with pytest.raises(ValueError):
        audit(tmp_path, set())


def test_conditional_distribution_preserves_change_mass_and_normalization():
    scores = torch.zeros(7, 7, requires_grad=True)
    now = torch.arange(7)
    x = distribution(scores + torch.eye(7), now, True).exp()
    torch.testing.assert_close(x.diag(), torch.sigmoid(torch.full((7,), -1.0)))
    torch.testing.assert_close(x.sum(1), torch.ones(7))
    torch.testing.assert_close(distribution(scores, now, False).exp(), torch.full((7, 7), 1 / 7))
    (-x.roll(1, 1).diag().log().mean()).backward()
    assert scores.grad is not None and scores.grad.isfinite().all()


@pytest.mark.parametrize("switch", [False, True])
def test_suffix_and_unrevealed_targets_cannot_influence_prefix(switch: bool):
    torch.manual_seed(7)
    base = MotionJEPA().eval()
    head = Head().eval()
    rows = torch.randn(16, 9)
    a = features(base, rows, True)
    other = rows.clone()
    other[7:] = -12
    b = features(base, other, True)
    torch.testing.assert_close(signals(a)[:6], signals(b)[:6])
    assert list(replay(head, a, switch))[:6] == list(replay(head, b, switch))[:6]
    altered = Samples(a.features, (a.actual + 1) % 7, a.now, a.jepa)
    first = list(replay(head, a, switch))
    second = list(replay(head, altered, switch))
    assert first[0] == second[0]
    assert first[1]["probabilities"] != second[1]["probabilities"]


def test_online_updates_reset_and_never_change_fixed_model():
    torch.manual_seed(63)
    head = Head().eval()
    s = features(MotionJEPA().eval(), torch.randn(14, 9), True)
    original = fingerprint(head)
    rows = list(events(head, head, {"first": s, "second": s}))
    assert len(rows) == 24 and fingerprint(head) == original
    for a, b in zip(rows[:12], rows[12:], strict=True):
        assert a["probabilities"] == b["probabilities"]
        assert a["control_online"] == b["control_online"]


def test_high_score_on_straight_segments_cannot_pass():
    rows = [
        dict(now=0, jepa=0, adaptive=0, fixed=0, control=0, control_online=0, actual=int(i == 0))
        for i in range(200)
    ]
    scores = measure(rows)
    assert scores["adaptive"]["accuracy"] > 0.99 and not scores["passed"]
    assert scores["adaptive"]["changed"] == {"correct": 0, "n": 1}
