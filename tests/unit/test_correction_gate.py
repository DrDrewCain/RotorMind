import pytest

from scripts.correction_gate import Gate, replay


def test_gate_waits_for_matured_evidence_and_can_revoke() -> None:
    gate = Gate()
    assert gate.choose(0, 1, 2) == 1
    assert gate.choose(2, 1, 2) == 1
    assert gate.choose(2, 1, 2) == 2
    assert gate.choose(1, 1, 2) == 1
    with pytest.raises(ValueError):
        gate.choose(8, 1, 2)


def test_interrupted_streams_cannot_reuse_previous_feedback() -> None:
    rows = [
        dict(file="a", t=i, now=2, actual=2, fixed=1, adaptive=2, feedback=i - 1 if i else None)
        for i in range(4)
    ]
    rows.append(dict(rows[0], file="b"))
    m, trace = replay(rows)
    assert [r["chosen"] for r in trace] == [1, 1, 2, 2, 1]
    assert m["chosen"]["correct"] == 2
    rows[1]["actual"] = 3
    with pytest.raises(ValueError):
        replay(rows)
