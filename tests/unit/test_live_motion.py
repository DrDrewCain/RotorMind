from argparse import Namespace
from hashlib import sha256
import io
import json
import sys

import pytest
import torch
from torch import nn

from scripts.live_motion import Learner, binary, feed
from scripts.train_flight import expert


def session() -> Learner:
    torch.manual_seed(12)
    return Learner(nn.ModuleList([expert(), expert()]))


def sample(t: int, name: str = "flight") -> dict:
    return dict(source=name, t=t, values=[t, 0, 0, 1, 0, 0, 1, 0, 0])


def test_score_before_update_and_only_change_selected_head() -> None:
    s = session()
    assert s.ingest(sample(0)) is None
    assert s.ingest(sample(1)) is None
    assert s.updated == 0 and s.digest == s.initial
    forecast = s.state()["next"]
    event = s.ingest(sample(2))
    assert event and event["predicted"] == forecast == event["baseline"]
    assert event["actual"] == "east" and event["expert"] == "moving"
    assert event["before"] == s.initial and event["after"] != s.initial
    assert sha256(binary(s.base)).hexdigest() == s.initial
    assert sha256(binary(s.model)).hexdigest() == event["after"]
    assert binary(s.base[0]) == binary(s.model[0])
    assert isinstance(s.base[1], nn.Sequential) and isinstance(s.model[1], nn.Sequential)
    assert binary(s.base[1][:-1]) == binary(s.model[1][:-1])
    assert 0 < event["delta"] <= 0.002001
    for t in range(3, 130):
        s.ingest(sample(t))
    assert len(s.events) == 120
    assert all(a["after"] == b["before"] for a, b in zip(s.events, list(s.events)[1:]))
    assert (
        sum((p - q).square().sum().item() for p, q in zip(s.model.parameters(), s.base.parameters(), strict=True))
        <= 0.08001**2
    )


def test_repeated_samples_gaps_and_source_switches_do_not_train() -> None:
    s = session()
    for t in (0, 1, 2, 2, 1, 4, 5):
        s.ingest(sample(t))
    assert s.rejected == 2 and s.gaps == 1 and s.scored == 1
    before = s.digest
    s.ingest(sample(6, "another"))
    s.ingest(sample(5))
    assert s.rejected == 3 and s.digest == before


@pytest.mark.parametrize(
    "invalid",
    [
        {"source": "a", "t": 0, "values": [float("nan")] * 9},
        {"source": "x", "t": 1, "values": [True] * 9},
        {},
        {"t": -2},
    ],
)
def test_invalid_telemetry_rejected(invalid: dict) -> None:
    s = session()
    assert s.ingest(invalid) is None
    assert s.rows == s.updated == 0 and s.rejected == 1


def test_stream_processes_new_lines_once(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [json.dumps(sample(i)) for i in range(4)]
    monkeypatch.setattr(sys, "stdin", io.StringIO("bad\n" + "\n".join(rows)))
    s = session()
    for _, item in feed(Namespace(recordings=None, stdin=True, simulate=False), {}):
        s.ingest(item)
    assert (s.rows, s.scored, s.updated, s.rejected) == (4, 2, 2, 1)
