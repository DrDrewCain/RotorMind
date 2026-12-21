"""Recording boundaries, strict scoring and score-before-feedback invariants."""

import pytest
import torch

from scripts.endpoint_audio import WORD_TARGETS, register, windows
from scripts.endpoint_voice import Bank, DEV, TEST, TRAIN, decide, dev_score, evaluate, stream
from scripts.voice_transfer import Projection
from scripts.world_adapter import fingerprint


def test_crop_both_margins_but_keep_quiet_gap_and_early_word():
    wave = torch.zeros(82600)
    wave[8000:11200:2] = -0.5
    wave[50800:54900:2] = 0.5
    (clip,) = windows(wave)
    assert len(clip) < 60000
    assert torch.equal(clip[clip != 0], wave[wave != 0])
    assert (clip == 0).sum() >= 39600
    assert len(windows(wave[:16000])[0]) == 16000


def test_long_signal_and_bad_audio():
    signal = torch.ones(180000)
    chunks = windows(signal)
    assert len(chunks) == 3
    assert all(len(x) == 80000 for x in chunks)
    assert chunks[-1].storage_offset() == 100000
    for bad in (
        torch.zeros(1),
        torch.zeros(2, 2048),
        torch.full((500,), float("nan")),
        torch.zeros(480001),
    ):
        with pytest.raises(ValueError):
            windows(bad)


def test_recordings_count_once_and_overlength_remains_a_miss():
    b = Bank(
        torch.randn(5, 2048),
        torch.tensor([3, 0, 1]),
        torch.tensor([2, 2, 1]),
        torch.tensor([82000, 121000, 64000]),
    )
    torch.testing.assert_close(b.pooled()[0], b.x[:2].mean(0))
    logits = torch.zeros(5, 11)
    logits[torch.arange(5), torch.tensor([3, 3, 1, 2, 1])] = 10
    pred = decide(logits, b.counts)
    assert pred.tolist() == [3, 0, 1]
    scores = evaluate(b, pred)
    for name in ("home", "unknown"):
        assert scores["strict"][name] == [0, 1]
        assert scores["endpoint"][name] == [1, 1]
    logits[0, 3] = 1
    assert decide(logits, b.counts)[0] == 0
    with pytest.raises(ValueError):
        decide(logits[:3], b.counts)


def test_no_assistant_training_or_word_splicing():
    assert not set(TRAIN) & set(DEV + TEST)
    assert not set(DEV) & set(TEST)
    assert {k for k in TRAIN + DEV + TEST if k.startswith("assistant")} == {
        "assistant-live",
        "assistant-guided",
    }
    assert set(WORD_TARGETS) == {"stop", "pause", "resume", "survey"}
    seen: set[str] = set()
    w = torch.linspace(-0.5, 0.5, 1000)
    register(w, seen)
    with pytest.raises(ValueError, match="Overlapping"):
        register(w.clone(), seen)


def test_macro_dev_accounts_for_rare_targets():
    scores = [
        dict(unknown=[100, 100], stop=[10, 10], resume=[0, 1], home=[3, 3], survey=[1, 1]),
        dict(unknown=[0, 1]),
    ]
    assert dev_score(scores) == (0.75, 0.5)
    with pytest.raises(ValueError, match="Missing"):
        dev_score(scores[1:])


def test_adaptation_resets_and_cannot_change_a_past_decision():
    rows = [dict(key=str(i), speaker=sp, phrase="stop it") for i, sp in enumerate(("A", "A", "B"))]
    b = Bank(
        torch.randn(4, 2048),
        torch.ones(3, dtype=torch.long),
        torch.tensor([1, 2, 1]),
        torch.full((3,), 48100),
        rows,
    )
    net = Projection().eval()
    keys = torch.nn.functional.normalize(torch.randn(11, 896), dim=1)
    before = fingerprint(net)
    events = list(stream(net, keys, b))
    assert all(e["changed"] for e in events)
    assert all(events[i]["fixed"] == events[i]["adaptive"] for i in (0, 2))
    assert fingerprint(net) == before
    rows[2]["phrase"] = "other"
    b.y[2] = 0
    assert list(stream(net, keys, b))[:2] == events[:2]
    rows[1]["speaker"], rows[2]["speaker"] = "B", "A"
    with pytest.raises(ValueError, match="speaker"):
        list(stream(net, keys, b))


def test_specialist_pool_excludes_padded_frames() -> None:
    from scripts.home_acoustics import pool, waveform

    h = torch.randn(2, 5, 8)
    lengths = torch.tensor([400, 1040])
    first = pool(h, lengths)
    h[0, 1:] = 50
    h[1, 3:] = 100
    torch.testing.assert_close(first, pool(h, lengths))
    assert waveform(torch.ones(800)).shape == (80000,)
    with pytest.raises(ValueError):
        waveform(torch.zeros(399))


def test_home_only_feedback_does_not_learn_stop_as_home() -> None:
    rows = [dict(speaker="A", phrase="hold on", key="1")]
    b = Bank(torch.randn(1, 3072), torch.tensor([0]), torch.tensor([1]), torch.tensor([2100]), rows)
    net = Projection(3072)
    keys = torch.nn.functional.normalize(torch.randn(11, 896), dim=1)
    with pytest.raises(ValueError, match="Transcript mismatch"):
        list(stream(net, keys, b))
    assert next(stream(net, keys, b, home_only=True))["target"] == 0
