"""Speech slots are auxiliary observations. No slot event authorizes an action."""

import pytest
import torch

from scripts.caption_bank import pool_frames, selected
from scripts.spoken_colors import Bank, Slot, group, replay, report, target


def test_distinct_color_and_no_substrings() -> None:
    assert target("A RED shirt and red pants.") == 1
    assert target("An evergreen tree and a purple coat.") == 5
    assert target("An evergreen tree.") == 0
    assert target("A red ball and a blue cat.") is None
    assert not selected("recording", "purple and green")
    assert selected("recording", "purple and violet")


def test_splits_protect_images_speakers_and_audio() -> None:
    rows = [dict(key=str(i), speaker=str(i), image=i, text=i, pcm=str(i)) for i in range(20)]
    sets, dropped = group(rows, set())
    assert not dropped and [len(sets[p]) for p in ("test", "dev", "train")] == [8, 2, 10]
    test, dev, train = sets["test"], sets["dev"], sets["train"]
    train[0]["image"] = test[0]["image"]
    train[1]["text"] = dev[0]["text"]
    train[2]["pcm"] = dev[1]["pcm"]
    held, counts = group(rows, {test[-1]["pcm"]})
    assert counts == dict(image=1, text=1, audio=3)
    assert sum(len(v) for v in held.values()) == 15
    assert group(rows[::-1], {test[-1]["pcm"]}) == (held, counts)
    with pytest.raises(ValueError):
        group(rows + rows, set())


def test_temporal_summary_masks_tail() -> None:
    x = torch.ones(2, 10, 8)
    x[0, 1:] = 100
    x[1, 6:] = 100
    pooled, mask = pool_frames(x, torch.tensor([2, 1601]))
    assert mask.tolist() == [[True, False], [True, True]]
    assert (pooled[mask] == 1).all() and (pooled[~mask] == 0).all()
    with pytest.raises(ValueError):
        pool_frames(x, torch.tensor([0, 200]))


def test_slot_does_not_use_metadata_or_padding() -> None:
    bank = Bank(
        [{"y": 0}, {"y": 3}],
        torch.randn(2, 2048),
        torch.randn(2, 4, 1024),
        torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.bool),
    )
    indices = torch.arange(2)
    for temporal in (True, False):
        net = Slot(torch.randn(11, 896), temporal).eval()
        first = net(bank, indices)
        assert first.shape == (2, 7)
        bank.rows[0]["y"] += 1
        bank.local[~bank.mask] += 9
        torch.testing.assert_close(first, net(bank, indices))


def test_speaker_reset_and_no_lookahead() -> None:
    rows = [dict(key=str(i), speaker=s, y=3, samples=60000) for i, s in enumerate("aab")]
    x = torch.zeros(3, 7)
    out = list(replay(rows, x))
    assert [e["adaptive"] for e in out] == [0, 3, 0]
    assert out[0]["after"] == out[1]["before"]
    assert out[2]["before"] == out[0]["before"]
    rows[1]["y"] = 0
    assert list(replay(rows, x))[1]["adaptive"] == 3
    with pytest.raises(ValueError):
        list(replay([rows[0], rows[2], rows[1]], x))


def test_metric_requires_full_support_and_each_color() -> None:
    y = torch.arange(7).repeat(100)
    assert report(y, y)["meets_thresholds"]
    assert not report(y[7:], y[7:])["meets_thresholds"]
    p = y.clone()
    p[1:78:7] = 0
    r = report(y, p)
    assert r["accuracy"] > 0.98 and not r["meets_thresholds"]
    with pytest.raises(ValueError):
        report(y[1:6], y[1:6])


def test_slot_acceptance_cannot_issue_a_new_order() -> None:
    from scripts.color_transfer import augment

    prior = torch.randn(5, 896)
    keys = torch.randn(11, 896)
    speech = torch.zeros(5, 11)
    speech[torch.arange(5), torch.tensor([0, 3, 6, 7, 10])] = 10
    slots = torch.zeros(5, 7)
    slots[torch.arange(5), torch.tensor([2, 3, 0, 1, 6])] = 10
    slots[3, 1] = 1
    result, used = augment(prior, keys, speech, slots)
    assert used.tolist() == [False, False, False, False, True]
    torch.testing.assert_close(prior[:4], result[:4])
    torch.testing.assert_close(result[4], prior[4] + 0.75 * keys[10])


def test_out_of_range_recording_counts_as_miss_without_feedback() -> None:
    rows = [
        dict(key=str(i), speaker="A", y=4, samples=n) for i, n in enumerate([44000, 5176108, 30000])
    ]
    e = list(replay(rows, torch.zeros(3, 7)))
    assert e[1]["fixed"] == e[1]["adaptive"] == -1
    assert e[1]["before"] == e[1]["after"] == e[2]["before"] == e[0]["after"]
    assert e[1]["overlength"]


def test_short_word_routing_uses_audio_duration_only() -> None:
    from scripts.color_duration import routed

    rows = [dict(samples=n, y=1, speaker="first") for n in (16000, 20000, 20001, 68000)]
    bank = Bank(
        rows, torch.zeros(4, 2048), torch.randn(4, 5, 1024), torch.ones(4, 5, dtype=torch.bool)
    )
    short = torch.randn(4, 7)
    temporal = Slot(torch.randn(11, 896), True).eval()
    mixed, n = routed(bank, short, temporal)
    assert n == 2
    torch.testing.assert_close(mixed[:2], short[:2])
    torch.testing.assert_close(mixed[2:], temporal(bank, torch.tensor([2, 3])))
    for row in rows:
        row.update(y=4, speaker="different")
    torch.testing.assert_close(mixed, routed(bank, short, temporal)[0])
    with pytest.raises(ValueError):
        routed(bank, short[:3], temporal)


def test_short_only_does_not_call_other_expert() -> None:
    from scripts.color_duration import pooled, routed

    with pytest.raises(ValueError):
        pooled([], torch.zeros(1, 2048))
    b = pooled([dict(samples=12000)], torch.zeros(1, 2048))
    short = torch.randn(1, 7)
    out, count = routed(b, short, Slot(torch.randn(11, 896), True))
    assert count == 1
    torch.testing.assert_close(out, short)


def test_margin_uses_only_short_non_color_development_audio() -> None:
    from scripts.color_duration import pooled, rejection_margin

    rows = [dict(y=0, samples=16000) for _ in range(201)]
    rows.extend([dict(y=0, samples=80000), dict(y=3, samples=16000)])
    bank = pooled(rows, torch.zeros(len(rows), 2048))
    logits = torch.zeros(len(rows), 7)
    logits[:, 1] = torch.arange(len(rows))
    baseline = rejection_margin(bank, logits)
    assert 199 <= baseline <= 200
    logits[-2:] *= 500
    assert rejection_margin(bank, logits) == baseline
    with pytest.raises(ValueError):
        rejection_margin(pooled(rows[:150], bank.global_features[:150]), logits[:150])
