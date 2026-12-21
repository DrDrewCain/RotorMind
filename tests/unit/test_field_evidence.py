import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import field_replay, online_direction, photo_audit, recorded_direction, recorded_words
from scripts.flight_jepa import MotionJEPA
from scripts.real_voice_eval import audit, decisions
from scripts.stop_expert import STOP, load, network, normalize, rates


def test_bank_ranking_is_independent_of_candidate_order():
    order = torch.arange(63, -1, -1)
    logits = torch.eye(64).repeat(6, 1)[:, order]
    assert photo_audit.count_unique(logits, order).all()
    logits[0, 0] = 1
    assert int(photo_audit.count_unique(logits, order).sum()) == 383
    with pytest.raises(ValueError):
        photo_audit.count_unique(logits, torch.zeros(64, dtype=torch.long))
    logits[3, 4] = torch.nan
    with pytest.raises(ValueError):
        photo_audit.count_unique(logits, order)


def test_missing_sources_fail_closed(tmp_path: Path):
    (tmp_path / "manifest.json").write_text("[]")
    with pytest.raises(ValueError):
        photo_audit.check_sources(tmp_path, {})
    with pytest.raises(ValueError):
        field_replay.verify(tmp_path)
    with pytest.raises(ValueError):
        recorded_words.prepare(tmp_path / "manifest.json", tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError):
        load(tmp_path, "other")


def test_original_pcm_only():
    def wav(rate):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setnchannels(1)
            f.setframerate(rate)
            f.setsampwidth(2)
            f.writeframes(bytes(2048))
        return buf.getvalue()

    assert recorded_words.pcm(wav(16000)) == bytes(2048)
    with pytest.raises(ValueError):
        recorded_words.pcm(wav(8000))


def test_missing_or_overlapping_voices_block_evaluation(tmp_path: Path):
    def write(last_voice, last_hash):
        folds = {}
        for split, voice, key in [
            ("train", "a", "1"),
            ("validation", "b", "2"),
            ("test", last_voice, last_hash),
        ]:
            index = tmp_path / (split + ".json")
            index.write_text(
                json.dumps(
                    [
                        dict(
                            clip=f"stop/{voice}_nohash_0.wav",
                            sha256=key,
                            speaker=voice,
                            word="stop",
                        )
                    ]
                )
            )
            folds[split] = dict(index=recorded_words.digest(index))
        (tmp_path / "source.json").write_text(json.dumps(dict(folds=folds)))

    write("c", "3")
    assert audit(tmp_path)["test"] == dict(speakers=1, clips=1)
    for voice, key in (("c", "1"), ("a", "3")):
        write(voice, key)
        with pytest.raises(ValueError, match="overlap"):
            audit(tmp_path)
    (tmp_path / "train.json").write_text("[]")
    with pytest.raises(ValueError, match="Changed"):
        audit(tmp_path)


def test_no_majority_class_pass_and_no_rounding_up():
    y = torch.tensor([STOP] * 10 + [0] * 100)
    silent = torch.zeros(len(y), dtype=torch.bool)
    assert not decisions(silent, y)["subset_pass"]
    silent[:9] = True
    silent[10] = True
    assert decisions(silent, y)["subset_pass"]
    silent[11] = True
    assert not decisions(silent, y)["subset_pass"]
    with pytest.raises(ValueError):
        rates(silent, silent & False)
    with pytest.raises(ValueError):
        decisions(silent, y[:10])
    assert network().eval()(normalize(torch.zeros(1, 128, 64))).isfinite().all()


def test_gap_splits_and_velocity_is_causal():
    t = torch.zeros(42, 4, dtype=torch.float64)
    t[:, 0] = torch.arange(42) * 100
    t[21:, 0] += 100
    t[:, 1:] = torch.tensor([3.0, 2.0, -1.0])
    a, b = field_replay.segments(t)
    assert a.shape == b.shape == (3, 9)
    torch.testing.assert_close(a[1, 3:6], torch.tensor([2.0, 1.0, -3.0]) * 0.44704)
    t[11:, 1:] = 0
    assert torch.equal(next(field_replay.segments(t))[:2], a[:2])
    t[1, 0] = 0
    with pytest.raises(ValueError):
        list(field_replay.segments(t))


def test_motors_only_segment_and_no_crossing_corrupt_clocks():
    motors = np.zeros((131, 3))
    motors[:, 1] = np.arange(131) * 100000.0
    motors[10:120, 2] = 1200
    assert list(recorded_direction.intervals(motors)) == [(1e6, 12e6)]
    rows = np.zeros((42, 13))
    rows[:, 1] = np.arange(42) * 100000.0
    rows[:, 6:9] = [1, 2, 3]
    rows[21:, 1] += 800000
    parts = list(recorded_direction.timing(rows))
    assert [len(x) for x in parts] == [3, 3]
    assert parts[0][0, 3:6].tolist() == [2, -3, -1]
    rows[21, 1] = 0
    with pytest.raises(ValueError):
        list(recorded_direction.timing(rows))


def test_online_router_feedback_once_and_recovery():
    r = online_direction.Router()
    votes = torch.eye(7)[:4]
    r.issue(votes)
    with pytest.raises(ValueError):
        r.issue(votes)
    r.resolve(2)
    with pytest.raises(ValueError):
        r.resolve(2)
    for target in [0] * 24 + [2] * 24:
        r.issue(votes)
        r.resolve(target)
    assert r.updates == 49 and int(r.weights.argmax()) == 2
    assert abs(float(r.weights.sum()) - 1) < 1e-5 and (r.weights > 0).all()
    with pytest.raises(ValueError):
        r.issue(votes * 0)


def test_direction_has_no_future_feature_or_cross_file_state():
    m = MotionJEPA().eval()
    rows = torch.randn(10, 9)
    first = online_direction.forecast(rows, m)
    assert first == online_direction.forecast(rows, m)
    rows[5:] += 20
    later = online_direction.forecast(rows, m)
    assert first[:3] == later[:3]
    assert first[3]["predicted"] == later[3]["predicted"]
    assert first[3]["before"] == later[3]["before"]
    assert first[4]["before"] == first[3]["after"]


def test_shadow_router_scores_once_resets_on_gap_and_never_changes_live_model():
    from scripts.live_motion import Learner
    from scripts.train_flight import expert
    from copy import deepcopy

    net = MotionJEPA().eval()
    base = torch.nn.ModuleList([expert(), expert()])
    twin = Learner(deepcopy(base))
    runner = Learner(deepcopy(base), shadow=net, adaptive_shadow=True)
    for t in range(6):
        row = dict(source="test", t=t, values=[t, 0, 0, 1, 0, 0, 1, 0, 0])
        planned = runner.state()["routerNext"]
        event = runner.ingest(row, "recorded")
        ref = twin.ingest(row, "recorded")
        if event:
            assert event["shadowRouter"] == planned
            assert event["before"] == ref["before"] and event["after"] == ref["after"]
            assert runner.router.updates == t - 1
            assert runner.ingest(row, "recorded") is None
            assert runner.router.updates == t - 1
    assert runner.ingest(dict(row, t=8), "recorded") is None
    assert runner.router.updates == 0 and runner.state()["routerNext"] is None
    with pytest.raises(ValueError):
        Learner(base, adaptive_shadow=True)


def test_common_voice_holds_out_speakers_and_duplicate_audio():
    from scripts.field_vocabulary import disjoint, provenance

    def clip(fold, voice, h):
        return dict(word="resume", key=voice, fold=fold, speaker=voice, sha256=h * 64)

    clips = [
        clip("train", "a", "1"),
        clip("test", "a", "2"),
        clip("test", "b", "3"),
        clip("train", "c", "4"),
        clip("dev", "c", "5"),
        clip("dev", "d", "6"),
        clip("train", "e", "6"),
        clip("train", "f", "7"),
    ]
    clean = disjoint(clips)
    assert [r["speaker"] for r in clean["train"]] == ["f"]
    assert [r["speaker"] for r in clean["dev"]] == ["c"]
    assert [r["speaker"] for r in clean["test"]] == ["a", "b"]
    expected = provenance(clips)
    assert provenance(list(reversed(clips))) == expected
    clips[0]["word"] = "survey"
    assert provenance(clips) != expected


def test_vocabulary_head_counts_every_word_including_abstentions():
    from scripts.field_vocabulary import WORDS, evaluate

    n = len(WORDS)
    z = torch.eye(n)
    y = torch.arange(n)
    result = evaluate(z, y)
    assert result["top1"] == 1.0 and result["accepted"] == 0
    with pytest.raises(ValueError, match="Unobserved"):
        evaluate(z[:-1], y[:-1])
    with pytest.raises(ValueError):
        evaluate(z * torch.nan, y)


def test_swarm_uses_earth_frame_and_past_velocity_only():
    from scripts.swarm_replay import trajectories

    t = np.arange(0, 481, dtype=np.int64) * 10_000_000
    pos = np.stack((t, t * 2, t * 3), axis=-1) / 1e9
    (track,) = trajectories(t, pos)
    assert track.shape == (5, 9)
    torch.testing.assert_close(track[0, 3:], torch.tensor([1.0, 3.0, -2.0] * 2))
    pos[t > 2_300_000_000] += 420
    (changed,) = trajectories(t, pos)
    assert torch.equal(track[:3], changed[:3])
    assert not torch.equal(track[3:], changed[3:])
    with pytest.raises(ValueError):
        list(trajectories(t[::-1], pos))
    t[200:] += 1_000_000_000
    (segment,) = trajectories(t, pos)
    assert len(segment) == 3


def test_swarm_refuses_unverified_archives(tmp_path: Path):
    from scripts.swarm_replay import archives

    with pytest.raises(ValueError):
        archives(tmp_path)
    with pytest.raises(ValueError):
        archives(tmp_path, ["missing"])


def test_transcript_gate_reserves_all_manually_checked_speakers():
    from scripts.guided_speech import label, partition

    assert label("stop", "none") == 1
    assert label("avance", "forward") == 0
    for text, action in [
        ("stop avance", "forward"),
        ("stop", "left"),
        ("encore", "none"),
        ("avance", "forward/none"),
        ("", "down"),
    ]:
        assert label(text, action) is None
    assert partition(
        [
            {"manually_annotated": "False", "speaker_id": "A"},
            {"manually_annotated": "True", "speaker_id": "B"},
        ]
    ) == ({"A"}, {"B"})
    with pytest.raises(ValueError):
        partition(
            [
                {"manually_annotated": "False", "speaker_id": "B"},
                {"manually_annotated": "True", "speaker_id": "B"},
            ]
        )


def test_voice_adaptation_matches_refitting_only_the_past():
    from scripts.online_stop import RecursiveStop

    x = torch.randn(18, 5, generator=torch.Generator().manual_seed(31), dtype=torch.float64)
    labels = torch.arange(18) % 2
    a = RecursiveStop(x[:8], labels[:8])
    with pytest.raises(ValueError):
        a.observe(0)
    for i in range(8, len(x)):
        expected = RecursiveStop(x[:i], labels[:i])
        assert a.issue(x[i]) == pytest.approx(expected.issue(x[i]), abs=1e-9)
        with pytest.raises(ValueError):
            a.issue(x[i])
        with pytest.raises(ValueError):
            a.observe(-1)
        a.observe(int(labels[i]))
    with pytest.raises(ValueError):
        a.issue(torch.full((5,), float("nan")))
    with pytest.raises(ValueError):
        RecursiveStop(x[:8], labels[:9])
