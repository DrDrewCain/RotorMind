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


def test_april_tracking_gaps_break_continuity_and_never_mix_future_samples():
    from scripts.mocap_replay import tracks

    time = np.arange(800) * 10000
    data = np.column_stack((time, time * 2e-6, time * 3e-6, -1 - time * 1e-6, np.ones(800)))
    (first,) = tracks(data)
    torch.testing.assert_close(first[0, 3:6], torch.tensor([3.0, 1.0, -2.0]))
    data[350:, 2] += 100
    (changed,) = tracks(data)
    assert torch.equal(first[:4], changed[:4])
    data[350, 4] = 0
    left, right = tracks(data)
    assert len(left) == 4 and len(right) == 5
    assert left[:, 0].max() < 100 and right[:, 0].min() > 100
    data[350, 4] = 1
    data[350:, 0] += 40000
    assert len(list(tracks(data))) == 2
    data[1, 0] = data[0, 0]
    with pytest.raises(ValueError, match="clock"):
        list(tracks(data))


def test_april_fails_closed_on_partial_or_duplicate_recordings(tmp_path):
    from scripts.mocap_replay import NAMES, verify

    with pytest.raises(ValueError, match="all April"):
        verify(tmp_path)
    for name in NAMES:
        (tmp_path / name).write_bytes(b"replay")
    with pytest.raises(ValueError, match="repeated"):
        verify(tmp_path)


def test_industrial_rejects_any_command_and_enforces_support():
    from scripts.industrial_voice import HOME, measure

    z = torch.zeros(117, 11)
    z[:17, HOME] = 9
    z[17, 7] = 7
    z[18, HOME] = 1
    report = measure(z, torch.arange(len(z)) < 17)
    assert report["home"] == [17, 17]
    assert report["rejected"] == [99, 100] and report["false_commands"] == 1
    assert not report["passed"] and not report["all_commands_verified"]
    z[20, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        measure(z, torch.arange(len(z)) < 17)


def test_industrial_pcm_gain_matches_across_bit_depths():
    from scripts.industrial_voice import decode

    def blob(width, rate=16000):
        out = io.BytesIO()
        with wave.open(out, "wb") as f:
            f.setparams((1, width, rate, 2, "NONE", "not compressed"))
            f.writeframes(
                b"".join(
                    (i << (width * 8 - 2)).to_bytes(width, "little", signed=True) for i in (-1, 1)
                )
            )
        return out.getvalue()

    torch.testing.assert_close(decode(blob(2)), torch.tensor([-0.5, 0.5]))
    torch.testing.assert_close(decode(blob(3)), decode(blob(2)))
    with pytest.raises(ValueError, match="16 kHz"):
        decode(blob(2, 8000))


def test_industrial_links_duplicate_recordings_across_speaker_aliases():
    from scripts.home_transfer import partition
    from hashlib import sha256

    users = [str(i) for i in range(100)]

    def bucket(s):
        return int(sha256(s.encode()).hexdigest(), 16) % 5

    first = next(s for s in users if bucket(s) == 0)
    a, b, c = [s for s in users if bucket(s) != 0][:3]

    def row(key, sp, label=6):
        return key, sp, label, torch.ones(2)

    rows = [
        row("x", first),
        row("x", a),
        row("y", a),
        row("y", b),
        row("z", b),
        row("t", c),
        row("f", "CRF_A"),
        row("u", "StudentiUnisa_A"),
    ]
    folds = partition(rows)
    assert {t[0] for t in folds["dev"]} == {"x", "y", "z"}
    assert len(folds["dev"]) == 3
    assert [t[0] for t in folds["train"]] == ["t"]
    assert [t[0] for t in folds["exam"]] == ["u"]
    with pytest.raises(ValueError, match="University"):
        partition(rows + [row("x", "StudentiUnisa_B")])
    with pytest.raises(ValueError, match="Conflicting"):
        partition(rows + [row("x", a, 5)])


def test_long_clips_never_inflate_recorded_home_recall_or_rejection():
    from scripts.home_transfer import metrics

    y = torch.tensor([6, 6, 1, 2])
    valid = torch.tensor([True, False, True, False])
    result = metrics(torch.tensor([0.95, 0.92, 0.1, 0.1]), y, valid)
    assert result["home"] == [1, 2] and result["rejected"] == [1, 2]
    assert result["outside"] == 2 and not result["passed"]
    with pytest.raises(ValueError, match="Invalid"):
        metrics(torch.tensor([1.0, float("nan"), 0.1, 0.2]), y, valid)


def test_mocap_forecast_precedes_feedback_and_ignores_future_changes():
    from scripts.mocap_transfer import learn_segment
    from src.world.jepa import frozen_copy

    def run(rows):
        torch.manual_seed(19)
        candidate = MotionJEPA().eval()
        teacher = frozen_copy(candidate.encoder)
        frozen = frozen_copy(candidate)
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=0.0003)
        anchors = torch.randn(22, 5, 3), torch.randn(22, 5, 3)
        return list(learn_segment(candidate, frozen, teacher, optimizer, anchors, rows, 1.0, True))

    inputs = torch.zeros(9, 9)
    original = run(inputs)
    inputs[5, 3] = 4
    changed = run(inputs)
    assert original[:3] == changed[:3]
    assert all(e["before"] == e["after"] for e in changed[:3])
    assert original[3]["predicted"] == changed[3]["predicted"]
    assert original[3]["before"] == changed[3]["before"]
    assert original[3]["actual"] != changed[3]["actual"]
    assert original[3]["after"] != changed[3]["after"]
    assert changed[3]["after"] == changed[4]["before"]


def test_mocap_updates_refuse_unverified_streams(tmp_path):
    from scripts.mocap_transfer import training_logs

    for i in range(5):
        (tmp_path / f"test{i}_bbg.csv").write_text(str(i))
    with pytest.raises(ValueError, match="April 12"):
        training_logs(tmp_path, {})
