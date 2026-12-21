"""Audio evidence, training boundaries and streaming feedback invariants."""

from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.robot_voice_replay import HOME, canonical, measure, replay
from scripts.voice_experiment import mixed
from scripts.voice_transfer import Projection, log_mel, summarize
from scripts.world_adapter import Semantic, feedback, fingerprint
from scripts.world_batches import Inputs


def test_batched_mel_is_independent_of_neighbour_and_validates_duration():
    filters = torch.rand(80, 201)
    quiet = torch.randn(1, 2100) * 1e-6
    a = log_mel(quiet, filters)
    b = log_mel(torch.cat([quiet, 1e8 * quiet]), filters)
    torch.testing.assert_close(a, b[:1])
    with pytest.raises(ValueError):
        log_mel(torch.zeros(1, 80001), filters)
    hidden = torch.tensor([[[0.0], [2.0], [99.0]]])
    assert summarize(hidden, torch.tensor([640])).tolist() == [[1.0, 2.0]]


def test_fixed_probes_cannot_be_requested_for_training():
    with pytest.raises(ValueError, match="development"):
        list(mixed(Inputs.__new__(Inputs), "test"))


def test_raw_path_only_retains_same_noisy_signal(tmp_path: Path):
    from hashlib import sha256
    from src.speech.command_encoder import spectrum, sample_frames

    raw = b"\0\x01" * 500
    h = sha256(raw).hexdigest()
    src = Inputs.__new__(Inputs)
    src.root = tmp_path
    (tmp_path / "commands").mkdir()
    (tmp_path / "commands" / (h + ".pcm")).write_bytes(raw)
    rows = [dict(sha256=h, label=2)]
    before = src.speech(rows, torch.Generator().manual_seed(1))
    src.capture_audio = True
    after = src.speech(rows, torch.Generator().manual_seed(1))
    assert set(before) == {"speech", "command"}
    assert torch.equal(before["speech"], after["speech"])
    power = spectrum(after["wave"][0])
    assert torch.equal(after["speech"][0], power[sample_frames(power)])
    assert after["wave"].std() > 0


def test_veto_still_denies_action_but_feedback_reaches_every_encoder():
    class Branch(nn.Module):
        def __init__(self, key, pair=True):
            super().__init__()
            self.z = nn.Parameter(key.clone())
            self.pair = pair

        def forward(self, x):
            z = self.z.expand(len(x), -1)
            return (z, None) if self.pair else z

    sem = Semantic.__new__(Semantic)
    nn.Module.__init__(sem)
    keys = torch.eye(11, 896)
    sem.keys = nn.Parameter(keys)
    sem.visual = nn.Linear(16, 6)
    sem.log_temperature = nn.Parameter(torch.tensor(2.0))
    sem.sound = Branch(keys[0])
    sem.acoustic = Branch(keys[0])
    sem.command = Branch(keys[6], False)
    b = dict(
        speech=torch.randn(1, 128, 64),
        memory=torch.rand(6, 16),
        command=torch.tensor([5]),
        memory_slots=torch.arange(6)[None],
    )
    original = sem(b)
    supervised = sem(b, supervise_audio=True)
    for k in ("speech", "action"):
        torch.testing.assert_close(original[k], supervised[k])
    assert set(original) == {"speech", "action"}
    assert original["speech"].argmax(1).item() == 0
    counts, losses = feedback(supervised, b)
    assert counts["speech"] == (0, 1) and counts["action"] == (0, 1)
    for loss in losses.values():
        grads = torch.autograd.grad(
            loss, [sem.sound.z, sem.acoustic.z, sem.command.z], retain_graph=True
        )
        assert all(g.isfinite().all() and g.norm() > 0 for g in grads)
    with pytest.raises(ValueError, match="acoustic evidence"):
        sem(b, audio_prior=torch.ones(2, 896))


def test_live_replay_resets_between_people_and_has_no_current_label_access():
    net = Projection(4).eval()
    keys = torch.eye(11, 896)
    x = torch.randn(1, 4).repeat(3, 1)
    parent = fingerprint(net)
    rows = [
        dict(speaker="A", samples=1000, phrase=HOME),
        dict(speaker="A", samples=80001, phrase="hold on"),
        dict(speaker="B", samples=1000, phrase=canonical("Stop it!")),
    ]
    events = list(replay(net, keys, x, rows))
    assert events[0]["probability"] == events[2]["probability"] == events[0]["frozen_probability"]
    assert events[0]["changed"] and events[2]["changed"]
    assert not events[1]["changed"] and events[1]["adaptive"] == -1
    assert fingerprint(net) == parent
    scores = measure(events, "adaptive")
    assert scores["stop"][1] == 2 and scores["outside"] == 1
    with pytest.raises(ValueError, match="Non-contiguous"):
        list(replay(net, keys, x, [rows[0], rows[2], rows[1]]))


def test_robot_transfer_does_not_mix_official_speakers_or_allow_cross_fold_pcm():
    from scripts.robot_voice_replay import speaker_groups

    ids = [*range(1, 22), *range(101, 105), *range(201, 205)]
    rows = [dict(speaker=f"{i:03d}", pcm=str(i)) for i in ids]
    groups = speaker_groups(rows)
    assert [len(groups[k]) for k in ("train", "dev", "test")] == [21, 4, 4]
    assert groups["test"] == [25, 26, 27, 28]
    rows[0]["pcm"] = rows[-1]["pcm"]
    with pytest.raises(ValueError, match="duplicate"):
        speaker_groups(rows)


def test_small_or_unsafe_voice_subsets_do_not_pass():
    from scripts.robot_voice_replay import subset_passed

    scores = dict(home=[90, 100], stop=[90, 100], rejection=[99, 100])
    assert subset_passed(scores)
    assert not subset_passed(dict(scores, home=[8, 8]))
    assert not subset_passed(dict(scores, stop=[89, 100]))
    assert not subset_passed(dict(scores, rejection=[98, 100]))
