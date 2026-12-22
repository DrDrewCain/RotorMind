from hashlib import sha256

import pytest
import torch

from scripts.utterance_trial import Utterance, blocks, complete_windows, replay, summary
from scripts.voice_transfer import Projection
from scripts.world_adapter import fingerprint
from src.speech.command_encoder import MAX_SAMPLES


def utterance(i, speaker="a", length=800):
    digest = sha256(str(i).encode()).hexdigest()
    return Utterance(str(i), speaker, "exact", 1, length, digest, digest)


def test_no_trim_and_consensus_covers_tail():
    signal = torch.arange(MAX_SAMPLES + 1).float()
    first, last = complete_windows(signal)
    assert torch.equal(first, signal[:-1])
    assert torch.equal(last, signal[1:])
    assert torch.equal(complete_windows(signal[:21000])[0], signal[:21000])
    with pytest.raises(ValueError):
        complete_windows(torch.full((1000,), float("nan")))


def test_no_split_across_speakers_or_repeated_recordings():
    a, b, c = utterance(1), utterance(2, "b"), utterance(3)
    assert list(blocks([a, b, c])) == [[a, c], [b]]
    with pytest.raises(ValueError):
        list(blocks([a, a]))
    with pytest.raises(ValueError):
        list(blocks([a], {a.pcm}))


def test_updates_only_follow_completed_blocks_and_reset_for_new_speaker():
    torch.manual_seed(901)
    net = Projection().eval()
    before = fingerprint(net)
    seen = []

    def infer(items, online):
        seen.append(fingerprint(online))
        return [[1, 1, 1] for item in items]

    clips = [utterance(i) for i in range(33)] + [utterance(35, "b")]
    x, y = torch.randn(32, 2048), torch.ones(32, dtype=torch.long)
    _, updates = replay(clips, net, torch.randn(11, 896), x, y, infer)
    assert updates == 1 and seen[1] != before
    assert before == seen[0] == seen[2] == fingerprint(net)


def test_rare_positive_cannot_pass_and_overlength_always_misses():
    sample = [
        dict(
            label=1,
            tag="exact",
            speaker="a",
            length=size,
            negated=False,
            base=1,
            combined=1,
            adaptive=1,
        )
        for size in [1000, MAX_SAMPLES + 1]
    ]
    out = summary(sample)
    assert out["adaptive"]["positive"]["correct"] == 1
    assert out["adaptive"]["positive"]["n"] == 2
    assert out["adaptive"]["by_intent"]["10"]["accuracy"] is None
    assert not out["passed"]


def test_command_mentions_and_literal_clips_are_disjoint():
    from scripts.tatoeba_catalog import EXACT, classify

    assert classify("Don't go home.") == "exact" and EXACT["don t go home"] == 0
    assert classify("Please stop!") == "exact" and EXACT["please stop"] == 1
    assert classify("Do I have to stop?") == "collision"
    assert classify("I think the red box is mine.") == "object"
    assert classify("I completed the survey.") == "survey"
    assert classify("The car is red.") == "color"
    assert classify("Please go outside.") is None
