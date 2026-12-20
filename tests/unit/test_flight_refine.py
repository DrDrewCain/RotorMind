"""Causality and validation contracts for the optional local training branches."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from scripts import flight_history as history
from scripts.evaluate_history import paired, summarize
from scripts.evaluate_refinements import prompts
from scripts.live_motion import Learner
from scripts.train_flight import expert
from scripts.world_adapter import feedback
from scripts.world_audio import AcousticEncoder, combine_audio, load_patch
from scripts.world_batches import multiscale
from scripts.world_inputs import REGRESSION, CHALLENGE
from scripts.world_intent import corpus, vectorize, fit


def temporal() -> history.Temporal:
    return history.Temporal(
        history.head().eval(), {"simulated": 0.75}, {"simulated": 0.2}, frozenset({"seen"}), frozenset()
    )


def row(t: int, source: str = "new") -> dict:
    return dict(source=source, t=t, values=[t, 10 + t, 0, 1, 1, 0, 1, 1, 0])


def test_features_match_live_and_do_not_look_ahead() -> None:
    torch.manual_seed(37)
    nets = nn.ModuleList([expert(), expert()]).eval()
    patch = temporal()
    learner = Learner(nets, patch)
    seq = torch.tensor([row(i)["values"] for i in range(10)], dtype=torch.float32)
    x, p, y, _ = history.batch(iter([seq]), nets)
    altered = seq.clone()
    altered[6:] += 90
    other = history.batch(iter([altered]), nets)[0]
    torch.testing.assert_close(x[:5], other[:5])
    assert x.shape == (8, history.WIDTH)
    for i in range(9):
        learner.ingest(row(i), "simulated")
        if i:
            assert learner.pending
            expected = patch.model(x[i - 1 : i])[0] * 0.75
            expected[3:5] += 0.2
            torch.testing.assert_close(expected, learner.pending["correction"])
    assert len(learner.recent) == 6
    learner.ingest(row(12), "simulated")
    assert len(learner.recent) == 1 and learner.pending is None
    with pytest.raises(ValueError, match="selection"):
        learner.ingest(row(0, "seen"), "simulated")


def test_replay_overlap_and_missing_steps(tmp_path: Path) -> None:
    path = tmp_path / "track"
    path.write_text(json.dumps(row(0)) + "\n" + json.dumps(row(2)) + "\n")
    with pytest.raises(ValueError, match="Discontinuous"):
        list(history.episodes(path, set()))
    with pytest.raises(ValueError, match="Repeated"):
        list(history.episodes(path, {"new"}))


def test_reject_unrelated_or_nonfinite_weights(tmp_path: Path) -> None:
    path = tmp_path / "head"
    data: dict = dict(format=history.FORMAT, base="old", model=history.head().state_dict())
    torch.save(data, path)
    with pytest.raises(ValueError, match="Different"):
        history.load(path, {"sha256": "new"})
    data["model"]["0.weight"][0, 0] = torch.nan
    torch.save(data, path)
    with pytest.raises(ValueError, match="weights"):
        history.load(path, {"sha256": "old"})


def test_paired_evaluation_does_not_discard_misses() -> None:
    nets = nn.ModuleList([expert(), expert()])
    before, after = Learner(nets), Learner(nets, temporal())
    rows = [row(t) for t in range(7)]
    rows[-1]["values"][4] = 12
    stats = summarize(list(paired((before, after), rows, "simulated")))
    assert stats["count"] == 5 and stats["changed"]["count"] == 1
    assert stats["directions"]["climb"]["count"] == 1
    assert stats["current"] - stats["previous"] == stats["helped"] - stats["hurt"]


def test_no_word_overlap_and_finite_vectors() -> None:
    known = {text.casefold() for text, _ in corpus()}
    assert not known.intersection(s.casefold() for g in CHALLENGE + REGRESSION for s in g)
    assert len(prompts()) == 45
    x = vectorize(["", "Battery!", "battery", "return to base", "inspect"])
    torch.testing.assert_close(x[1], x[2])
    model = fit()
    assert model(x).isfinite().all()
    assert model(x[2:]).argmax(1).tolist() == [0, 2, 1]


def test_protect_unknown_speech_and_verify_identity(tmp_path: Path) -> None:
    keys = torch.eye(3)
    primary = keys[:2]
    detail = keys[2:].expand(2, -1).clone().requires_grad_(True)
    z = combine_audio(primary, detail, keys)
    torch.testing.assert_close(z[0], primary[0])
    z[:, 2].sum().backward()
    assert detail.grad is not None
    assert not detail.grad[0].any() and detail.grad[1].any()
    path = tmp_path / "audio"
    torch.save(dict(model=AcousticEncoder().state_dict(), manifest="a"), path)
    with pytest.raises(ValueError, match="command space"):
        load_patch(path, "b")
    encoder = load_patch(path, "a")
    assert not encoder.training and encoder(torch.zeros(2, 128, 64))[0].isfinite().all()


def test_directional_diagnostics_include_ties_and_rejected_audio() -> None:
    bank = torch.eye(64).repeat(6, 1)
    bank[256:320] = 0
    speech = torch.zeros(2, 11)
    speech[0, 5] = 20
    slot = torch.tensor([[20.0, 0.0, 0.0, 0.0, 0.0, 0.0]]).expand(2, -1)
    counts, _ = feedback(
        dict(panorama=bank, speech=speech, action=slot),
        dict(command=torch.tensor([5, 5]), memory_slots=torch.arange(6)[None, :]),
    )
    assert counts["panorama"] == (320, 384) and counts["panorama_up"] == (0, 64)
    assert counts["action"] == counts["action_heard"] == (1, 2)
    assert counts["action_slot"] == (1, 1)


def test_masked_view_candidate_order_is_irrelevant() -> None:
    cubes = torch.randint(0, 256, (64, 6, 8, 8, 3))
    baseline = multiscale(cubes, 4)
    cubes[:, 4] = cubes[:, 4].flip(0)
    torch.testing.assert_close(multiscale(cubes, 4), baseline.flip(1))


def test_short_horizons_use_same_targets_and_past_only() -> None:
    from scripts.diagnose_recorded import Track, observations

    v = torch.randn(1000, 3)
    track = Track(v, torch.randn(1000, 3), torch.eye(3).repeat(1000, 1, 1), "", 1.0, 0.0)
    past, y = observations(track, 200, rich=True)
    recent, z = observations(track, 20, rich=True)
    torch.testing.assert_close(y, z)
    torch.testing.assert_close(past[:, 0:3], v[200:800:200])
    torch.testing.assert_close(recent[:, 0:3], v[380:980:200])
    v[201:] += 100
    track.position[201:] += 10
    track.attitude[201:] *= -1
    changed, _ = observations(track, 200, rich=True)
    torch.testing.assert_close(past[0], changed[0])


def test_log_disagreement_is_rejected(tmp_path: Path) -> None:
    from scripts.diagnose_recorded import Track, check_log, TEST

    t = Track(torch.zeros(600, 3), torch.zeros(600, 3), torch.eye(3).repeat(600, 1, 1), "", 1.0, 0.0)
    log = tmp_path / "log"
    log.write_text(json.dumps(dict(source=TEST[0], t=2, predicted="hold", actual="climb")) + "\n")
    with pytest.raises(ValueError, match="does not match"):
        check_log(log, {name: t for name in TEST})


def test_limited_updates_isolate_the_effect_of_bias() -> None:
    from scripts.evaluate_history import recorded_controls

    nets = nn.ModuleList([expert(), expert()])
    with torch.no_grad():
        for p in nets.parameters():
            p.zero_()
    model = history.Temporal(history.head().eval(), {"recorded": 0.8}, {"recorded": 0.4}, frozenset(), frozenset())
    rows = [row(i) for i in range(3)]
    rows[-1]["values"][4] = 2
    assert recorded_controls(nets, model, rows) == dict(limited=0, withCalibration=1, count=1)
