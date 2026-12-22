from argparse import Namespace
import json
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
import torch
from torch import nn

from scripts import live_world
from scripts.live_world import GUARDS, MOTION, Monitor, Motion, capacity, combine, gate
from scripts.recorded_eval import TEST
from scripts.world_adapter import DOMAINS, Online, Semantic, Spatial, WorldAdapter, feedback, fingerprint
from scripts.world_batches import Inputs, markers, remember
from scripts.world_inputs import CHALLENGE, REGRESSION, TRAIN
from scripts.world_spatial import earns
from src.speech.command_encoder import AudioInput, BANDS, FRAMES


def test_all_domains_and_guardrails_required() -> None:
    counts = {k: (900, 1000) for k in DOMAINS + GUARDS + MOTION}
    assert gate(counts)["ready"]
    for k in counts:
        for bad in [(899, 1000), (0, 0), (1001, 1000)]:
            assert gate({**counts, k: bad})["blocked"] == [k]
        assert gate({j: v for j, v in counts.items() if j != k})["blocked"] == [k]
    assert not gate({**counts, "recorded": (7, 7)})["ready"]
    assert not gate({**counts, "simulation": (7, 7)})["ready"]
    assert combine([{"a": (1, 1)}, {"a": (1, 99)}]) == {"a": (2, 100)}


def test_stream_separates_sources_and_incomplete_logs(tmp_path: Path) -> None:
    log = tmp_path / "motion"
    m = Motion(log)
    assert m.read() == {}
    first = dict(
        source=next(iter(TEST)),
        t=2,
        actual="hold",
        predicted="hold",
        baseline="east",
        before="a",
        after="b",
        update=1,
        delta=0.002,
    )
    second = dict(first, source="coast-12", predicted="west", baseline="hold", before="b", after="c", update=2)
    log.write_text(json.dumps(first) + "\n" + json.dumps(second))
    initial = m.read()
    assert initial["recorded"]["helped"] == 1 and "simulation" not in initial
    with log.open("a") as f:
        f.write("\n")
    new = m.read()
    assert new["recorded"]["score"] == [1, 1] and new["simulation"]["score"] == [0, 1]
    assert m.read() == new and new["simulation"]["hurt"] == 1
    with log.open("a") as f:
        f.write(json.dumps(second) + "\n")
    with pytest.raises(ValueError, match="Discontinuous"):
        m.read()


@pytest.mark.parametrize("clock", [2, 4, None, 3.0])
def test_replay_rejects_duplicate_or_missing_tick(tmp_path: Path, clock: object) -> None:
    log = tmp_path / "motion"
    event = dict(source=TEST[0], actual="hold", predicted="hold", baseline="east",
                 update=1, before="a", after="b", delta=0.0, t=2)
    log.write_text(json.dumps(event) + "\n")
    motion = Motion(log)
    assert motion.read()["recorded"]["score"] == [1, 1]
    with log.open("a") as f:
        f.write(json.dumps(dict(event, update=2, before="b", after="c", t=clock)) + "\n")
    with pytest.raises(ValueError, match="replay clock"):
        motion.read()
    assert motion.last == 1 and motion.rows["recorded"]["score"] == [1, 1]


def test_no_cross_split_wordings() -> None:
    rows = [s.strip().casefold() for groups in (TRAIN, REGRESSION, CHALLENGE) for group in groups for s in group]
    assert len(rows) == len(set(rows))


def test_corrupted_tags_and_thresholded_voice_actions() -> None:
    templates = torch.zeros(6, 6, 6, 3)
    templates[:, 3:5, 1:5] = 255
    b = markers(templates, 8, torch.Generator().manual_seed(15))
    assert b["integrity"][:48].all() and not b["integrity"][48:].any()
    assert "slots" not in remember(b)
    sample = {"memory_slots": torch.arange(6)[None, :], "command": torch.tensor([5, 5, 5, 0])}
    audio = torch.zeros(4, 11)
    audio[0, 5] = 20
    audio[1, 6] = 20
    action = torch.zeros(4, 6)
    action[:, 0] = 12
    counts, _ = feedback({"speech": audio, "action": action}, sample)
    assert counts["action"] == (1, 3) and counts["reject_unknown"] == (1, 1)


def test_panorama_ties_are_misses() -> None:
    counts, _ = feedback({"panorama": torch.zeros(64, 64)}, {})
    assert counts["panorama"] == (0, 64)


def test_camera_expansion_requires_benefit_and_preserves_classes() -> None:
    base = {k: 0.9 for k in GUARDS if k.startswith("recall_")}
    base["camera"] = 0.91
    assert earns(base, dict(base, camera=0.93))
    assert not earns(base, base)
    assert not earns(base, dict(base, camera=0.99, recall_wall=0.85))
    assert not earns(base, {"camera": 0.99})
    assert torch.count_nonzero(Spatial()(torch.rand(960, 56))) == 0
    src = Inputs.__new__(Inputs)
    src.images = {"train": [0]}
    import numpy as np

    with pytest.raises(ValueError, match="Only training"):
        src.camera([1], np.random.default_rng(1), augment=True)


def test_capacity_counts_once_and_grows_past_starting_size() -> None:
    model = nn.Sequential(nn.Linear(2, 5), nn.Linear(5, 1).requires_grad_(False))
    layout = {"format": "minimac-13-q8-v1", "experts": [7] * 5 + [6] * 11, "parameters": 1009661184}
    sizes = capacity(layout, model)
    assert sizes["trainable"] == 15 and sizes["perToken"] == 190788864 and sizes["coreTrainable"] == 0
    added = 3 * 896 * 3584
    expanded = capacity(dict(layout, experts=[7] * 16, parameters=1009661184 + 11 * added), model)
    assert expanded["core"] > sizes["core"] and expanded["perToken"] == sizes["perToken"]


def test_causal_adapter_scores_before_update_and_freezes_control(tmp_path: Path) -> None:
    torch.manual_seed(185)
    src = Inputs.__new__(Inputs)
    src.root = tmp_path
    src.identity = {"states": torch.randn(11, 896).tolist()}
    src.text = {"states": torch.randn(6, 896), "split": torch.zeros(6), "target": torch.tensor([0, 0, 1, 1, 2, 2])}
    (tmp_path / "audio1").mkdir()
    torch.save(AudioInput().state_dict(), tmp_path / "audio1/input.pt")
    net = WorldAdapter.__new__(WorldAdapter)
    nn.Module.__init__(net)
    net.semantic = Semantic(src)
    net.add_module("camera", nn.Linear(2, 5))
    net.panorama = nn.Sequential(nn.Linear(2, 1))
    net.assignment = nn.Parameter(torch.ones(4))
    net.calibration = nn.Parameter(torch.zeros(2, 3))
    online = Online(net)
    b = dict(
        memory=torch.rand(6, 16),
        speech=torch.rand(3, FRAMES, BANDS),
        command=torch.tensor([5, 6, 0]),
        memory_slots=torch.arange(6)[None, :],
        bids=torch.randn(1, 4, 4),
        feasible=torch.tensor([[False, True, True, True]]),
        choice=torch.tensor([2]),
        facts=torch.ones(1, 3),
        quote=torch.ones(1, 2),
        outcome=torch.tensor([[1.0, 2.0]]),
        **src.language(0),
    )
    before = fingerprint(net)
    out = net(b)
    assert out["assignment"][0, 0] < -1e5
    other = net(
        dict(
            b,
            command=b["command"].flip(0),
            intent=b["intent"].flip(0),
            outcome=b["outcome"] * 8,
            memory_slots=b["memory_slots"].flip(1),
            choice=torch.tensor([1]),
        )
    )
    assert all(torch.equal(v, other[k]) for k, v in out.items())
    swapped = net(dict(b, memory=b["memory"].flip(0)))
    torch.testing.assert_close(swapped["action"], out["action"].flip(1))
    assert online.compare(b)[0] == online.compare(b)[1] and fingerprint(net) == before
    event = online.update(b)
    assert event["before"] == before == fingerprint(online.original)
    assert event["counts"] == event["original"] == feedback(out, b)[0]
    assert event["after"] != before and event["after"] == fingerprint(net)
    assert event["changes"]["camera"] == 0
    assert event["changes"]["sound"] > 0 and event["changes"]["visual"] > 0
    monitor = Monitor()
    monitor.observe(dict(event, excluded=2))
    assert monitor.steps["camera"] == 0 and monitor.steps["visual"] == 1 and monitor.excluded == 2


def test_full_core_journal_replays_real_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import world_core
    from src.model.llm import ContinualLLM, ModelConfig
    from src.model.sparse import capacity as model_capacity

    monkeypatch.setattr("src.speech.command_encoder.WIDTH", 16)
    torch.manual_seed(151)
    cfg = ModelConfig(
        vocab_size=200,
        d_model=16,
        d_ff=32,
        num_layers=2,
        num_query_heads=2,
        num_kv_heads=1,
        max_seq_len=256,
        expert_counts=(3, 3),
    )
    parent = ContinualLLM(cfg)
    parent_path = tmp_path / "model.pt"
    torch.save(dict(config=vars(cfg), model_state_dict=parent.state_dict()), parent_path)
    digest = world_core.file_hash(parent_path)

    class Tokenizer:
        def __len__(self) -> int:
            return 200

        def encode(self, text: str) -> list[int]:
            return [ord(c) for c in text]

    monkeypatch.setattr(world_core.BPETokenizer, "load", lambda _path: Tokenizer())
    src = Inputs.__new__(Inputs)
    src.core = dict(experts=[3, 3], checkpoint=digest, parameters=model_capacity(parent)["total"])
    src.identity = dict(intents=["no", "yes"], states=torch.randn(2, 16).tolist())
    live = world_core.CoreTrainer(tmp_path, src, tmp_path)
    initial = world_core.weights_hash(parent)
    assert initial == live.initial
    assert all(p.requires_grad for p in live.net.parameters())
    assert live.net.lm_head.weight is live.net.token_embedding.weight
    data = {"text": torch.zeros(1, 16), "word_index": torch.tensor([0]), "speech": torch.zeros(1)}
    first = live.prepare(data, True)
    assert first["text"].requires_grad
    first["text"][0, 0].backward()
    live.step()
    assert live.stats["verified"] != initial
    second = live.prepare(data, True)
    assert second["key_shift"].requires_grad
    second["key_shift"][0, 1].backward()
    live.step()
    assert live.stats["changed"] > 0 and live.stats["experts"] > 0
    final = live.verify()
    assert world_core.file_hash(parent_path) == digest
    out = tmp_path / "restored"
    out.mkdir()
    reloaded = world_core.CoreTrainer(tmp_path, src, out, live.journal, 2, final)
    assert reloaded.verify() == final and reloaded.revision == 2
    assert reloaded.journal.read_bytes() == live.journal.read_bytes()
    coverage = world_core.WeightCoverage()
    replay = world_core.restore(tmp_path, live.journal, 2, coverage=coverage)
    assert world_core.weights_hash(replay) == final
    stats = coverage.summary(replay)
    assert 0 < stats["everChanged"] <= stats["total"] == model_capacity(parent)["total"]
    assert 0 < stats["expertsChanged"] <= stats["expertsTotal"] == 6
    with pytest.raises(ValueError, match="Incomplete"):
        world_core.restore(tmp_path, live.journal, 3)
    rows = live.journal.read_text().splitlines()
    entry = json.loads(rows[1])
    entry["sha256"] = "0" * 64
    live.journal.write_text(rows[0] + "\n" + json.dumps(entry) + "\n")
    with pytest.raises(ValueError, match="diverged"):
        world_core.restore(tmp_path, live.journal, 1)


def test_interrupt_waits_for_final_snapshot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = Namespace(port=0, output=tmp_path / "run")

    def finish(options: Namespace, monitor: Monitor, stop: Event) -> None:
        assert stop.wait(timeout=5)
        live_world.write_snapshot(options.output, dict(monitor.data, phase="Stopped"))

    with patch.object(live_world, "ThreadingHTTPServer") as server, patch.object(live_world, "run", finish):
        server.return_value.__enter__.return_value.serve_forever.side_effect = KeyboardInterrupt
        live_world.serve(args)

    assert json.loads((args.output / "state.json").read_text())["phase"] == "Stopped"
    assert "Waiting for the trainer" in capsys.readouterr().out


def test_validation_holds_readiness_without_advancing_weights():
    monitor = Monitor()
    prior = dict(phase="Learning", at=123, step=19, digest="saved", gate={"ready": True})
    monitor.data = prior
    monitor.validating(20)
    assert monitor.data == dict(
        prior, phase="Validating", pendingStep=20, gate={"ready": False}
    )
    assert prior["gate"]["ready"]
