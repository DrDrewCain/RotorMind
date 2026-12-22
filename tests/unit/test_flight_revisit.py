import pytest
import torch

from scripts.flight_revisit import Revisit, retrieval, select_memory
from scripts.compass_flight import turn, turn_ids


def history(v, hop=20):
    return v.unfold(0, 21, hop).transpose(1, 2)


def test_retrieval_uses_completed_motion_within_the_flight_only():
    v = torch.ones(121, 3)
    v[:, 1:] = 0
    x = history(v)
    links = retrieval(x, ["a"] * 6, 20)
    assert not links[:2].any()
    # At three seconds only the first observed second is an eligible query match.
    assert links[2, 1, 0, 0] == 1
    assert links[2, 2, 0, 0] == -1
    assert links[2, 1, 0, 1] == 1
    assert links[2, 2, 0, 1] == 0
    assert links[2, 2, 0, 8 + 1] == 1  # Reverse passage, heading west.
    assert not torch.equal(links[:, :, 0], links[:, :, 1])
    both = retrieval(x, ["a"] * 3 + ["b"] * 3, 20)
    assert torch.equal(both[3:], links[:3])
    assert not select_memory(links, "blind").any()
    assert torch.equal(select_memory(links, "velocity"), links[:, :, 0])
    assert torch.equal(select_memory(links, "spatial"), links[:, :, 1])


def test_dense_queries_match_replay_and_do_not_see_the_tail():
    v = torch.randn(2401, 3, generator=torch.Generator().manual_seed(123))
    dense = history(v, 1)
    slow = history(v)
    mem = retrieval(slow, ["a"] * len(slow), 20)
    torch.testing.assert_close(mem, retrieval(dense, ["a"] * len(dense), 1)[::20])
    for n in [1, 3, 12, 120]:
        truncated = slow[max(0, n - 97) : n]
        partial = retrieval(truncated, ["a"] * len(truncated), 20)
        torch.testing.assert_close(partial[-1], mem[n - 1])
    other = retrieval(turn(slow, 1), ["z"] * len(slow), 20)
    torch.testing.assert_close(other[:, turn_ids(1)], mem, atol=2e-6, rtol=2e-5)


def test_no_interpolation_across_boundary_or_unmeasured_gaps():
    x = history(torch.randn(101, 3)).clone()
    for ids, hop in [(["s"] * 4, 20), (["s"] * 5, 5), (["s", "s", "d", "d", "s"], 20)]:
        with pytest.raises(ValueError):
            retrieval(x, ids, hop)
    x[3, 0, 1] += 1
    with pytest.raises(ValueError):
        retrieval(x, ["s"] * 5, 20)
    with pytest.raises(ValueError):
        Revisit("route")


def test_only_the_spatial_reader_uses_the_position_match():
    from scripts.flight_revisit import BASE, WIDTH, PhaseOnly, RULES

    base = PhaseOnly("phase").eval()
    motion = torch.randn(4, BASE) * 0.1
    routes = torch.tensor([0, 1, 0, 1])
    recent = torch.randn(4, 7, 2, WIDTH)
    original = torch.cat([motion, recent.flatten(1)], 1)
    recent[:, :, 1] += 1
    altered = torch.cat([motion, recent.flatten(1)], 1)
    with torch.inference_mode():
        prior = base(original, routes)[0]
        for mode in RULES:
            net = Revisit(mode).eval()
            net.load_state_dict({**net.state_dict(), **base.state_dict()})
            torch.testing.assert_close(net(original, routes)[0], prior)
            net.reader[-1].weight.fill_(0.05)
            a, b = net(original, routes)[0], net(altered, routes)[0]
            torch.testing.assert_close(a[:, :-1], prior[:, :-1])
            assert torch.equal(a, b) == (mode != "spatial")


def test_missing_control_or_duplicate_cannot_pass():
    from scripts.revision_trial import passes
    from scripts.flight_revisit import RULES

    with pytest.raises(ValueError):
        passes("euroc", {"phase": {}, "spatial": {}, "velocity": {}}, {}, 1, RULES)
    with pytest.raises(ValueError):
        passes("euroc", {}, {}, 1, ("blind", "spatial", "spatial"))


def test_resume_requires_exact_checkpoints_and_no_prior_scores(tmp_path):
    import json
    from scripts.flight_revisit import RULES
    from scripts.revisit_trial import SPEC, load_readers, study
    from scripts.harmonic_flight import Harmonic
    from scripts.flight_dynamics import Dynamics
    from scripts.recorded_words import digest
    from scripts.world_adapter import fingerprint

    encoder, phase = Dynamics(), Harmonic("phase")
    lock = dict(
        policy=digest(SPEC),
        encoder=fingerprint(encoder),
        hashes={"phase": fingerprint(phase)},
        models={},
    )
    for name in RULES:
        folder = tmp_path / name
        folder.mkdir()
        net = Revisit(name)
        net.load_state_dict({**net.state_dict(), **phase.state_dict()})
        path = folder / "reader.pt"
        torch.save(net.reader.state_dict(), path)
        lock["models"][name] = dict(sha=digest(path), rank=fingerprint(net.reader))
        lock["hashes"][name] = fingerprint(net)
    (tmp_path / "lock.json").write_text(json.dumps(lock))
    arms, restored = load_readers(tmp_path, encoder, phase)
    assert restored == lock and set(arms) == {"phase", *RULES}
    assert all(not model.training for model in arms.values())
    (tmp_path / "spatial/reader.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Wrong reader file"):
        load_readers(tmp_path, encoder, phase)
    (tmp_path / "spatial/flight-attention.jsonl").touch()
    with pytest.raises(ValueError, match="no scored traces"):
        study(tmp_path, tmp_path, resume=True)
