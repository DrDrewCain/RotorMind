"""Acceptance checks for the optional noise-robust sensor paths."""

import pytest
import torch


def test_speech_is_gain_invariant_and_does_not_use_other_utterances():
    from scripts.command_transfer import CommandEncoder

    model = CommandEncoder().eval()
    signal = torch.rand(1, 128, 64)
    single = model(signal)
    paired = model(torch.cat([signal * 16, torch.zeros_like(signal)]))
    assert paired.isfinite().all() and single.shape == (1, 896)
    torch.testing.assert_close(single, paired[:1], atol=1e-5, rtol=1e-4)


def test_unknown_rejection_cannot_be_traded_for_command_accuracy():
    from scripts.command_transfer import quality

    assert quality(1.0, 1.0, 0.89) < quality(0.90, 0.9, 0.95)


def test_training_fails_closed_on_duplicate_speakers():
    from scripts.command_transfer import check_split

    with pytest.raises(ValueError, match="speaker"):
        check_split(
            [dict(speaker="same", sha256=str(i), split=s) for i, s in enumerate(("train", "test"))]
        )


def test_bank_scaling_preserves_all_ties_and_is_permutation_equivariant():
    from scripts.seam_transfer import balanced_logits

    x = torch.randn(2, 64, 64)
    x[:, :, 3] = x[:, :, 19]
    rows, cols = torch.randperm(64), torch.randperm(64)
    z = balanced_logits(x)
    assert torch.equal(z[:, :, 3], z[:, :, 19])
    torch.testing.assert_close(
        balanced_logits(x[:, rows][:, :, cols]), z[:, rows][:, :, cols], atol=2e-5, rtol=2e-5
    )
    assert balanced_logits(torch.zeros_like(x)).diff(dim=-1).count_nonzero() == 0


def test_unseen_face_is_compared_only_as_permutable_candidates():
    from scripts.seam_transfer import seam_features

    rgb = torch.randint(0, 256, (64, 6, 64, 64, 3), dtype=torch.uint8)
    z = seam_features(rgb, 2)
    rgb[:, 2] = rgb[:, 2].flip(0)
    torch.testing.assert_close(seam_features(rgb, 2), z.flip(1))


def test_panoramas_follow_renderer_axis_order():
    from scripts.seam_transfer import project

    lat = torch.linspace(250, 0, 256)[:, None].expand(256, 512)
    lon = torch.linspace(0, 250, 512)[None, :].expand(256, 512)
    cube = project(torch.stack([lat, lon, lat], -1).byte())
    assert cube.shape == (6, 64, 64, 3) and cube.dtype == torch.uint8
    assert cube[4, 31, 31, 0] > 245 and cube[5, 31, 31, 0] < 5
    assert cube[0, 31, 31, 1] < cube[1, 31, 31, 1]
    assert cube[0, -1, 31, 0] > cube[0, 0, 31, 0]
    with pytest.raises(ValueError):
        project(torch.zeros(64, 64, 3))


def test_history_never_depends_on_future_data():
    from scripts.forecast_transfer import samples

    v = torch.randn(805, 3)
    x, y = samples(v, 200)
    assert torch.equal(x[:, 0], v[200:605:200])
    assert torch.equal(y[:, -1], v[400::200])
    v[201:] += 3.0
    changed, future = samples(v, 200)
    torch.testing.assert_close(changed[0], x[0])
    assert not torch.equal(y[0], future[0])


def test_transfer_uses_measured_velocity_only_and_identical_axis_convention(tmp_path):
    from scripts.forecast_transfer import read_flight

    p = tmp_path / "trace.csv"
    header = "elapsed_time,drone_velocity_linear_x,drone_velocity_linear_y,drone_velocity_linear_z,gate1_int_x"
    rows = [f"{i/500},2,3,4,999" for i in range(1500)]
    p.write_text("\n".join([header, *rows]))
    v = read_flight(p)
    assert torch.equal(v, torch.tensor([[2.0, 4.0, -3.0]]).expand(600, 3))
    p.write_text("\n".join([header, *rows[:80], *rows[81:]]))
    with pytest.raises(ValueError, match="500"):
        read_flight(p)


def test_directional_bottleneck_is_shared_across_forecast_horizons():
    from scripts.forecast_transfer import Forecast

    net = Forecast()
    x = torch.randn(4, 21, 3)
    logits, velocity = net(x)
    assert logits.shape == (4, 4, 7) and velocity.shape == (4, 4, 3)
    for branch in [logits[:, 0], logits[:, -1], velocity]:
        grad = torch.autograd.grad(
            branch.square().mean(), next(net.encoder.parameters()), retain_graph=True
        )[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0


def test_audio_fusion_requires_consensus_to_override_unknown():
    from scripts.command_transfer import fuse

    keys = torch.eye(4)
    primary = keys[[0, 0, 0, 1]]
    detail = keys[[0, 1, 1, 0]]
    third = keys[[1, 2, 1, 0]]
    result = fuse(primary, detail, third, keys)
    assert result.argmax(1).tolist() == [0, 0, 1, 0]


def test_patch_checks_manifest_and_finite_weights(tmp_path):
    from scripts.command_transfer import CommandEncoder, load_command

    p = tmp_path / "command.pt"
    net = CommandEncoder()
    with torch.no_grad():
        next(net.parameters())[0].fill_(float("nan"))
    torch.save(dict(model=net.state_dict(), manifest="a"), p)
    with pytest.raises(ValueError, match="manifest"):
        load_command(p, "b")
    with pytest.raises(ValueError, match="finite"):
        load_command(p, "a")


def test_panorama_refuses_held_out_training_data(tmp_path):
    from scripts.seam_transfer import load_seam, matcher

    p = tmp_path / "seam.pt"
    torch.save(dict(model=matcher().state_dict(), training=["Test"], validation="Dev"), p)
    with pytest.raises(ValueError, match="split"):
        load_seam(p, ["Train"], ["Test"])


def test_utterance_variants_keep_original_first_and_do_not_mix_rows():
    from scripts.command_transfer import variants

    x = torch.rand(2, 128, 64)
    a = variants(x)
    assert a.shape == (5, 2, 128, 64)
    assert torch.equal(a[0], x)
    torch.testing.assert_close(variants(x.flip(0)), a.flip(1))


def test_transfer_wins_do_not_override_unknown_audio_gate():
    from scripts.live_world import DOMAINS, GUARDS, MOTION, gate

    evidence = {name: (950, 1000) for name in DOMAINS + MOTION + GUARDS}
    evidence["reject_unknown"] = (89, 100)
    assert gate(evidence)["blocked"] == ["reject_unknown"]


def test_forecast_comparison_uses_reproducible_independent_seeds(tmp_path, monkeypatch):
    import json
    from hashlib import sha256
    from types import SimpleNamespace

    from scripts import forecast_transfer as study

    def read_fixture(raw):
        return SimpleNamespace(
            velocity=torch.linspace(0, 1, 1803).reshape(-1, 3), digest=sha256(raw).hexdigest()
        )

    monkeypatch.setattr(study, "read", read_fixture)
    for name in study.TRAIN + study.VALIDATION + study.TEST:
        (tmp_path / (name + ".csv")).write_bytes(name.encode())

    def run(i, seed):
        p = tmp_path / str(i)
        study.train(tmp_path, p, None, 1, seed=seed)
        assert json.loads((p / "metrics.json").read_text())["seed"] == seed
        return torch.load(p / "forecast.pt", weights_only=True)["model"]["encoder.0.weight"]

    a = run(1, 73)
    assert torch.equal(a, run(2, 73))
    assert not torch.equal(a, run(3, 74))

    source = tmp_path / "records"
    source.mkdir()
    for filename in ("flight.csv", "copy.csv"):
        (source / filename).write_bytes(b"new trace")
    monkeypatch.setattr(study, "nano_segments", lambda p: [read_fixture(b"").velocity])
    study.train(tmp_path, tmp_path / "dedup", None, 1, nano=source)
    metrics = json.loads((tmp_path / "dedup" / "metrics.json").read_text())
    assert metrics["nanoFlights"] == 1
    assert metrics["skippedDuplicates"] == ["flight.csv"]
    (source / "held.csv").write_bytes(study.TEST[0].encode())
    with pytest.raises(ValueError, match="Duplicate"):
        study.train(tmp_path, tmp_path / "bad", None, 1, nano=source)


def test_nanobench_uses_past_positions_and_never_bridges_gaps(tmp_path):
    from scripts.forecast_transfer import nano_segments

    path = tmp_path / "flight.csv"

    def write(shift):
        rows = ["t,px,py,pz,vx,vy,vz,sp_ctrltarget_x"]
        for i in [*range(301), *range(310, 611)]:
            rows.append(f"{i*.01},{i*.01+(shift if i>200 else 0)},{i*.02},{i*.03},51,42,66,99")
        path.write_text("\n".join(rows))

    write(0)
    a, b = nano_segments(path)
    assert 590 <= len(a) <= 600 and a.shape == b.shape
    torch.testing.assert_close(a, torch.tensor([1.0, 3.0, -2.0]).expand_as(a))
    write(10)
    changed = nano_segments(path)[0]
    torch.testing.assert_close(a[:390], changed[:390])
    assert not torch.equal(a, changed)


def test_maneuver_labels_are_invariant_to_global_heading():
    from scripts.forecast_transfer import maneuvers, rotate

    now = torch.tensor([[[1.0, 0.0, 0.0]]] * 6)
    future = torch.tensor(
        [
            [[1.0, 0.0, 0.0]],
            [[0.35, 0.0, 0.0]],
            [[0.0, 0.0, 1.0]],
            [[0.0, 1.0, 0.0]],
            [[0.0, -1.0, 0.0]],
            [[0.0, 0.0, 0.0]],
        ]
    )
    targets = maneuvers(now, future)
    assert targets.flatten().tolist() == [0, 1, 2, 3, 4, 5]
    assert torch.equal(targets, maneuvers(*rotate(now, future)))


def test_maneuver_learning_updates_shared_history_but_never_reads_future_at_inference():
    from scripts.forecast_transfer import Forecast

    model = Forecast(maneuver=True).eval()
    x = torch.randn(3, 21, 3)
    scores, velocity, aux = model.predict(x)
    assert aux is not None and aux.shape == (3, 4, 6)
    assert torch.equal(scores, model(x)[0])
    aux.square().sum().backward()
    assert next(model.encoder.parameters()).grad.norm() > 0


def test_transfer_evaluation_pairs_with_existing_refined_checkpoint(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from scripts import evaluate_refinements as ev

    calls = []

    def init(src, initial, spatial, refine=None, command=None, seam=None):
        calls.append((refine, command, seam))
        return SimpleNamespace(digest="ok"), {"digest": "initial"}

    monkeypatch.setattr(ev, "initialize", init)

    def stop(src):
        raise RuntimeError("started validation")

    monkeypatch.setattr(ev, "Inputs", lambda *a: object())
    monkeypatch.setattr(ev, "validation", stop)
    audio, cmd, pano = [tmp_path / n for n in ["a", "c", "s"]]
    with pytest.raises(RuntimeError, match="started validation"):
        ev.evaluate(tmp_path, tmp_path, tmp_path, audio, command=cmd, seam=pano)
    assert calls == [(audio, None, None), (audio, cmd, pano)]


def test_external_replay_blocks_training_overlap_and_repeated_csv(tmp_path):
    from hashlib import sha256

    from scripts.forecast_transfer import Forecast, replay

    blank = "t,px,py,pz\n" + "\n".join(f"{i*.01},0,0,{i*.01}" for i in range(404))
    f = tmp_path / "first.csv"
    f.write_text(blank)
    (tmp_path / "second.csv").write_text(blank)
    net = Forecast()
    with pytest.raises(ValueError, match="overlap"):
        replay(net, tmp_path, {sha256(f.read_bytes()).hexdigest()})
    result = replay(net, tmp_path, set())
    assert result["flights"] == 1
    assert result["oneSecond"]["n"] == 3 and result["oneSecond"]["climbs"] == 3


@pytest.mark.parametrize("reverse", [False, True])
def test_restored_branches_keep_the_saved_parameter_order(reverse):
    from scripts.command_transfer import CommandEncoder
    from scripts.live_world import WIDTH, AcousticEncoder, restore_sensors
    from scripts.world_adapter import fingerprint

    def container():
        net = torch.nn.Module()
        net.semantic = torch.nn.Module()
        return net

    saved = container()
    parts = [("acoustic", AcousticEncoder()), ("words", torch.nn.Linear(WIDTH, 3, bias=False))]
    for name, branch in reversed(parts) if reverse else parts:
        setattr(saved.semantic, name, branch)
    saved.semantic.command = CommandEncoder()
    new = container()
    restore_sensors(new, saved.state_dict())
    new.load_state_dict(saved.state_dict())
    assert fingerprint(new) == fingerprint(saved)
