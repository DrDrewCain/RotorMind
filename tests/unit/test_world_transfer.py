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
    study.train(
        tmp_path, tmp_path / "long", None, 1, context=True, displacement=True, balanced=True
    )
    replay = study.replay_checkpoint(tmp_path / "long", source)
    assert replay["oneSecond"]["n"] == 2 and replay["flights"] == 1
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


def test_spectral_variation_preserves_silence_and_separates_examples():
    from scripts.command_transfer import vary_channel

    power = torch.ones(3, 128, 64)
    power[1].zero_()
    torch.manual_seed(72)
    variant = vary_channel(power)
    assert variant.shape == power.shape and variant.isfinite().all()
    assert not variant[1].any() and not torch.equal(variant[0], variant[2])
    assert (variant >= 0).all() and torch.equal(power[0], torch.ones_like(power[0]))


def test_long_motion_looks_back_without_dropping_cold_starts():
    from scripts.forecast_transfer import samples

    v = torch.randn(1650, 3)
    brief, target = samples(v, 200)
    history, actual = samples(v, 200, context=True)
    torch.testing.assert_close(history[:, :21], brief)
    torch.testing.assert_close(target, actual)
    torch.testing.assert_close(history[0, -1], v[0])
    torch.testing.assert_close(history[-1, -1], v[600])
    v[201:] += 10.0
    torch.testing.assert_close(samples(v, 200, context=True)[0][0], history[0])


def test_compass_votes_transform_back_to_world_coordinates():
    from scripts.forecast_transfer import compass
    from scripts.train_flight import directions

    class Persistence(torch.nn.Module):
        def forward(self, x):
            label = directions(x[:, 0])
            scores = torch.nn.functional.one_hot(label, 7).float()[:, None].expand(-1, 4, -1)
            return scores, x[:, :4]

    x = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=torch.float32,
    )[:, None, :].expand(-1, 21, -1)
    torch.testing.assert_close(
        compass(Persistence(), x).argmax(-1), torch.arange(7)[:, None].expand(-1, 4)
    )


def test_balanced_training_uses_complete_banks_and_preserves_edge_pairs():
    from scripts.seam_transfer import bank_loss, reorder_edges

    x = torch.arange(2 * 5 * 5 * 80).reshape(2, 5, 5, 80)
    moved = reorder_edges(x, torch.tensor([2, 3, 1, 0]))
    torch.testing.assert_close(moved[..., ::4], x[..., 2::4])
    torch.testing.assert_close(moved[..., 2::4], x[..., 1::4])
    logits = torch.randn(2, 5, 5, requires_grad=True)
    perm = torch.tensor([4, 0, 2, 3, 1])
    loss = bank_loss(logits)
    torch.testing.assert_close(loss, bank_loss(logits[:, perm][:, :, perm]))
    assert loss > bank_loss(logits + 4 * torch.eye(5))
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        bank_loss(logits[:, :-1])


def test_recording_remix_uses_only_train_and_repeats_by_seed(tmp_path):
    from hashlib import sha256
    from scripts.command_transfer import remix

    pcm = (torch.randn(16000) * 2048).short().numpy().tobytes()
    key = sha256(pcm).hexdigest()
    (tmp_path / (key + ".pcm")).write_bytes(pcm)
    rows = [dict(sha256=key, label=2, split="train", source="synthetic"), dict(split="test")]
    a = remix(tmp_path, rows, 42)
    assert a.shape == (1, 128, 64) and a.isfinite().all()
    torch.testing.assert_close(a, remix(tmp_path, rows, 42))
    assert not torch.equal(a, remix(tmp_path, rows, 43))


def test_balanced_flight_weights_reduce_class_imbalance_with_finite_missing_labels():
    from scripts.forecast_transfer import balance_weights

    labels = torch.tensor([[1, 1, 3, 2], [0, 1, 1, 1], [1, 3, 0, 1]])
    w = balance_weights(labels)
    assert w.shape == (7,) and w.isfinite().all()
    assert 0 < w[1] < w[3] < w[2]
    torch.testing.assert_close(w[labels].mean(), torch.tensor(1.0))


def test_displacement_features_use_only_past_velocity_and_reset_at_start():
    from scripts.forecast_transfer import samples, Forecast

    v = torch.ones(2600, 3)
    x, y = samples(v, 200, displacement=True)
    ref, labels = samples(v, 200)
    torch.testing.assert_close(y, labels)
    torch.testing.assert_close(x[:, :21], ref)
    assert Forecast(displacement=True)(x)[0].shape == (len(x), 4, 7)
    # One second of movement, independent of the future.
    torch.testing.assert_close(x[0, 21], torch.ones(3) / 2)
    v[201:] = 100.0
    torch.testing.assert_close(samples(v, 200, displacement=True)[0][0], x[0])


def test_cross_speaker_alignment_skips_unknown_and_single_voice_commands():
    from scripts.command_transfer import speaker_loss

    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    y = torch.tensor([1, 1, 2, 0])
    voices = torch.tensor([0, 1, 2, 3])
    loss = speaker_loss(z, y, voices)
    assert loss < speaker_loss(z[[0, 2, 1, 3]], y, voices)
    loss.backward()
    assert z.grad is not None and z.grad.isfinite().all()
    assert speaker_loss(z, y, voices * 0) == 0
    assert speaker_loss(z, y * 0, voices) == 0


def test_seam_continuation_verifies_the_exact_training_data(tmp_path):
    from scripts.seam_transfer import load_seam, matcher

    path = tmp_path / "weights.pt"
    photos = {"a.jpg": "012"}
    torch.save(
        dict(training=["a"], validation="b", photos=photos, model=matcher().state_dict()), path
    )
    assert not load_seam(path, ["a"], ["c"], dev="b", hashes=photos).training
    with pytest.raises(ValueError, match="training data"):
        load_seam(path, ["a"], ["c"], dev="d", hashes=photos)
    with pytest.raises(ValueError, match="training data"):
        load_seam(path, ["a"], ["c"], dev="b", hashes={})
