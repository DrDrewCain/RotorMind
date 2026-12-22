from pathlib import Path

import pytest
import torch


def test_latent_windows_match_live_inputs_before_target_arrives():
    from scripts.flight_jepa import examples, observation

    rows = torch.randn(9, 9)
    x, y = examples(rows)
    torch.testing.assert_close(x[0], observation(rows[0], rows[1]))
    torch.testing.assert_close(
        y, torch.stack([observation(rows[i], rows[i + 1]) for i in range(1, 8)])
    )
    torch.testing.assert_close(y[:, 0], rows[2:, 3:6])
    rows[2:] += 55
    after, next_state = examples(rows)
    torch.testing.assert_close(after[0], x[0])
    assert not torch.equal(next_state[0], y[0])


def test_jepa_learner_updates_predictor_without_target_gradients():
    from scripts.flight_jepa import MotionJEPA, objective
    from src.world.jepa import frozen_copy, ema_update

    torch.manual_seed(27)
    net = MotionJEPA()
    teacher = frozen_copy(net.encoder)
    x = torch.randn(24, 5, 3)
    x[:4, 0] = 0
    y = torch.randn_like(x)
    prediction = net(x)
    assert prediction.shape == (24, 7)
    torch.testing.assert_close(net(x[:1]), prediction[:1])
    loss = objective(net, teacher, x, y, 1.0)
    loss.backward()
    for module in [net.encoder, net.predictor, *net.experts]:
        assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    original = next(teacher.parameters()).clone()
    torch.optim.SGD(net.parameters(), lr=0.01).step()
    ema_update(teacher, net.encoder, 0.9)
    assert not torch.equal(original, next(teacher.parameters()))


def test_changing_hidden_target_changes_alignment_only():
    from scripts.flight_jepa import MotionJEPA, objective
    from src.world.jepa import frozen_copy

    net = MotionJEPA()
    teacher = frozen_copy(net.encoder)
    x, y = torch.randn(2, 16, 5, 3)
    different = y.clone()
    different[:, 1:4] += 3.0
    torch.testing.assert_close(
        objective(net, teacher, x, y, 0.0), objective(net, teacher, x, different, 0.0)
    )
    assert not torch.isclose(
        objective(net, teacher, x, y, 1.0), objective(net, teacher, x, different, 1.0)
    )


def test_jepa_windows_do_not_cross_recording_boundaries():
    from scripts.flight_jepa import stack_examples

    rows = [torch.ones(5, 9), torch.zeros(4, 9)]
    x, y = stack_examples(rows)
    assert len(x) == len(y) == 5
    assert torch.equal(x[:, 0], y[:, 0])
    with pytest.raises(ValueError):
        stack_examples([torch.zeros(2, 9)])


def test_shadow_uses_pending_prediction_without_modifying_live_learning():
    from scripts.flight_jepa import MotionJEPA
    from scripts.live_motion import Learner
    from scripts.train_flight import expert, ACTIONS

    net = MotionJEPA().eval()

    def make(shadow=None):
        torch.manual_seed(3)
        return Learner(torch.nn.ModuleList([expert(), expert()]), shadow=shadow)

    twin = make()
    runner = make(net)
    for t in range(6):
        row = dict(source="test", t=t, values=[t, 0, 0, 1, 0, 0, 1, 0, 0])
        planned = runner.state().get("shadowNext")
        event = runner.ingest(row, "recorded")
        ref = twin.ingest(row, "recorded")
        if event:
            assert event["shadowJEPA"] == planned and planned in ACTIONS
            assert {k: v for k, v in event.items() if k != "shadowJEPA"} == ref
            assert runner.digest == twin.digest
    assert runner.ingest(dict(row, t=9), "recorded") is None
    assert runner.state().get("shadowNext") is None


def test_shadow_rejects_selection_overlap_and_wrong_recording(tmp_path: Path):
    from hashlib import sha256
    from scripts.flight_jepa import MotionJEPA, load_shadow
    from scripts.recorded_eval import TRAIN, TEST, VALIDATION

    data = {k: sha256(k.encode()).hexdigest() for k in TRAIN + VALIDATION + TEST}
    for k in TEST:
        (tmp_path / (k + ".csv")).write_bytes(k.encode())
    path = tmp_path / "forecast.pt"
    net = MotionJEPA()
    torch.save(dict(model=net.state_dict(), hashes=data, weight=1.0), path)
    assert not load_shadow(path, tmp_path).training
    torch.save(
        dict(model=net.state_dict(), hashes={**data, TRAIN[0]: data[TEST[0]]}, weight=1.0), path
    )
    with pytest.raises(ValueError):
        load_shadow(path, tmp_path)
    torch.save(dict(model=net.state_dict(), hashes=data, weight=1.0), path)
    (tmp_path / (TEST[0] + ".csv")).write_bytes(b"different")
    with pytest.raises(ValueError):
        load_shadow(path, tmp_path)


def test_centered_alignment_is_invariant_to_shared_offsets():
    from scripts.flight_jepa import alignment

    x, y = torch.randn(2, 16, 32)
    torch.testing.assert_close(alignment(x, y, True), alignment(x + 3, y - 5, True))
    assert alignment(x, x, True) < alignment(x, x.roll(2, 0), True)
    assert alignment(x[:1], y[:1], True).isfinite()


def test_external_resampling_only_uses_available_velocity():
    from scripts.flight_jepa import from_velocity

    v = torch.randn(1001, 3)
    first, target = from_velocity(v, 200)
    torch.testing.assert_close(first[:, 0], v[200:-200:200])
    torch.testing.assert_close(target[:, 0], v[400::200])
    v[201:] += 100
    torch.testing.assert_close(from_velocity(v, 200)[0][0], first[0])
    v[3, 0] = float("inf")
    with pytest.raises(ValueError):
        from_velocity(v, 200)
