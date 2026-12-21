import numpy as np
import pytest
import torch

from scripts import stereo_flight as sf


def test_camera_issue_deadline_and_missing_counterpart():
    now = np.arange(1000, dtype=np.int64) * 5_000_000
    frames = [int(now[200]) + i for i in (-110_000_000, -30_000_000, -29_999_999, 1)]
    matched = sf.image_indices(now, frames, frames[1:], train=False)
    assert matched == {200: frames[1]}
    assert sf.image_indices(now, frames, [frames[2]], train=False) == {}
    assert sf.image_indices(now, frames, [frames[0]], train=True)[200] == frames[0]
    with pytest.raises(ValueError):
        sf.image_indices(now, frames, frames[::-1], train=False)


def test_obstacles_are_projected_along_signed_axes():
    # A surface ahead of the sensor. No measurements behind it.
    xyz = np.array([[1, 0, 0], [2, 0, 0], [8, 0, 0]], dtype=float)
    v = sf.clearance(xyz)
    assert v.shape == (7, sf.CHANNELS)
    assert np.isfinite(v).all()
    assert not v[2:].any()
    assert v[1, 0] > 0 and v[1, 1] > 0
    np.testing.assert_allclose(sf.clearance(-xyz)[2], v[1])
    assert not sf.clearance(xyz[:0]).any()
    with pytest.raises(ValueError):
        sf.clearance(xyz * float('nan'))


def test_no_stereo_lookahead_or_missing_row_filter():
    scene = torch.zeros(7, sf.CHANNELS)
    points = {150: scene - 1, 200: scene + 1, 201: scene + 8, 400: scene + 9}
    a = sf.images_at(torch.tensor([200, 400, 600]), points)
    assert a.shape[0] == 3 and a[0].abs().sum() > 0
    assert not a[2].any()
    assert torch.equal(a[:1], sf.images_at(torch.tensor([200]), {150: scene - 1, 200: scene + 1}))


def test_constant_features_and_heldout_values_do_not_affect_standardization():
    train = torch.ones(8, 7, 4)
    train[:, :, 0] = torch.arange(8.0)[:, None]
    standard = sf.Scale.from_training(train)
    known = standard.apply(train)
    assert torch.isfinite(known).all() and not known[:, :, 1:].any()
    later = torch.randn(9, 7, 4)
    assert torch.equal(known, standard.apply(torch.cat([train, later]))[:8])


def test_motion_cannot_read_next_pose_or_velocity():
    g = torch.Generator().manual_seed(29)
    v = torch.randn(601, 3, generator=g)
    rot = torch.eye(3).repeat(601, 1, 1)
    t = torch.tensor([200, 400])
    a, b = sf.velocity_features(v, t), sf.orientation_features(v, rot, t)
    v[201:] += 5
    rot[201:] *= -1
    c, d = sf.velocity_features(v, t), sf.orientation_features(v, rot, t)
    assert torch.equal(a[0], c[0]) and torch.equal(b[0], d[0])
    assert not torch.equal(a[1], c[1]) and not torch.equal(b[1], d[1])


def test_residual_only_routes_to_active_expert():
    net = sf.Forecast(10)
    x, logits = torch.randn(4, 7, 10), torch.randn(4, 7)
    still = torch.zeros(4, dtype=torch.long)
    y = net(x, logits, still)
    assert y.shape == (4, 7)
    y.sum().backward()
    assert all(v.grad is None for v in net.experts[1].parameters())
    assert any(v.grad is not None for v in net.experts[0].parameters())


def test_no_depth_uses_same_tick_motion_scores():
    from scripts.stereo_trial import use_depth

    fallback = torch.randn(3, 7)
    stereo = torch.randn(3, 7)
    x = torch.zeros(3, 7, 80)
    x[:, :, -sf.CHANNELS:] = 1  # A previous image alone is insufficient.
    x[1, 0, -2 * sf.CHANNELS] = 1
    assert torch.equal(use_depth(x, stereo, fallback), torch.stack([fallback[0], stereo[1], fallback[2]]))


def test_velocity_features_need_no_rotation():
    v, t = torch.randn(402, 3), torch.tensor([200, 400])
    x = sf.velocity_features(v, t)
    assert x.shape == (2, 7, 45) and x.isfinite().all()


def test_camera_import_requires_both_sides_and_matching_reference(tmp_path):
    from zipfile import ZipFile
    from scripts.prepare_stereo import prepare
    cv2 = pytest.importorskip("cv2")
    ref = tmp_path / "euroc"
    ref.mkdir()
    name = sf.TRAIN[0]
    csv = ref / (name + ".csv")
    csv.write_text("t,x\n" + "".join(f"{i * 5_000_000},1\n" for i in range(410)))
    image = cv2.imencode(".png", np.zeros((480, 752), dtype=np.uint8))[1].tobytes()
    path = tmp_path / (name + ".zip")
    with ZipFile(path, "w") as z:
        z.writestr("mav0/state_groundtruth_estimate0/data.csv", csv.read_bytes())
        for i in (0, 1):
            base = f"mav0/cam{i}/"
            z.writestr(base + "sensor.yaml", "calibration")
            z.writestr(base + "data/950000000.png", image)
        z.writestr("mav0/cam0/data/700000000.png", image)
    m = prepare(tmp_path, name, path)
    assert m["unpaired"] == 1
    assert [r[:3] for r in m["frames"]] == [[200, 950000000, 1000000000]]
    csv.write_text("changed")
    with pytest.raises(ValueError, match="reference"):
        prepare(tmp_path, name, path)
