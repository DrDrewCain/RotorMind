from __future__ import annotations
import pytest
import torch
from scripts.panorama_plane import plane_scores, refine_scores


def test_visible_faces_only_and_arbitrary_candidate_order():
    rng = torch.Generator().manual_seed(932)
    rgb = torch.randint(240, (5, 6, 64, 64, 3), generator=rng, dtype=torch.uint8)
    z = plane_scores(rgb)
    assert z.shape == (6, 5, 5)
    assert torch.isfinite(z).all() and z[4].count_nonzero() == 0
    assert z[5].std() > 0
    order = torch.tensor([3, 0, 4, 1, 2])
    for i in (0, 5):
        other = rgb.clone()
        other[:, i] = rgb[order, i]
        torch.testing.assert_close(plane_scores(other)[i], z[i, :, order], rtol=1e-4, atol=1e-4)
        other[:, i] = rgb[0, i].clone()
        duplicated = plane_scores(other)[i]
        torch.testing.assert_close(
            duplicated, z[i, :, 0:1].expand_as(duplicated), rtol=1e-4, atol=1e-4
        )


def test_flat_texture_has_no_preference_and_gradients_reach_the_matcher():
    rgb = torch.full((4, 6, 64, 64, 3), 118, dtype=torch.uint8)
    assert not plane_scores(rgb).count_nonzero()
    z = torch.randn((6, 4, 4), requires_grad=True)
    scores = refine_scores(z, torch.zeros_like(z))
    torch.testing.assert_close(scores[4], z[4], rtol=0, atol=0)
    scores[:, 0, 0].sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        plane_scores(rgb.float())
    with pytest.raises(ValueError):
        plane_scores(rgb[:, :, :32])
    with pytest.raises(ValueError):
        refine_scores(z, torch.full_like(z, torch.nan))


def test_extra_photos_cannot_reuse_a_primary_location_or_pixels(tmp_path):
    from hashlib import sha256
    import json
    from scripts.photo_audit import check_sources
    from pathlib import Path

    def make(folder: Path, count: int, start: int):
        folder.mkdir()
        rows = []
        for i in range(start, start + count):
            data = str(i).encode()
            (folder / f"{i}.jpg").write_bytes(data)
            rows.append(
                dict(
                    name=str(i),
                    coords=[0.0, i * 0.05],
                    sha256=sha256(data).hexdigest(),
                    date_taken="2020-05-02",
                    authors=["Photographer"],
                )
            )
        (folder / "manifest.json").write_text(json.dumps(rows))
        return rows

    first = tmp_path / "first"
    other = tmp_path / "other"
    make(first, 128, 0)
    rows = make(other, 64, 128)
    with pytest.raises(ValueError):
        check_sources(other, {})
    known = check_sources(first, {})
    assert len(check_sources(other, {}, previous=known)) == 64
    old = rows[0]["coords"]
    rows[0]["coords"] = known[1]["coords"]
    (other / "manifest.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        check_sources(other, {}, previous=known)
    rows[0]["coords"] = old
    rows[0]["sha256"] = known[1]["sha256"]
    (other / "128.jpg").write_bytes(b"1")
    (other / "manifest.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        check_sources(other, {}, previous=known)


def test_adaptation_refuses_unseen_training_photos(tmp_path, monkeypatch):
    from scripts import photo_audit

    monkeypatch.setattr(
        photo_audit, "photos", lambda _: (torch.zeros(64), {"camera.jpg": "changed"})
    )
    with pytest.raises(ValueError, match="training"):
        photo_audit.verified_training(tmp_path, {"camera.jpg": "original"})


def test_comparison_rejects_partial_banks_and_order_shortcuts():
    from scripts.panorama_comparison import compare

    class Matcher(torch.nn.Module):
        def forward(self, batch):
            return {"panorama": batch["panorama"][..., 0].reshape(384, 64)}

    class Shortcut(torch.nn.Module):
        def forward(self, batch):
            return {"panorama": torch.eye(64).repeat(6, 1)}

    b = torch.eye(64)[None, :, :, None].expand(6, 64, 64, 117)
    with pytest.raises(ValueError, match="six"):
        compare(Matcher(), [b] * 5)
    with pytest.raises(ValueError, match="order"):
        compare(Shortcut(), [b] * 6)
    result = compare(Matcher(), [b] * 6)
    assert result["candidate"]["panorama"] == (2304, 2304)
    assert result["legacy"] == result["candidate"]
