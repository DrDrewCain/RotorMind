"""Validation of photograph grouping and candidate ordering."""

import csv
from pathlib import Path

import pytest
import torch
from torch import nn

from scripts.aerial_replay import measure, selection, verify


def test_selection_ignores_dji_only_names_and_avoids_numbered_repeats(tmp_path):
    path = tmp_path / "attribution.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "title author commons_restrictions license_name width height pageid file_name".split()
        )
        names = ["Aerial " + chr(i // 26 + 97) + chr(i % 26 + 97) for i in range(64)]
        for i, title in enumerate(names + ["DJI", "Aerial aa - 2 of 2", "Aerial aa - 1 of 2"]):
            w.writerow([title, "Author", "", "CC0", 1024, 512, i, f"by/train/commons_{i}.jpg"])
    rows = selection(path)
    assert len(rows) == 64 and all(r["title"].startswith("Aerial ") for r in rows)
    assert len({r["title"].split(" - ")[0] for r in rows}) == 64
    with pytest.raises(ValueError, match="Unexpected aerial"):
        verify(tmp_path, rows)
    for r in rows:
        (tmp_path / Path(r["file_name"]).name).write_bytes(b"duplicate")
    with pytest.raises(ValueError, match="Repeated or modified"):
        verify(tmp_path, rows)


class Fixtures(nn.Module):
    def forward(self, b):
        return {"panorama": b["panorama"].reshape(384, 64)}


def test_all_permutations_match_and_ties_are_wrong():
    data = torch.eye(64).expand(6, 64, 64).clone()
    assert measure(Fixtures(), data)["correct"] == 384
    data[0, 0, 1] = 1
    assert measure(Fixtures(), data)["faces"] == [63, 64, 64, 64, 64, 64]
