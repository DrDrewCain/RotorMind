from __future__ import annotations

from pathlib import Path
import sys

import pytest

BLENDER = Path(__file__).resolve().parents[2] / "assets" / "blender"
sys.path.insert(0, str(BLENDER))

from district_layers import clipped, district_sheets, kerb_stones

LAND = {"width": 40., "depth": 20., "parks": [[[0, 0], [4, 0], [4, 4], [0, 4]]], "water": [[-9, -30], [9, -30], [9, -8], [-9, -8]],
        "roads": [[3.6, [[-30, 0], [30, 0]]]]}
STREETS = {"surfaces": [{"name": "Driveways", "rgb": "a6a39b", "level": -.008, "polygons": [[[0, 0], [1, 0], [1, 1], [0, 1]]]},
                        {"name": "Streets", "rgb": "4b5056", "level": -.007, "polygons": [[[-30, -1], [30, -1], [30, 1], [-30, 1]]]}],
           "kerb": {"rgb": "9d9b95", "base": -.007, "half": .02, "height": .035, "lines": [[0, 5, 10, 5], [3, 0, 3, 8], [1, 1, 1, 1]]}, "parts": []}


def cross(a: tuple, b: tuple) -> tuple:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def test_a_sheet_is_cut_at_the_edge_of_the_scene() -> None:
    ring = clipped(STREETS["surfaces"][1]["polygons"][0], LAND["width"], LAND["depth"])
    assert sorted({(round(x, 6), round(z, 6)) for x, z in ring}) == [(-20, -1), (-20, 1), (20, -1), (20, 1)]
    assert clipped([[50, 0], [60, 0], [60, 5]], LAND["width"], LAND["depth"]) == []


def test_mapped_streets_replace_the_old_strips_and_lie_over_the_land() -> None:
    sheets = list(district_sheets({**LAND, "streets": STREETS}))
    assert [s.name for s in sheets] == ["Paving", "Gardens", "River", "Driveways", "Streets"]
    heights = [s.height for s in sheets]
    assert heights == sorted(heights) and min(b - a for a, b in zip(heights, heights[1:])) >= .00099


def test_a_district_without_mapped_streets_is_drawn_as_before() -> None:
    names = [s.name for s in district_sheets(LAND)]
    assert names[:5] == ["Paving", "Gardens", "River", "Curbs", "Roads"]
    assert names.count("Lane markings") == 35
    assert {s.name: s.height for s in district_sheets(LAND)} == {"Paving": -.055, "Gardens": -.047, "River": -.04, "Curbs": -.033, "Roads": -.02, "Lane markings": -.01}


def test_kerb_stones_face_outward() -> None:
    vertices, faces = kerb_stones(STREETS["kerb"])
    assert (len(vertices), len(faces)) == (16, 10)
    assert max(v[2] for v in vertices) == pytest.approx(.028)
    for box in range(2):
        own = vertices[box * 8:box * 8 + 8]
        centre = [sum(v[k] for v in own) / 8 for k in range(3)]
        for face in faces[box * 5:box * 5 + 5]:
            a, b, c = (vertices[i] for i in face[:3])
            normal = cross(tuple(q - p for p, q in zip(a, b)), tuple(q - p for p, q in zip(b, c)))
            assert sum(n * (p - m) for n, p, m in zip(normal, a, centre)) > 0
