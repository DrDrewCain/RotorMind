"""Lay out the ground of a mapped district as named sheets and kerb stones, without Blender itself."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
import math
from typing import NamedTuple, NotRequired, TypedDict

Point = Sequence[float]
Vertex = tuple[float, float, float]
OLD_GROUND = {"Paving": -.055, "Gardens": -.047, "River": -.04}
MAPPED_GROUND = {"Paving": -.024, "Gardens": -.02, "River": -.016}


class Layer(TypedDict):
    name: str
    rgb: str
    level: float
    polygons: Sequence[Sequence[Point]]


class Kerb(TypedDict):
    rgb: str
    base: float
    half: float
    height: float
    lines: Sequence[tuple[float, float, float, float]]


class Streets(TypedDict):
    surfaces: Sequence[Layer]
    kerb: Kerb


class District(TypedDict):
    width: float
    depth: float
    parks: Sequence[Sequence[Point]]
    water: Sequence[Point]
    roads: Sequence[tuple[float, Sequence[Point]]]
    streets: NotRequired[Streets]


class Sheet(NamedTuple):
    name: str
    rgb: str
    height: float
    points: Sequence[Point]


def clipped(points: Sequence[Point], width: float, depth: float) -> list[Point]:
    kept = list(points)
    for axis, limit in ((0, width / 2), (1, depth / 2)):
        for sign in (-1, 1):
            inside: list[Point] = []
            for a, b in zip(kept, kept[1:] + kept[:1]):
                da, db = sign * a[axis] - limit, sign * b[axis] - limit
                if da <= 0:
                    inside.append(a)
                if (da < 0 < db) or (db < 0 < da):
                    inside.append([a[k] + (b[k] - a[k]) * da / (da - db) for k in (0, 1)])
            kept = inside
    return kept


def ground_sheets(district: District) -> Iterator[Sheet]:
    x, z = district["width"] / 2, district["depth"] / 2
    height = MAPPED_GROUND if "streets" in district else OLD_GROUND
    yield Sheet("Paving", "c4c1b2", height["Paving"], [(-x, -z), (x, -z), (x, z), (-x, z)])
    for park in district["parks"]:
        yield Sheet("Gardens", "749959", height["Gardens"], park)
    yield Sheet("River", "30898c", height["River"], district["water"])


def plain_streets(roads: Sequence[tuple[float, Sequence[Point]]]) -> Iterator[Sheet]:
    for w, line in roads:
        for (x, z), (u, v) in zip(line, line[1:]):
            length = math.hypot(u - x, v - z)
            if length < .001:
                continue
            dx, dz = (u - x) / length, (v - z) / length

            def strip(a: float, b: float, r: float) -> list[Point]:
                return [(x + dx * t - dz * s, z + dz * t + dx * s) for t, s in [(a, r), (a, -r), (b, -r), (b, r)]]

            yield Sheet("Curbs", "dfd9cd", -.033, strip(-.12, length + .12, w / 2 + .56))
            yield Sheet("Roads", "424b54", -.02, strip(-.06, length + .06, w / 2))
            if w >= 2.3:
                for i in range(math.ceil(length / 1.72)):
                    yield Sheet("Lane markings", "f3ce76", -.01, strip(i * 1.72, min(length, i * 1.72 + 1), .05))


def district_sheets(district: District) -> Iterator[Sheet]:
    yield from ground_sheets(district)
    if "streets" not in district:
        yield from plain_streets(district["roads"])
        return
    for layer in district["streets"]["surfaces"]:
        for ring in layer["polygons"]:
            yield Sheet(layer["name"], layer["rgb"], layer["level"], ring)


def kerb_stones(kerb: Kerb, foot: float = MAPPED_GROUND["Paving"]) -> tuple[list[Vertex], list[list[int]]]:
    vertices: list[Vertex] = []
    faces: list[list[int]] = []
    half, top = kerb["half"], kerb["base"] + kerb["height"]
    for ax, az, bx, bz in kerb["lines"]:
        length = math.hypot(bx - ax, bz - az)
        if length < 1e-6:
            continue
        nx, nz = -(bz - az) / length * half, (bx - ax) / length * half
        ring = [(ax + nx, az + nz), (bx + nx, bz + nz), (bx - nx, bz - nz), (ax - nx, az - nz)]
        start = len(vertices)
        vertices += [(x, -z, y) for y in (foot, top) for x, z in ring]
        faces += [[start + 4 + k for k in range(4)], *([start + k, start + (k + 1) % 4, start + (k + 1) % 4 + 4, start + k + 4] for k in range(4))]
    return vertices, faces
