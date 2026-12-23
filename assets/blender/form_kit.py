"""Smooth lofted forms shared by the street, craft and furniture families."""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import bmesh
from mathutils import Vector

from families.delivery import lathe, smoothed
from minimac_kit import Model, Point, Spec

Look = tuple[str, str]
Row = tuple[float, float, float, float]
Paint = Callable[[int, float], Optional[Look]]
Build = Callable[..., None]


def eased(rows: Sequence[Row], count: int) -> list[Row]:
    run = [0.]
    for a, b in zip(rows, rows[1:]):
        run.append(run[-1] + max(1e-6, math.dist(a, b)))
    slopes: list[list[float]] = []
    for i in range(len(rows)):
        if i in (0, len(rows) - 1):
            j = max(0, i - 1)
            slopes.append([(rows[j + 1][c] - rows[j][c]) / (run[j + 1] - run[j]) for c in range(4)])
            continue
        found = []
        for c in range(4):
            before = (rows[i][c] - rows[i - 1][c]) / (run[i] - run[i - 1])
            after = (rows[i + 1][c] - rows[i][c]) / (run[i + 1] - run[i])
            found.append(0. if before * after <= 0 else 2 * before * after / (before + after))
        slopes.append(found)
    out: list[Row] = []
    for i in range(len(rows) - 1):
        span = run[i + 1] - run[i]
        steps = max(1, round(count * span / run[-1]))
        for k in range(steps):
            t = k / steps
            a, b = rows[i], rows[i + 1]
            value = [(2 * t ** 3 - 3 * t * t + 1) * a[c] + (t ** 3 - 2 * t * t + t) * span * slopes[i][c]
                     + (3 * t * t - 2 * t ** 3) * b[c] + (t ** 3 - t * t) * span * slopes[i + 1][c] for c in range(4)]
            out.append((value[0], value[1], value[2], value[3]))
    return out + [rows[-1]]


def round_square(t: float, power: float) -> tuple[float, float]:
    c, s = math.cos(t), math.sin(t)
    return math.copysign(abs(c) ** (2 / power), c), math.copysign(abs(s) ** (2 / power), s)


def skin(m: Model, rings: Sequence[Sequence[Point]], color: str, part: str, look: Paint | None = None) -> None:
    piece = bmesh.new()
    verts = [[piece.verts.new(p) for p in ring] for ring in rings]
    around = len(rings[0])
    painted: dict[bmesh.types.BMFace, Look] = {}
    for i, (low, high) in enumerate(zip(verts, verts[1:])):
        for k in range(around):
            j = (k + 1) % around
            face = piece.faces.new((low[k], low[j], high[j], high[k]))
            wanted = look(i, math.tau * (k + .5) / around) if look is not None else None
            if wanted is not None:
                painted[face] = wanted
    piece.faces.new(verts[0])
    piece.faces.new(verts[-1])
    start = len(m.bm.faces)
    m.merge(piece, color, part, [], painted)
    smoothed(m, start)


def around_of(m: Model, hero: int, room: int) -> int:
    return 8 if m.far else m.seg(hero, room)


def body_x(m: Model, rows: Sequence[Row], color: str, part: str = "paint", power: float = 3.4, y: float = 0.,
           around: tuple[int, int] = (40, 24), steps: tuple[int, int] = (40, 16)) -> None:
    n = around_of(m, *around)
    sections = list(rows) if m.far else eased(rows, m.seg(*steps))
    rings = []
    for x, low, high, half in sections:
        ring = []
        for k in range(n):
            c, s = round_square(math.tau * k / n, power)
            ring.append((x, y + half * c, (low + high) / 2 + (high - low) / 2 * s))
        rings.append(ring)
    skin(m, rings, color, part)


def tier_z(m: Model, rows: Sequence[Row], color: str, part: str = "paint", power: float = 5., y: float = 0.,
           around: tuple[int, int] = (64, 32), look: Paint | None = None) -> None:
    n = around_of(m, *around)
    rings = []
    for z, back, front, half in rows:
        ring = []
        for k in range(n):
            c, s = round_square(math.tau * k / n, power)
            ring.append(((back + front) / 2 + (front - back) / 2 * c, y + half * s, z))
        rings.append(ring)
    skin(m, rings, color, part, look)


def spun(m: Model, centre: Point, profile: Sequence[tuple[float, float]], color: str, part: str,
         axis: Point = (0., 0., 1.), seg: tuple[int, int] = (32, 16)) -> None:
    points = list(profile)
    if points[0][0] > 0:
        points.insert(0, (0., points[0][1]))
    if points[-1][0] > 0:
        points.append((0., points[-1][1]))
    lathe(m, centre, axis, points, around_of(m, *seg), color, part)


def ball(m: Model, centre: Point, size: Point, color: str, part: str, seg: tuple[int, int] = (24, 12)) -> None:
    n = 6 if m.far else m.seg(*seg)
    bands = max(3, n // 2)
    rings = []
    for i in range(bands + 1):
        a = -math.pi / 2 + math.pi * min(max(i / bands, .02), .98)
        rings.append([(centre[0] + size[0] * math.cos(a) * math.cos(math.tau * k / n),
                       centre[1] + size[1] * math.cos(a) * math.sin(math.tau * k / n),
                       centre[2] + size[2] * math.sin(a) / math.sin(math.pi * .48)) for k in range(n)])
    skin(m, rings, color, part)


def limb(m: Model, points: Sequence[Point], radii: float | Sequence[float], color: str, part: str,
         seg: tuple[int, int] = (14, 8)) -> None:
    line = [Vector(p) for p in points]
    sizes = [radii] * len(line) if isinstance(radii, float) else list(radii)
    n = 4 if m.far else m.seg(*seg)
    ahead = (line[1] - line[0]).normalized()
    side = ahead.orthogonal().normalized()
    rings = []
    for i, p in enumerate(line):
        a, b = line[max(0, i - 1)], line[min(len(line) - 1, i + 1)]
        along = (b - a).normalized()
        side = (side - along * side.dot(along)).normalized()
        other = along.cross(side)
        spots = []
        for k in range(n):
            t = math.tau * k / n
            v = p + side * sizes[i] * math.cos(t) + other * sizes[i] * math.sin(t)
            spots.append((v.x, v.y, v.z))
        rings.append(spots)
    skin(m, rings, color, part)


def arc(centre: Point, radius: float, a0: float, a1: float, count: int, plane: str = "XZ") -> list[Point]:
    out: list[Point] = []
    for i in range(count + 1):
        a = a0 + (a1 - a0) * i / count
        u, v = radius * math.cos(a), radius * math.sin(a)
        out.append({"XZ": (centre[0] + u, centre[1], centre[2] + v), "YZ": (centre[0], centre[1] + u, centre[2] + v),
                    "XY": (centre[0] + u, centre[1] + v, centre[2])}[plane])
    return out


def block(m: Model, a: Point, b: Point, color: str, part: str, bevel: float = 0.) -> None:
    lo = (min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]))
    hi = (max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]))
    m.box(lo, hi, color, part, bevel)


def post(m: Model, x: float, y: float, z0: float, z1: float, radius: float, color: str, part: str = "paint",
         seg: tuple[int, int] = (16, 10)) -> None:
    m.cylinder((x, y, (z0 + z1) / 2), "Z", radius, z1 - z0, color, part, m.seg(*seg))


def leaves(m: Model, centre: Point, size: Point, color: str, seed: int, seg: tuple[int, int] = (20, 10)) -> None:
    n = 6 if m.far else m.seg(*seg)
    bands = max(3, n // 2)
    rings = []
    for i in range(bands + 1):
        a = -math.pi / 2 + math.pi * min(max(i / bands, .04), .96)
        ring = []
        for k in range(n):
            t = math.tau * k / n
            swell = 1. if m.far else 1 + .13 * math.sin(3 * t + seed + i * 1.7) * math.cos(a) + .07 * math.sin(7 * t + 2 * i + seed)
            ring.append((centre[0] + size[0] * swell * math.cos(a) * math.cos(t),
                         centre[1] + size[1] * swell * math.cos(a) * math.sin(t), centre[2] + size[2] * math.sin(a)))
        rings.append(ring)
    skin(m, rings, color, "foliage")


def prop(name: str, family: str, size: Point, build: Build, variant: str = "standard", dirt: float = .02,
         source: dict[str, str | tuple[str, ...]] | None = None) -> Spec:
    return Spec(name, "dressing", "city", size, build, family=family, variant=variant, solid=False, dirt=dirt,
                far_budget=900, source=source)
