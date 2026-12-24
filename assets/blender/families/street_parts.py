"""Flat parts that finish a mapped street: lane separator, bicycle symbol, dropped kerb, apron, drain and manhole cover."""
from __future__ import annotations

import math
from typing import Sequence

import bmesh

from families.delivery import lathe
from form_kit import Build, block, prop, skin, spun, tier_z
from minimac_kit import Model, Point, Spec

FAMILY = "street"
KERBSTONE = "#a3a098"
SLABS = "#b3aea3"
FLAG = "#a8a398"
IRON = "#43474a"
IRON_WORN = "#5b6063"
VOID = "#15181a"
RUBBER = "#23272a"
MARK = "#e6e8e2"
AMBER = "#e2a11f"
TACTILE = "#d7a424"
KERB_HEIGHT = .15
LIP = .025
STONE = .17
LAP = .00015
FLUSH = .004


def facets(m: Model, rings: Sequence[Sequence[Point]], color: str, part: str) -> None:
    piece = bmesh.new()
    verts = [[piece.verts.new(p) for p in ring] for ring in rings]
    for low, high in zip(verts, verts[1:]):
        for k in range(len(low)):
            j = (k + 1) % len(low)
            piece.faces.new((low[k], low[j], high[j], high[k]))
    piece.faces.new(verts[0])
    piece.faces.new(verts[-1])
    m.merge(piece, color, part)


def separator(m: Model, w: float, d: float, h: float) -> None:
    rows = [(0., w / 2, d / 2), (.03, w / 2 - .005, d / 2 - .004), (.075, w / 2 - .09, d / 2 - .035),
            (.095, w / 2 - .13, d / 2 - .048), (.102, w / 2 - .16, d / 2 - .066)]
    tier_z(m, [(z, -x, x, y) for z, x, y in rows], KERBSTONE, "concrete", 12., around=(72, 40))
    for side in (-1., 1.):
        block(m, (side * .4 - .09, -d / 2 + .012, .04), (side * .4 + .09, d / 2 - .012, .062), AMBER, "label", .003)
        spun(m, (side * .62, 0., .096), [(.024, 0.), (.024, .008), (.012, .011)], IRON, "metal", seg=(16, 8))
    spun(m, (0., 0., .1), [(.085, 0.), (.085, .014), (.06, .026), (.05, .05)], RUBBER, "rubber", seg=(28, 16))
    spun(m, (0., 0., .12), [(.036, 0.), (.036, h - .16), (.03, h - .135), (.016, h - .12)], MARK, "plastic", seg=(24, 12))
    for z in (h - .34, h - .22):
        spun(m, (0., 0., z), [(.0385, 0.), (.0385, .075)], AMBER, "label", seg=(24, 12))


def oval(m: Model, x: float, y: float, rx: float, ry: float, band: float, thick: float) -> None:
    n = 14 if m.far else m.seg(64, 36)
    rings = []
    for k in range(n + 1):
        c, s = math.cos(math.tau * k / n), math.sin(math.tau * k / n)
        inner, outer = (x + (rx - band) * c, y + (ry - band) * s), (x + rx * c, y + ry * s)
        rings.append([(*inner, 0.), (*outer, 0.), (*outer, thick), (*inner, thick)])
    skin(m, rings, MARK, "label")


def stroke(m: Model, a: tuple[float, float], b: tuple[float, float], band: float, thick: float) -> None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    nx, ny = -dy / length * band / 2, dx / length * band / 2
    m.prism([(a[0] + nx, a[1] + ny), (a[0] - nx, a[1] - ny), (b[0] - nx, b[1] - ny), (b[0] + nx, b[1] + ny)],
            0., thick, MARK, "label")


def bicycle_symbol(m: Model, w: float, d: float, h: float) -> None:
    base, tall = -d / 2, 1.55
    rear, front, axle = (-.3, base + .36), (.3, base + .36), .36
    for x, y in (rear, front):
        oval(m, x, y, w / 2 - .3, axle, .055, h)
    crank, seat, head = (-.06, base + .4), (-.15, base + 1.05), (.2, base + 1.08)
    bars = ((rear, crank), (rear, seat), (crank, seat), (crank, head), (seat, head), (front, head),
            (seat, (-.18, base + 1.22)), (head, (.17, base + 1.32)), ((.17, base + 1.32), (.33, base + 1.36)))
    for k, (a, b) in enumerate(bars):
        stroke(m, a, b, .055, h - LAP * (k + 2))
    stroke(m, (-.29, base + 1.24), (-.07, base + 1.24), .075, h - LAP)
    top, stem = d / 2, base + tall + .1
    m.prism([(-.055, stem), (.055, stem), (.055, top - .55), (-.055, top - .55)], 0., h, MARK, "label")
    m.prism([(-.24, top - .55), (.24, top - .55), (0., top)], 0., h, MARK, "label")


def kerb_drop(m: Model, side: float, inner: float, outer: float, y0: float, y1: float) -> None:
    round_off = .02
    rings = []
    steps = 1 if m.far else m.seg(10, 5)
    for k in range(steps + 1):
        t = k / steps
        x = side * (inner + (outer - inner) * t)
        top = LIP + (KERB_HEIGHT - LIP) * t
        cut = min(round_off, top * .45)
        rings.append([(x, y0, 0.), (x, y1, 0.), (x, y1, top), (x, y0 + cut, top), (x, y0 + cut * .3, top - cut * .3), (x, y0, top - cut)])
    facets(m, rings, KERBSTONE, "concrete")


def domes(m: Model, x0: float, x1: float, y0: float, y1: float, z: float) -> None:
    if m.far:
        return
    pitch = m.pick(.06, .075)
    across, along = int((x1 - x0) / pitch), int((y1 - y0) / pitch)
    sides = m.seg(12, 5)
    for i in range(across):
        for j in range(along):
            x = (x0 + x1) / 2 + (i - (across - 1) / 2) * pitch
            y = (y0 + y1) / 2 + (j - (along - 1) / 2) * pitch
            m.cylinder((x, y, z + .003), "Z", .0145, .006, TACTILE, "plastic", sides, top=.0085)


def dropped_kerb(m: Model, w: float, d: float, h: float) -> None:
    front, back, half, opening = -d / 2, d / 2, w / 2, .75
    behind = front + STONE
    block(m, (-opening, front, 0.), (opening, behind, LIP), KERBSTONE, "concrete", .008)
    for side in (-1., 1.):
        kerb_drop(m, side, opening + .004, half, front, behind)
        inner, outer = side * opening, side * half
        low = [(inner, behind, 0.), (inner, back, 0.), (inner, back, .012), (inner, behind, LIP)]
        high = [(outer, behind, 0.), (outer, back, 0.), (outer, back, .006), (outer, behind, KERB_HEIGHT - .02)]
        facets(m, [low, high], FLAG, "concrete")
    block(m, (-opening, behind, 0.), (opening, back, .014), SLABS, "concrete", .004)
    y0, y1 = behind + .05, behind + .66
    block(m, (-opening + .03, y0, .012), (opening - .03, y1, .022), TACTILE, "plastic", .003)
    domes(m, -opening + .05, opening - .05, y0 + .02, y1 - .02, .022)


def apron(m: Model, w: float, d: float, h: float) -> None:
    front, back, throat, mouth = -d / 2, d / 2, 2., w / 2 - .5
    behind = front + STONE
    block(m, (-mouth, front, 0.), (mouth, behind, LIP), KERBSTONE, "concrete", .008)
    bays = 4
    for k in range(bays):
        a, b = -1. + 2 * k / bays, -1. + 2 * (k + 1) / bays
        gap = .006
        slab = [(a * mouth + gap, behind + gap), (b * mouth - gap, behind + gap), (b * throat - gap, back), (a * throat + gap, back)]
        m.prism(slab, 0., .018, SLABS, "concrete", "Z", .004)
        for j in range(0 if m.far else m.seg(9, 4)):
            t = (j + 1) / (m.seg(9, 4) + 1)
            x0, x1 = a * (mouth + (throat - mouth) * t) + .06, b * (mouth + (throat - mouth) * t) - .06
            y = behind + (back - behind) * t
            block(m, (x0, y - .006, .017), (x1, y + .006, .0205), FLAG, "concrete")
    for side in (-1., 1.):
        kerb_drop(m, side, mouth + .004, w / 2, front, behind)
        low = [(side * mouth, behind, 0.), (side * throat, back, 0.), (side * throat, back, .018), (side * mouth, behind, LIP)]
        high = [(side * w / 2, behind, 0.), (side * (throat + .3), back, 0.), (side * (throat + .3), back, .006), (side * w / 2, behind, KERB_HEIGHT - .02)]
        facets(m, [low, high], FLAG, "concrete")


def drain(m: Model, w: float, d: float, h: float) -> None:
    front, back = -d / 2, d / 2
    behind = back - STONE - .01
    block(m, (-w / 2 + .1, front, 0.), (w / 2 - .1, behind, .001), VOID, "metal")
    rail, top = .035, FLUSH
    x0, x1 = -w / 2 + .1, w / 2 - .1
    for lo, hi in (((x0, front, 0.), (x1, front + rail, top)), ((x0, behind - rail, 0.), (x1, behind, top)),
                   ((x0, front + rail, 0.), (x0 + rail, behind - rail, top)), ((x1 - rail, front + rail, 0.), (x1, behind - rail, top))):
        block(m, lo, hi, IRON, "metal", .0015)
    count = 9
    for k in range(count):
        x = x0 + rail + (x1 - x0 - 2 * rail) * (k + .5) / count
        block(m, (x - .013, front + rail, .0005), (x + .013, behind - rail, top - .0005), IRON_WORN, "metal", .0015)
    middle = (front + behind) / 2
    block(m, (x0 + rail, middle - .012, .0005), (x1 - rail, middle + .012, top - .001), IRON_WORN, "metal", .001)
    head = .1
    for side in (-1., 1.):
        block(m, (side * (w / 2 - head), behind, 0.), (side * w / 2, back, h), KERBSTONE, "concrete", .012)
    block(m, (-w / 2 + head, behind + .05, 0.), (w / 2 - head, back, h - .045), VOID, "metal")
    block(m, (-w / 2 + head, behind, h - .05), (w / 2 - head, back, h), KERBSTONE, "concrete", .012)
    m.rod((-w / 2 + head, behind + .025, .06), (w / 2 - head, behind + .025, .06), .008, IRON, "metal", m.seg(10, 6))


def manhole(m: Model, w: float, d: float, h: float) -> None:
    n = 20 if m.far else m.seg(72, 40)
    plate = h - .002
    up = (0., 0., 1.)
    lathe(m, (0., 0., 0.), up, [(.336, 0.), (w / 2, 0.), (w / 2 - .004, h - .001), (.336, h - .001)], n, IRON, "metal", loop=True)
    spun(m, (0., 0., 0.), [(.337, 0.), (.337, .0005)], VOID, "metal", seg=(72, 40))
    spun(m, (0., 0., 0.), [(.327, 0.), (.327, plate)], IRON, "metal", seg=(72, 40))
    for radius in (.29, .19, .09):
        lathe(m, (0., 0., 0.), up, [(radius - .012, plate - .001), (radius + .012, plate - .001), (radius + .01, h), (radius - .01, h)], n, IRON_WORN, "metal", loop=True)
    if m.far:
        return
    for r0, r1, ribs, shift in ((.2, .278, 24, 0.), (.102, .178, 16, .5), (.02, .078, 8, 0.)):
        for k in range(ribs):
            if ribs == 24 and k % 12 == 0:
                continue
            a = math.tau * (k + shift) / ribs
            half = .0075
            c, s = math.cos(a), math.sin(a)
            points = [(r * c - e * s, r * s + e * c) for r, e in ((r0, -half), (r1, -half), (r1, half), (r0, half))]
            m.prism(points, plate - .001, h - .0003, IRON_WORN, "metal", "Z", .001 if m.hero else 0.)
    for side in (-1., 1.):
        block(m, (side * .24 - .022, -.012, plate - .001), (side * .24 + .022, .012, plate + .0004), VOID, "metal")


def item(name: str, size: tuple[float, float, float], build: Build, variant: str) -> Spec:
    return prop(name, FAMILY, size, build, variant, dirt=0.)


SPECS = (
    item("street_lane_separator", (1.8, .24, .95), separator, "part"),
    item("street_bicycle_symbol", (1.12, 2.8, .004), bicycle_symbol, "marking"),
    item("street_dropped_kerb", (2.7, 1.07, .15), dropped_kerb, "part"),
    item("street_driveway_apron", (6., 1.4, .15), apron, "part"),
    item("street_kerb_drain", (.9, .62, .15), drain, "part"),
    item("street_manhole_cover", (.8, .8, FLUSH), manhole, "part"),
)
