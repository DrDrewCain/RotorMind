"""Playground, park and waterfront models."""
from __future__ import annotations

import math
from typing import Sequence

from families.delivery import lathe
from form_kit import Build, Row, ball, block, body_x, eased, limb, post, prop, skin, spun
from minimac_kit import Model, Point, Spec

IRON = "#2b3236"
STEEL = "#a3adb1"
OAK = "#a0714a"
PINE = "#c29a68"
CREAM = "#e4dfcf"
RED = "#c0392d"
BLUE = "#2c62a0"
YELLOW = "#e6ad2d"
GREEN = "#3f7d4c"
ORANGE = "#d56f22"
NAVY = "#22395a"
GLASS = "#2a4152"
SLATE = "#5b646a"
CANVAS = "#ece7d8"
FAMILY = "leisure"


def tube(m: Model, points: Sequence[Point], r: float, color: str, part: str = "paint") -> None:
    limb(m, points, r, color, part, (10, 6))


def play_tower(m: Model, w: float, d: float, h: float) -> None:
    for x in (-1.5, -.3):
        for y in (-.6, .6):
            post(m, x, y, 0., 2.5, .055, OAK, "wood", (12, 6))
    block(m, (-1.58, -.68, 1.3), (-.22, .68, 1.38), PINE, "wood")
    for y in (-.62, .6):
        for k in range(3 if m.far else 6):
            pitch = 1.2 / (3 if m.far else 6)
            block(m, (-1.5 + k * pitch, y, 1.38), (-1.5 + (k + .8) * pitch, y + .03, 1.98), (BLUE, YELLOW)[k % 2], "plastic")
    for side in (-1., 1.):
        skin(m, [[(-1.75, side * .85, 2.35), (-.05, side * .85, 2.35), (-.05, 0., 3.05), (-1.75, 0., 3.05)],
                 [(-1.75, side * .85, 2.42), (-.05, side * .85, 2.42), (-.05, 0., 3.13), (-1.75, 0., 3.13)]], RED, "plastic")
    curve = [(-.24, 1.38), (.15, 1.3), (1.3, .5), (1.75, .28), (2.15, .24)]
    skin(m, [[(x, -.27, z + .02), (x, .27, z + .02), (x, .27, z - .02), (x, -.27, z - .02)] for x, z in curve], YELLOW, "plastic")
    for y in (-.29, .29):
        skin(m, [[(x, y - .02, z + .2), (x, y + .02, z + .2), (x, y + .02, z - .03), (x, y - .02, z - .03)] for x, z in curve], YELLOW, "plastic")
    tube(m, [(1.75, 0., .26), (1.75, 0., 0.)], .04, IRON, "metal")
    for y in (-.3, .3):
        tube(m, [(-2.1, y, 0.), (-1.56, y, 1.38), (-1.56, y, 2.)], .025, GREEN)
    for k in range(5):
        t = (k + .7) / 5.4
        tube(m, [(-2.1 + .54 * t, -.3, 1.38 * t), (-2.1 + .54 * t, .3, 1.38 * t)], .02, GREEN)
    m.cylinder((-.9, -.645, 1.68), "Y", .16, .06, RED, "plastic", 8 if m.far else m.seg(20, 12))


def swings(m: Model, w: float, d: float, h: float) -> None:
    for side in (-1., 1.):
        for y in (-.9, .9):
            tube(m, [(side * 1.9, y, 0.), (side * 1.7, 0., 2.3)], .045, BLUE)
        tube(m, [(side * 1.82, -.52, 1.), (side * 1.82, .52, 1.)], .03, BLUE)
    tube(m, [(-1.8, 0., 2.32), (1.8, 0., 2.32)], .055, RED)
    for x, lean in ((-.8, .35), (.8, -.2)):
        for u in (-.22, .22):
            tube(m, [(x + u, 0., 2.3), (x + u, lean, .5 + lean * lean * .5)], .009, IRON, "metal")
        z = .5 + lean * lean * .5
        block(m, (x - .26, lean - .1, z - .03), (x + .26, lean + .1, z + .02), IRON, "rubber", .012)
    skin(m, [[(-2.05, -1.4, 0.), (2.05, -1.4, 0.), (2.05, 1.4, 0.), (-2.05, 1.4, 0.)], [(-2., -1.35, .03), (2., -1.35, .03), (2., 1.35, .03), (-2., 1.35, .03)]], "#7a4b3a", "rubber")


def climbing_dome(m: Model, w: float, d: float, h: float) -> None:
    around, colors = 8, (RED, YELLOW, BLUE)
    at = lambda i, k: (1.5 * math.cos(i * math.pi / 7) * math.cos(math.tau * (k + .5 * (i % 2)) / around),
                       1.5 * math.cos(i * math.pi / 7) * math.sin(math.tau * (k + .5 * (i % 2)) / around), 1.5 * math.sin(i * math.pi / 7) + .02)
    for i in range(3):
        for k in range(around):
            if i:
                limb(m, [at(i, k), at(i, k + 1)], .024, colors[i % 3], "paint", (6, 4))
            step = 0 if i % 2 == 0 else 1
            limb(m, [at(i, k), at(i + 1, k)], .024, colors[(i + 1) % 3], "paint", (6, 4))
            limb(m, [at(i, k), at(i + 1, k - 1 + step * 2)], .024, colors[(i + 2) % 3], "paint", (6, 4))
            if not m.far:
                ball(m, at(i, k), (.045, .045, .045), STEEL, "metal", (8, 5))
    for k in range(around):
        limb(m, [at(3, k), at(3, k + 1)], .024, RED, "paint", (6, 4))


def roundabout(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., .1), [(1.1, 0.), (1.2, .03), (1.2, .1), (1.1, .12)], RED, "paint", seg=(44, 28))
    for k in range(6):
        a0, a1 = math.tau * k / 6, math.tau * (k + 1) / 6
        steps = 2 if m.far else 5
        wedge = [(.12 * math.cos((a0 + a1) / 2), .12 * math.sin((a0 + a1) / 2))]
        wedge += [(1.08 * math.cos(a0 + (a1 - a0) * i / steps), 1.08 * math.sin(a0 + (a1 - a0) * i / steps)) for i in range(steps + 1)]
        m.prism(wedge, .21, .235, YELLOW if k % 2 else BLUE, "rubber")
    post(m, 0., 0., 0., .95, .09, STEEL, "metal")
    ball(m, (0., 0., .96), (.12, .12, .08), RED, "plastic", (16, 10))
    for k in range(6):
        a = math.tau * k / 6
        c, s = math.cos(a), math.sin(a)
        tube(m, [(.08 * c, .08 * s, .85), (.7 * c, .7 * s, .95), (1.04 * c, 1.04 * s, .85), (1.08 * c, 1.08 * s, .22)], .022, STEEL, "metal")


def seesaw(m: Model, w: float, d: float, h: float) -> None:
    tilt = .16
    at = lambda u, v, up: (u * math.cos(tilt) - up * math.sin(tilt), v, .55 + u * math.sin(tilt) + up * math.cos(tilt))
    for y in (-.22, .22):
        tube(m, [(-.32, y, 0.), (0., y, .56), (.32, y, 0.)], .035, BLUE)
    m.cylinder((0., 0., .55), "Y", .05, .56, IRON, "metal", m.seg(14, 8))
    ring = lambda u: [at(u, -.11, .02), at(u, .11, .02), at(u, .11, .1), at(u, -.11, .1)]
    skin(m, [ring(-1.75), ring(1.75)], RED, "paint")
    for side in (-1., 1.):
        seat = lambda u: [at(u, -.17, .1), at(u, .17, .1), at(u, .17, .15), at(u, -.17, .15)]
        skin(m, [seat(side * 1.72), seat(side * 1.35)], YELLOW, "plastic")
        tube(m, [at(side * 1.18, -.2, .1), at(side * 1.16, -.2, .42), at(side * 1.16, .2, .42), at(side * 1.18, .2, .1)], .018, IRON, "metal")
        m.cylinder(at(side * 1.6, 0., -.04), "Y", .1, .14, IRON, "rubber", 6 if m.far else m.seg(18, 12))


def gazebo(m: Model, w: float, d: float, h: float) -> None:
    n = 8
    ring = lambda r, z: [(r * math.cos(math.tau * (k + .5) / n), r * math.sin(math.tau * (k + .5) / n), z) for k in range(n)]
    skin(m, [ring(2.3, 0.), ring(2.3, .18)], "#b7b2a5", "masonry")
    skin(m, [ring(2.1, .18), ring(2.1, .32)], PINE, "wood")
    for k in range(n):
        a = math.tau * (k + .5) / n
        c, s = math.cos(a), math.sin(a)
        post(m, 1.92 * c, 1.92 * s, .3, 2.6, .06, CREAM, "wood", (12, 6))
        b = a + math.tau / n
        p, q = (1.92 * c, 1.92 * s), (1.92 * math.cos(b), 1.92 * math.sin(b))
        limb(m, [(*p, 2.5), (*q, 2.5)], .05, CREAM, "wood", (6, 4))
        if k in (5, 6):
            continue
        for z in (.55, 1.1):
            limb(m, [(*p, z), (*q, z)], .032, CREAM, "wood", (6, 4))
        for j in range(1, 2 if m.far else 6):
            t = j / (2 if m.far else 6)
            x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
            limb(m, [(x, y, .55), (x, y, 1.1)], .016, CREAM, "wood", (4, 4))
    skin(m, [ring(2.45, 2.55), ring(2.45, 2.62), ring(1.3, 3.25), ring(.45, 3.75), ring(.4, 3.76)], GREEN, "metal")
    skin(m, [ring(.36, 3.75), ring(.36, 4.)], CREAM, "wood")
    skin(m, [ring(.52, 4.), ring(.05, 4.35)], GREEN, "metal")
    ball(m, (0., 0., 4.42), (.08, .08, .1), YELLOW, "metal", (14, 8))


def picnic_table(m: Model, w: float, d: float, h: float) -> None:
    for k in range(5):
        block(m, (-.95, -.37 + k * .15, .72), (.95, -.23 + k * .15, .76), OAK, "wood", .006)
    for side in (-1., 1.):
        for k in range(2):
            y = side * (.62 + .15 * k)
            block(m, (-.95, y - .068, .43), (.95, y + .068, .47), OAK, "wood", .006)
        x = side * .68
        for u in (-1., 1.):
            limb(m, [(x, u * .24, .72), (x, u * .68, 0.)], .042, "#83593a", "wood", (6, 4))
        block(m, (x - .035, -.8, .37), (x + .035, .8, .43), "#83593a", "wood")
        block(m, (x - .035, -.37, .66), (x + .035, .37, .72), "#83593a", "wood")


def table_tennis(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.37, -.76, .71), (1.37, .76, .76), "#2d6e8a", "concrete", .008)
    for x0, x1, y0, y1 in ((-1.37, 1.37, -.76, -.735), (-1.37, 1.37, .735, .76), (-1.37, -1.345, -.76, .76), (1.345, 1.37, -.76, .76), (-1.37, 1.37, -.006, .006)):
        block(m, (x0, y0, .758), (x1, y1, .763), CREAM, "paint")
    block(m, (-.012, -.84, .76), (.012, .84, .91), STEEL, "metal")
    for x in (-.85, .85):
        m.prism([(-.5, 0.), (.5, 0.), (.36, .71), (-.36, .71)], x - .09, x + .09, "#a5a49d", "concrete", "X", .015)
    ball(m, (.4, .2, .785), (.02, .02, .02), CREAM, "plastic", (10, 6))
    m.cylinder((-.7, -.3, .77), "Z", .08, .012, RED, "rubber", 8 if m.far else m.seg(18, 12))
    limb(m, [(-.64, -.3, .77), (-.52, -.3, .77)], .014, OAK, "wood", (6, 4))


def footbridge(m: Model, w: float, d: float, h: float) -> None:
    count = 8 if m.far else 20
    at = lambda t: (-3.6 + 7.2 * t, .2 + .85 * math.sin(math.pi * t))
    for k in range(count):
        (x0, z0), (x1, z1) = at((k + .04) / count), at((k + .96) / count)
        skin(m, [[(x0, -.85, z0), (x1, -.85, z1), (x1, -.85, z1 + .06), (x0, -.85, z0 + .06)], [(x0, .85, z0), (x1, .85, z1), (x1, .85, z1 + .06), (x0, .85, z0 + .06)]], PINE, "wood")
    steps = 8 if m.far else 16
    for y in (-.8, .8):
        skin(m, [[(x, y - .06, z - .2), (x, y + .06, z - .2), (x, y + .06, z), (x, y - .06, z)] for x, z in (at(k / steps) for k in range(steps + 1))], RED, "wood")
        for up, r in ((1.0, .045), (.55, .025)):
            limb(m, [(x, y, z + up) for x, z in (at(k / steps) for k in range(steps + 1))], r, RED, "wood", (8, 5))
        for k in range(7):
            x, z = at(k / 6)
            post(m, x, y, z, z + 1.02, .045, RED, "wood", (10, 5))
    for side in (-1., 1.):
        block(m, (side * 3.35, -1., 0.), (side * 3.85, 1., .16), "#a5a49d", "masonry", .02)


def hull(m: Model, rows: Sequence[tuple[float, float, float, float]], color: str, deck: str | None, part: str = "paint", keel: float = .35) -> None:
    sections: Sequence[Row] = list(rows) if m.far else eased(rows, m.seg(30, 14))
    rings = [[(x, -half, top), (x, -half * .96, low + (top - low) * .45), (x, -half * keel, low), (x, half * keel, low), (x, half * .96, low + (top - low) * .45), (x, half, top)]
             for x, low, top, half in sections]
    skin(m, rings, color, part)
    if deck is not None:
        skin(m, [[(x, -half * .93, top - .01), (x, half * .93, top - .01), (x, half * .93, top + .015), (x, -half * .93, top + .015)] for x, _, top, half in sections], deck, "wood")


def rowing_boat(m: Model, w: float, d: float, h: float) -> None:
    rows = [(-1.75, -.02, .42, .42), (-1.2, -.12, .36, .58), (0., -.15, .34, .64), (1.1, -.1, .4, .5), (1.75, .05, .5, .2), (2.0, .25, .56, .04)]
    sections: Sequence[Row] = rows if m.far else eased(rows, m.seg(26, 12))
    outer = [[(x, -half, top), (x, -half * .9, low + (top - low) * .4), (x, -half * .3, low), (x, half * .3, low), (x, half * .9, low + (top - low) * .4), (x, half, top),
              (x, half * .88, top), (x, half * .76, max(low + (top - low) * .5, .1)), (x, half * .2, max(low + .06, .06)), (x, -half * .2, max(low + .06, .06)), (x, -half * .76, max(low + (top - low) * .5, .1)), (x, -half * .88, top)]
             for x, low, top, half in sections]
    skin(m, outer, OAK, "wood")
    for side in (-1., 1.):
        limb(m, [(x, side * half, top + .005) for x, _, top, half in sections], .026, CREAM, "wood", (8, 5))
    stern = [(-.41, .41), (-.37, .16), (-.12, -.01), (.12, -.01), (.37, .16), (.41, .41)]
    skin(m, [[(-1.76, y, z) for y, z in stern], [(-1.7, y, z) for y, z in stern]], OAK, "wood")
    for x, half in ((-1.15, .5), (-.15, .56), (.85, .47)):
        block(m, (x - .12, -half, .2), (x + .12, half, .235), PINE, "wood", .005)
    for side in (-1., 1.):
        limb(m, [(-.95, side * .14, .3), (.4, side * .3, .4)], .022, PINE, "wood", (8, 5))
        block(m, (.38, side * .24, .385), (.95, side * .4, .41), PINE, "wood", .005)


def yacht(m: Model, w: float, d: float, h: float) -> None:
    hull(m, [(-3.6, .1, .85, .78), (-2., -.2, .8, 1.15), (0., -.3, .84, 1.25), (2., -.2, .95, .85), (3.3, .2, 1.08, .3), (3.85, .75, 1.14, .04)], CREAM, PINE)
    hull(m, [(-3.61, .42, .56, .8), (-2., .4, .54, 1.18), (0., .4, .55, 1.27), (2., .46, .62, .88), (3.3, .55, .72, .3)], NAVY, None, keel=.95)
    body_x(m, [(-.9, .8, 1.18, .6), (-.7, .8, 1.36, .72), (.8, .84, 1.34, .62), (1.7, .9, 1.02, .3)], CREAM, power=4., around=(28, 16), steps=(16, 8))
    for side in (-1., 1.):
        block(m, (-.5, side * .66, 1.08), (.7, side * .715, 1.24), GLASS, "glass", .02)
    block(m, (-2.9, -.55, .78), (-1., .55, .84), "#8a6446", "wood")
    limb(m, [(-2.6, 0., .8), (-2.6, 0., 1.5)], .03, STEEL, "metal")
    lathe(m, (-2.62, 0., 1.5), (-1., 0., .15), [(.36, -.012), (.385, -.012), (.385, .012), (.36, .012)], 8 if m.far else m.seg(26, 16), STEEL, "metal", loop=True)
    m.cylinder((.55, 0., 5.3), "Z", .07, 8.2, STEEL, "metal", 6 if m.far else m.seg(16, 10), top=.04)
    limb(m, [(.5, 0., 1.95), (-2.9, 0., 2.0)], .05, STEEL, "metal")
    sail(m, [(.46, 9.1), (.44, 2.1), (-2.75, 2.15)], .28)
    sail(m, [(3.55, 1.35), (.72, 8.3), (.9, 1.6)], -.24)
    for a, b in (((3.75, 0., 1.12), (.55, 0., 8.9)), ((-3.5, 0., .9), (.55, 0., 9.3)), ((.4, 1.2, .9), (.55, 0., 7.6)), ((.4, -1.2, .9), (.55, 0., 7.6))):
        limb(m, [a, b], .012, IRON, "metal", (4, 4))


def sail(m: Model, corners: Sequence[tuple[float, float]], belly: float) -> None:
    (ax, az), (bx, bz), (cx, cz) = corners
    steps = 4 if m.far else m.seg(12, 7)
    rows = []
    for i in range(steps + 1):
        t = min(.97, i / steps)
        lx, lz = bx + (ax - bx) * t, bz + (az - bz) * t
        rx, rz = cx + (ax - cx) * t, cz + (az - cz) * t
        line = [(lx + (rx - lx) * u, belly * math.sin(math.pi * u) * (1 - t * .8), lz + (rz - lz) * u) for u in (0., .33, .67, 1.)]
        rows.append(line + [(x, y - .015, z) for x, y, z in reversed(line)])
    skin(m, rows, CANVAS, "fabric")


def canal_boat(m: Model, w: float, d: float, h: float) -> None:
    hull(m, [(-6.9, .1, .72, .5), (-6.3, -.25, .7, .95), (-3., -.3, .66, 1.03), (4.6, -.3, .68, 1.03), (6.2, -.2, .84, .72), (7., .15, 1.0, .08)], "#28323a", None)
    hull(m, [(-6.85, .5, .62, .6), (-6.3, .48, .6, .97), (-3., .46, .58, 1.045), (4.6, .47, .59, 1.045), (6.2, .58, .7, .76)], RED, None, keel=.95)
    block(m, (-6.4, -.8, .62), (5.3, .8, .7), PINE, "wood")
    m.prism([(-.86, .68), (.86, .68), (.78, 1.72), (.4, 1.83), (-.4, 1.83), (-.78, 1.72)], -5., 4.2, GREEN, "paint", "X", .02)
    m.prism([(-.8, 1.71), (.8, 1.71), (.42, 1.86), (-.42, 1.86)], -5.1, 4.3, CREAM, "paint", "X")
    for side in (-1., 1.):
        ring = lambda lift: [(x, side * (.875 - .078 * (z - .68) + lift), z) for x, z in ((-4.7, .84), (3.9, .84), (3.9, 1.58), (-4.7, 1.58))]
        skin(m, [ring(-.01), ring(.004)], RED, "paint")
        for k in range(5):
            x = -4.1 + k * 1.75
            frame = lambda lift, g: [(x + u, side * (.875 - .078 * (z - .68) + lift), z) for u, z in ((-.36 - g, 1.02 - g), (.36 + g, 1.02 - g), (.36 + g, 1.46 + g), (-.36 - g, 1.46 + g))]
            skin(m, [frame(0., .045), frame(.014, .045)], YELLOW, "metal")
            skin(m, [frame(.01, 0.), frame(.022, 0.)], GLASS, "glass")
    for x in (-3.2, 1.6):
        spun(m, (x, 0., 1.84), [(.1, 0.), (.1, .1), (.17, .12), (.13, .2)], YELLOW, "metal", seg=(18, 10))
    post(m, 3.3, .35, 1.8, 2.4, .07, IRON, "metal")
    for k in range(3):
        block(m, (-1.4 + k * .75, -.3, 1.86), (-.85 + k * .75, .0, 2.02), RED if k % 2 else BLUE, "paint", .01)
        ball(m, (-1.12 + k * .75, -.15, 2.12), (.26, .15, .14), GREEN, "foliage", (12, 7))
    limb(m, [(-6.7, 0., .65), (-6.55, 0., 1.35), (-5.6, 0., 1.42)], .035, RED, "metal")


def motor_launch(m: Model, w: float, d: float, h: float) -> None:
    hull(m, [(-2.5, -.05, .7, .92), (-1.2, -.22, .7, 1.03), (.6, -.24, .76, 1.0), (1.8, -.05, .88, .62), (2.6, .3, .98, .2), (2.85, .6, 1.02, .03)], BLUE, None)
    skin(m, [[(x, -half, top), (x, half, top), (x, half, top + .06), (x, -half, top + .06)] for x, top, half in ((-2.5, .68, .94), (-1.2, .69, 1.05), (.6, .75, 1.02), (1.8, .87, .64), (2.6, .97, .22), (2.86, 1.01, .04))], CREAM, "paint")
    body_x(m, [(.1, .76, 1.05, .72), (.5, .76, 1.14, .7), (1.5, .84, 1.06, .45), (2., .92, .98, .2)], CREAM, power=4., around=(24, 14), steps=(14, 7))
    skin(m, [[(.34, -.72, 1.1), (.34, .72, 1.1), (.37, .72, 1.1), (.37, -.72, 1.1)], [(-.05, -.6, 1.6), (-.05, .6, 1.6), (-.02, .6, 1.6), (-.02, -.6, 1.6)]], GLASS, "glass")
    block(m, (-1.9, -.7, .73), (-.2, .7, .77), PINE, "wood")
    for y in (-.36, .36):
        block(m, (-.75, y - .24, .77), (-.3, y + .24, 1.0), CREAM, "fabric", .04)
        block(m, (-.85, y - .24, .85), (-.7, y + .24, 1.38), CREAM, "fabric", .04)
    block(m, (-2.1, -.75, .77), (-1.65, .75, 1.05), CREAM, "fabric", .05)
    lathe(m, (-.0, .36, 1.12), (-1., 0., .4), [(.15, -.012), (.17, -.012), (.17, .012), (.15, .012)], 6 if m.far else m.seg(22, 14), IRON, "plastic", loop=True)
    block(m, (-2.86, -.2, .5), (-2.45, .2, 1.25), IRON, "plastic", .06)
    limb(m, [(-2.72, 0., .55), (-2.72, 0., -.3)], .07, IRON, "metal")
    limb(m, [(1.5, -.55, .95), (1.7, -.5, 1.25), (2.6, -.12, 1.3), (2.6, .12, 1.3), (1.7, .5, 1.25), (1.5, .55, .95)], .018, STEEL, "metal", (8, 5))


def pedal_boat(m: Model, w: float, d: float, h: float) -> None:
    for y in (-.5, .5):
        body_x(m, [(-1.3, .0, .34, .16), (-1.1, -.12, .4, .24), (.8, -.12, .4, .24), (1.35, .1, .36, .08)], CREAM, "plastic", 3., y, (24, 14), (14, 7))
    block(m, (-1.15, -.66, .36), (.95, .66, .46), YELLOW, "plastic", .03)
    neck = [(.95, 0., .4), (1.18, 0., .85), (1.06, 0., 1.3), (.98, 0., 1.68), (1.12, 0., 1.92)]
    limb(m, neck, [.24, .17, .13, .12, .15], CREAM, "plastic", (20, 10))
    ball(m, (1.16, 0., 1.93), (.2, .15, .15), CREAM, "plastic", (18, 10))
    m.cylinder((1.42, 0., 1.9), "X", .07, .2, ORANGE, "plastic", m.seg(16, 8), top=.02)
    for side in (-1., 1.):
        ball(m, (1.24, side * .13, 1.98), (.025, .02, .025), IRON, "plastic", (8, 6))
        y = side * .33
        block(m, (-.5, y - .26, .46), (.0, y + .26, .66), BLUE, "plastic", .04)
        block(m, (-.66, y - .26, .55), (-.48, y + .26, 1.08), BLUE, "plastic", .05)
        m.cylinder((.48, y, .62), "Y", .11, .3, IRON, "metal", m.seg(14, 8))
        body_x(m, [(-1.2, .42, .6, .04), (-.7, .4, .86, .07), (.2, .4, .78, .06), (.7, .42, .55, .03)], CREAM, "plastic", 2.6, side * .7, (18, 10), (14, 7))
    ball(m, (-1.2, 0., .62), (.28, .3, .2), CREAM, "plastic", (16, 9))


def buoy(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(.7, -.35), (.95, -.2), (1., .1), (1., .34), (.9, .46), (.55, .5)], RED, "paint", seg=(36, 22))
    lathe(m, (0., 0., .1), (0., 0., 1.), [(.99, 0.), (1.06, .02), (1.06, .14), (.99, .16)], 10 if m.far else m.seg(36, 22), IRON, "rubber", loop=True)
    for k in range(4):
        a = math.tau * k / 4 + .4
        c, s = math.cos(a), math.sin(a)
        limb(m, [(.62 * c, .62 * s, .48), (.24 * c, .24 * s, 2.2)], .035, RED, "metal", (8, 5))
        b = a + math.tau / 4
        for z, r in ((1.05, .5), (1.65, .365)):
            limb(m, [(r * c, r * s, z), (r * math.cos(b), r * math.sin(b), z)], .022, RED, "metal", (6, 4))
    spun(m, (0., 0., 1.15), [(.22, 0.), (.2, .05), (.13, .22), (.05, .3)], YELLOW, "metal", seg=(20, 12))
    m.cylinder((0., 0., 2.24), "Z", .3, .06, IRON, "metal", 8 if m.far else m.seg(24, 14))
    spun(m, (0., 0., 2.27), [(.1, 0.), (.12, .05), (.12, .22), (.06, .3)], "#f0554a", "lamp", seg=(18, 10))
    for k in range(3):
        a = math.tau * k / 3
        c, s = math.cos(a), math.sin(a)
        skin(m, [[(.72 * c - u * s, .72 * s + u * c, .52) for u in (-.16, .16)] + [(.52 * c + u * s, .52 * s - u * c, .86) for u in (-.16, .16)],
                 [(.74 * c - u * s, .74 * s + u * c, .54) for u in (-.16, .16)] + [(.54 * c + u * s, .54 * s - u * c, .88) for u in (-.16, .16)]], "#24365c", "glass")


def leisure(name: str, size: tuple[float, float, float], build: Build, variant: str) -> Spec:
    return prop(name, FAMILY, size, build, variant)


SPECS = (
    leisure("leisure_play_tower", (4.3, 1.75, 3.13), play_tower, "playground"), leisure("leisure_swings", (4.1, 2.8, 2.38), swings, "playground"),
    leisure("leisure_climbing_dome", (3.04, 3.04, 1.52), climbing_dome, "playground"), leisure("leisure_roundabout", (2.4, 2.4, 1.04), roundabout, "playground"),
    leisure("leisure_seesaw", (3.5, .56, 1.18), seesaw, "playground"), leisure("leisure_gazebo", (4.6, 4.6, 4.52), gazebo, "park"),
    leisure("leisure_picnic_table", (1.9, 1.7, .76), picnic_table, "park"), leisure("leisure_table_tennis", (2.74, 1.68, .91), table_tennis, "park"),
    leisure("leisure_footbridge", (7.7, 2., 2.1), footbridge, "park"), leisure("leisure_rowing_boat", (3.8, 1.34, .58), rowing_boat, "boat"),
    leisure("leisure_sailing_yacht", (7.5, 2.55, 9.4), yacht, "boat"), leisure("leisure_canal_boat", (13.9, 2.1, 2.4), canal_boat, "boat"),
    leisure("leisure_motor_launch", (5.72, 2.1, 1.62), motor_launch, "boat"), leisure("leisure_pedal_boat", (2.98, 1.54, 2.08), pedal_boat, "boat"),
    leisure("leisure_channel_buoy", (2.12, 2.12, 2.57), buoy, "buoy"),
)
