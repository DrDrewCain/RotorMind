"""Parked delivery aircraft, pavement robots and cargo carts."""
from __future__ import annotations

import math
from typing import Sequence

from mathutils import Matrix, Vector

from families.delivery import lathe
from form_kit import Build, ball, block, body_x, limb, post, prop, skin, spun, tier_z
from minimac_kit import Model, Spec

SHELL = "#e9ebe6"
GRAPHITE = "#23292e"
GREY = "#7d868c"
ALLOY = "#aab3b8"
TEAL = "#146f76"
ORANGE = "#d9701f"
COBALT = "#2f5fb3"
MOSS = "#4c7a51"
AMBER = "#f0b32e"
KRAFT = "#a87b4b"
GLASS = "#1b2c38"
TYRE = "#1a1f23"
WARM = "#fff1c2"
RED = "#c32f1d"
GREEN = "#2f9c57"
FAMILY = "craft"


def wheel(m: Model, x: float, y: float, r: float, width: float, hub: str = ALLOY, z: float | None = None) -> None:
    side = 1. if y >= 0 else -1.
    h, at = width / 2, (x, y, r if z is None else z)
    spun(m, at, [(r * .8, -h), (r * .95, -h), (r, -h * .7), (r, h * .7), (r * .95, h), (r * .8, h)], TYRE, "rubber",
         (0., side, 0.), (28, 14))
    if not m.far:
        spun(m, at, [(r * .6, h), (r * .56, h * 1.08), (r * .2, h * .9), (r * .14, h * 1.1)], hub, "metal", (0., side, 0.),
             (20, 10))


def rotor(m: Model, w: float, d: float, h: float, blades: int) -> None:
    m.cylinder((0., 0., 0.), "Z", .07, .05, GRAPHITE, "metal", m.seg(16, 8))
    for k in range(blades):
        a = math.tau * k / blades
        c, s = math.cos(a), math.sin(a)
        rows = [(.04, .045, .016), (.3, .085, .02), (.75, .066, .012), (1., .026, .004)]
        if m.far:
            rows = [rows[0], rows[1], rows[3]]
        left = [(r, -half, lift) for r, half, lift in rows]
        right = [(r, half * .75, -lift * .4) for r, half, lift in rows]
        blade_skin(m, [(u * c - v * s, u * s + v * c, z) for u, v, z in left],
                   [(u * c - v * s, u * s + v * c, z) for u, v, z in right], .008, GRAPHITE)
        tip = [(u * c - v * s, u * s + v * c) for u, v in ((.93, -.036), (.985, -.03), (.985, .023), (.93, .03))]
        if not m.far:
            m.prism(tip, -.004, .014, AMBER, "paint")


def blade_skin(m: Model, left: Sequence[tuple[float, float, float]], right: Sequence[tuple[float, float, float]],
               thick: float, color: str) -> None:
    skin(m, [[a, b, (b[0], b[1], b[2] - thick), (a[0], a[1], a[2] - thick)] for a, b in zip(left, right)], color, "plastic")


def hubs(*spots: tuple[float, float, float, float]) -> tuple[str, ...]:
    return tuple(f"{x:g},{z:g},{-y:g},{r:g},{(31 + 47 * k) % 180},y" for k, (x, y, z, r) in enumerate(spots))


def mast(m: Model, x: float, y: float, z: float, r: float) -> None:
    post(m, x, y, z - .16 * r ** .5, z, .05 * r ** .5, GREY, "metal", (18, 10))
    m.cylinder((x, y, z - .17 * r ** .5), "Z", .085 * r ** .5, .04 * r ** .5, GRAPHITE, "plastic", m.seg(18, 10))


def skids(m: Model, half: float, back: float, front: float, foot: float, top: float, r: float) -> None:
    for side in (-1., 1.):
        y = side * half
        limb(m, [(back, y, r), (front - .12 * (front - back), y, r), (front, y, r + .12 * (front - back))], r, GRAPHITE, "plastic")
        for x in (back + .22 * (front - back), back + .72 * (front - back)):
            limb(m, [(x, y, r), (x * .8, y * foot, top)], r * .8, GRAPHITE, "plastic")


def carton(m: Model, x: float, z: float, length: float, width: float, height: float) -> None:
    block(m, (x - length / 2, -width / 2, z), (x + length / 2, width / 2, z + height), KRAFT, "cardboard", .008)
    if not m.far:
        block(m, (x - length / 2 - .001, -.025, z + .001), (x + length / 2 + .001, .025, z + height + .001), "#d8c59c", "plastic")
        block(m, (x - .06, width / 2 - .001, z + height * .4), (x + .06, width / 2 + .002, z + height * .8), SHELL, "label")


def eye(m: Model, x: float, y: float, z: float, r: float) -> None:
    ball(m, (x, y, z), (r, r, r), GRAPHITE, "plastic", (16, 10))
    m.cylinder((x + r * .8, y, z), "X", r * .55, r * .6, GLASS, "glass", m.seg(16, 8))


def ring_spots(count: int, reach: float, z: float, r: float) -> list[tuple[float, float, float, float]]:
    return [(reach * math.cos(math.tau * (k + .5) / count), reach * math.sin(math.tau * (k + .5) / count), z, r)
            for k in range(count)]


def arms(m: Model, spots: Sequence[tuple[float, float, float, float]], root: float, z: float, thick: float) -> None:
    for x, y, top, r in spots:
        reach = math.hypot(x, y)
        limb(m, [(x / reach * root, y / reach * root, z), (x, y, z + .02)], [thick * 1.15, thick], GRAPHITE, "plastic")
        mast(m, x, y, top, r)
        colour = RED if y > 0 else GREEN
        if not m.far:
            block(m, (x - .02, y - .02, z - thick - .02), (x + .02, y + .02, z - thick + .012), colour, "glow", .004)


QUAD = ring_spots(4, .5, .43, .29)
HEXA = ring_spots(6, .95, .66, .42)
OCTO = ring_spots(4, 1.15, 1.02, .62)


def quad(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-.3, .27, .33, .04), (-.24, .24, .4, .12), (0., .22, .43, .15), (.2, .23, .4, .12), (.31, .27, .34, .04)],
           SHELL, power=2.6)
    body_x(m, [(-.18, .4, .435, .06), (0., .4, .455, .085), (.16, .4, .43, .06)], ORANGE, power=3.)
    arms(m, QUAD, .1, .345, .02)
    skids(m, .19, -.24, .26, .5, .26, .013)
    eye(m, .3, 0., .25, .035)
    carton(m, 0., .035, .3, .24, .17)


def hexa(m: Model, w: float, d: float, h: float) -> None:
    tier_z(m, [(.4, -.22, .22, .22), (.44, -.32, .32, .32), (.54, -.34, .34, .34), (.6, -.26, .26, .26),
               (.63, -.12, .12, .12)], TEAL, power=2.4)
    tier_z(m, [(.6, -.2, .2, .13), (.67, -.18, .18, .12), (.69, -.12, .12, .08)], GRAPHITE, "plastic", 4.)
    arms(m, HEXA, .28, .52, .026)
    skids(m, .34, -.4, .42, .6, .44, .018)
    for side in (-1., 1.):
        limb(m, [(.0, side * .24, .43), (.0, side * .24, .3)], .012, ALLOY, "metal")
    carton(m, 0., .05, .5, .4, .3)
    eye(m, .33, 0., .47, .04)


def octo(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-.62, .62, .7, .08), (-.5, .52, .86, .28), (0., .48, .95, .36), (.42, .52, .88, .28), (.64, .62, .72, .08)],
           COBALT, power=3.)
    body_x(m, [(.2, .8, .86, .16), (.42, .7, .87, .22), (.6, .66, .75, .12)], GLASS, "glass", 2.4)
    for x, y, top, r in OCTO:
        reach = math.hypot(x, y)
        limb(m, [(x / reach * .28, y / reach * .28, .8), (x, y, .82)], [.05, .036], GRAPHITE, "plastic")
        post(m, x, y, .64, 1.02, .035, GREY, "metal")
        post(m, x, y, .72, .94, .062, GRAPHITE, "plastic")
    skids(m, .44, -.6, .62, .6, .56, .026)
    block(m, (-.42, -.32, .06), (.42, .32, .47), KRAFT, "wood", .012)
    for x in (-.26, .26):
        block(m, (x - .03, -.325, .055), (x + .03, .325, .475), GRAPHITE, "fabric")


def tilt(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-1.6, 1.06, 1.16, .06), (-1.1, .78, 1.2, .2), (-.5, .58, 1.26, .34), (.5, .52, 1.3, .38), (1.1, .58, 1.12, .3),
               (1.5, .72, .88, .08)], SHELL, power=2.7)
    body_x(m, [(.62, 1.1, 1.24, .16), (.95, .92, 1.2, .24), (1.26, .84, 1.02, .16)], GLASS, "glass", 2.2)
    m.prism([(-.32, -1.72), (.2, -1.72), (.32, 0.), (.2, 1.72), (-.32, 1.72)], 1.25, 1.33, COBALT, "paint", bevel=.02)
    m.prism([(-1.62, -.72), (-1.3, -.72), (-1.16, 0.), (-1.3, .72), (-1.62, .72)], 1.6, 1.64, COBALT, "paint", bevel=.01)
    m.prism([(-1.65, 1.05), (-1.12, 1.05), (-1.3, 1.62), (-1.64, 1.62)], -.03, .03, COBALT, "paint", "Y", .01)
    for side in (-1., 1.):
        y = side * 1.75
        spun(m, (0., y, .98), [(.05, 0.), (.12, .06), (.15, .3), (.13, .58), (.07, .7)], GREY, "paint")
        for x in (-.5, .75):
            wheel(m, x, side * .42, .13, .09)
            limb(m, [(x, side * .38, .14), (x, side * .26, .64)], .028, GRAPHITE, "metal")
        if not m.far:
            block(m, (.3, side * .36 - .012, .72), (-.35, side * .36 + .012, 1.1), "#cfd4d0", "paint", .006)


def wing(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-1.2, .5, .58, .04), (-.6, .4, .68, .14), (.2, .34, .74, .19), (.75, .4, .66, .13), (1.02, .5, .56, .03)],
           SHELL, power=2.3)
    m.prism([(-.12, -1.7), (.12, -1.7), (.34, 0.), (.12, 1.7), (-.12, 1.7), (-.14, 0.)], .7, .745, ORANGE, "paint", bevel=.015)
    m.prism([(-1.26, -.48), (-1.04, -.48), (-.98, 0.), (-1.04, .48), (-1.26, .48)], .86, .885, ORANGE, "paint", bevel=.006)
    for side in (-1., 1.):
        limb(m, [(-1.18, side * .56, .68), (.98, side * .56, .68)], .03, GRAPHITE, "plastic")
        m.prism([(-1.28, .66), (-1.02, .66), (-1.12, .98), (-1.28, .98)], side * .48 - .01, side * .48 + .01, ORANGE, "paint", "Y", .004)
        m.prism([(-.13, .7), (.12, .7), (.0, .94), (-.12, .94)], side * 1.7 - .012, side * 1.7 + .012, SHELL, "paint", "Y", .004)
        for x in (-.72, .82):
            mast(m, x, side * .56, .84, .36)
    skids(m, .26, -.5, .5, .5, .42, .016)
    m.cylinder((1.04, 0., .53), "X", .035, .06, GREY, "metal", m.seg(16, 10), top=.012)
    eye(m, .6, 0., .38, .045)


def helicopter(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-3.3, 1.56, 1.72, .07), (-2.2, 1.36, 1.68, .13), (-1.2, 1.02, 1.78, .3), (-.5, .74, 1.9, .56), (.4, .6, 1.92, .66),
               (1.2, .62, 1.74, .56), (1.62, .72, 1.38, .36), (1.84, .9, 1.12, .08)], TEAL, power=2.5, steps=(48, 22))
    body_x(m, [(.62, 1.42, 1.9, .54), (1.05, 1.12, 1.81, .585), (1.45, .98, 1.6, .47), (1.74, .98, 1.26, .22)], GLASS, "glass", 2.3)
    body_x(m, [(-1.1, 1.78, 1.86, .1), (-.7, 1.76, 2.12, .27), (.1, 1.76, 2.14, .3), (.5, 1.78, 1.92, .16)], SHELL, power=3.)
    post(m, -.1, 0., 2.05, 2.42, .07, GREY, "metal")
    m.prism([(-3.52, 1.3), (-3.1, 1.3), (-3.2, 1.7), (-3.5, 2.42), (-3.72, 2.42)], -.035, .035, SHELL, "paint", "Y", .012)
    m.prism([(-3., -.62), (-2.74, -.62), (-2.68, 0.), (-2.74, .62), (-3., .62)], 1.55, 1.59, SHELL, "paint", bevel=.01)
    m.cylinder((-3.38, .09, 1.95), "Y", .045, .14, GREY, "metal", m.seg(14, 8))
    skids(m, .82, -1.2, 1.45, .62, .78, .04)
    for side in (-1., 1.):
        y0, y1 = side * .642, side * .668
        if not m.far:
            block(m, (-.55, y0, .92), (.42, y1, 1.6), SHELL, "paint", .02)
            block(m, (-.12, y1 - .002, 1.2), (.3, y1 + side * .006, 1.5), GLASS, "glass")
            block(m, (-.52, y1 - .002, 1.62), (.5, y1 + side * .02, 1.65), GREY, "metal")


def tandem(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-1.9, .8, 1.3, .3), (-1.7, .55, 1.5, .5), (-.8, .42, 1.5, .56), (.9, .42, 1.5, .56), (1.6, .46, 1.36, .5),
               (2.05, .62, 1.06, .2)], AMBER, power=4.)
    body_x(m, [(1.2, 1.26, 1.47, .44), (1.55, 1.02, 1.42, .505), (1.92, .9, 1.2, .34)], GLASS, "glass", 3.)
    m.prism([(-1.86, 1.35), (-.9, 1.35), (-1.12, 2.1), (-1.7, 2.1)], -.16, .16, GRAPHITE, "paint", "Y", .05)
    m.prism([(.75, 1.38), (1.62, 1.3), (1.4, 1.72), (1.02, 1.72)], -.15, .15, GRAPHITE, "paint", "Y", .05)
    post(m, -1.4, 0., 2.05, 2.24, .05, GREY, "metal")
    post(m, 1.2, 0., 1.68, 1.88, .05, GREY, "metal")
    for side in (-1., 1.):
        for x in (-1.25, 1.15):
            wheel(m, x, side * .64, .18, .12)
            limb(m, [(x, side * .56, .18), (x, side * .42, .5)], .035, GREY, "metal")
        if not m.far:
            for x in (-.9, -.3, .3):
                block(m, (x, side * .548, .92), (x + .32, side * .572, 1.2), GLASS, "glass", .02)
            block(m, (-1.3, side * .552, .62), (1.1, side * .57, .7), GRAPHITE, "paint")


def tailsitter(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., .12), [(.05, 0.), (.11, .12), (.14, .5), (.12, .85), (.05, 1.08), (.0, 1.14)], SHELL, "paint")
    outline = [(-1.05, .3), (-.98, .12), (-.2, .2), (.2, .2), (.98, .12), (1.05, .3), (.9, .6), (.16, .95), (-.16, .95), (-.9, .6)]
    m.prism(outline, -.022, .022, MOSS, "paint", "X", .01)
    for side in (-1., 1.):
        m.prism([(-.26, .0), (.26, .0), (.2, .5), (-.2, .5)], side * 1. - .012, side * 1. + .012, SHELL, "paint", "Y", .006)
        spun(m, (0., side * .56, .56), [(.03, 0.), (.05, .1), (.045, .34), (.02, .4)], GRAPHITE, "plastic")
    m.prism([(-.3, .0), (.3, .0), (.12, .55), (-.12, .55)], -.014, .014, SHELL, "paint", "Y", .006)
    m.cylinder((.13, 0., .82), "X", .035, .04, GLASS, "glass", m.seg(16, 8))


def ducted(m: Model, w: float, d: float, h: float) -> None:
    tier_z(m, [(.3, -.3, .3, .14), (.34, -.36, .38, .19), (.46, -.36, .38, .19), (.52, -.24, .26, .12)], SHELL, power=3.4)
    for x, y, top, r in DUCTS:
        ring = [(r + .03, .33), (r + .075, .36), (r + .08, .48), (r + .05, .52), (r + .02, .5), (r + .02, .35)]
        points = ring + [ring[0]]
        duct(m, x, y, points)
        limb(m, [(x - r, y, .4), (x + r, y, .4)], .012, GRAPHITE, "plastic")
        limb(m, [(x, y - r, .4), (x, y + r, .4)], .012, GRAPHITE, "plastic")
        post(m, x, y, .36, .46, .035, GRAPHITE, "plastic")
        limb(m, [(x * .72, y * .82, .0), (x * .5, y * .4, .34)], .014, GREY, "metal")
    block(m, (-.22, -.16, .1), (.22, .16, .3), ORANGE, "plastic", .02)
    eye(m, .38, 0., .36, .035)


def duct(m: Model, x: float, y: float, points: Sequence[tuple[float, float]]) -> None:
    lathe(m, (x, y, 0.), (0., 0., 1.), list(points[:-1]), 10 if m.far else m.seg(40, 20), TEAL, "plastic", loop=True)


DUCTS = [(sx * .42, sy * .42, .46, .24) for sx in (-1., 1.) for sy in (-1., 1.)]


def airship(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-4., 2.7, 2.9, .1), (-3.2, 2.05, 3.55, .75), (-1.4, 1.35, 4.25, 1.45), (.6, 1.2, 4.4, 1.6), (2.4, 1.5, 4.1, 1.3),
               (3.5, 2.2, 3.4, .6), (3.95, 2.7, 2.9, .1)], SHELL, "fabric", 2., steps=(48, 20), around=(48, 24))
    body_x(m, [(3.46, 2.18, 3.42, .62), (3.7, 2.42, 3.18, .4), (4., 2.72, 2.88, .08)], COBALT, "fabric", 2., steps=(12, 5))
    for a in (math.pi / 4, 3 * math.pi / 4, 5 * math.pi / 4, 7 * math.pi / 4):
        c, s = math.cos(a), math.sin(a)
        root, tip = .45, 1.45
        blade = [(-3.75, .2), (-2.7, root), (-3.1, tip), (-3.95, tip)]
        fin(m, [(x, r * c, 2.8 + r * s) for x, r in blade], (0., -s, c), COBALT)
    body_x(m, [(-.9, .8, 1.1, .2), (-.6, .62, 1.3, .38), (.8, .6, 1.3, .4), (1.25, .74, 1.15, .22)], GRAPHITE, power=3.2, around=(32, 20), steps=(24, 10))
    body_x(m, [(.62, .94, 1.2, .3), (.95, .84, 1.2, .37), (1.28, .86, 1.08, .2)], GLASS, "glass", 3., around=(24, 16), steps=(16, 6))
    for side in (-1., 1.):
        limb(m, [(.0, side * .36, .95), (.0, side * .95, .95)], .04, GREY, "metal")
        spun(m, (-.2, side * 1., .95), [(.05, 0.), (.1, .1), (.1, .4), (.04, .5)], GREY, "paint", (1., 0., 0.))
        for x in (-.5, .8):
            wheel(m, x, side * .3, .12, .08)
            limb(m, [(x, side * .26, .12), (x, side * .2, .66)], .025, GREY, "metal")


def fin(m: Model, corners: Sequence[tuple[float, float, float]], normal: tuple[float, float, float], color: str) -> None:
    n = Vector(normal) * .03
    skin(m, [[tuple(Vector(p) - n) for p in corners], [tuple(Vector(p) + n) for p in corners]], color, "fabric")


def helipad(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(5., 0.), (5., .2), (4.9, .3), (0., .3)], "#4a5157", "concrete", seg=(64, 40))
    m.ring(4.35, 4.6, .3, .306, SHELL, "paint", 24 if m.far else m.seg(64, 40))
    for x in (-1.05, 1.05):
        block(m, (x - .25, -1.6, .3), (x + .25, 1.6, .306), SHELL, "paint")
    block(m, (-.8, -.25, .3), (.8, .25, .306), SHELL, "paint")
    for k in range(4 if m.far else 12):
        a = math.tau * k / 12
        x, y = 4.78 * math.cos(a), 4.78 * math.sin(a)
        post(m, x, y, .29, .36, .09, GRAPHITE, "plastic", (12, 8))
        m.cylinder((x, y, .385), "Z", .06, .05, "#58d68a", "lamp", m.seg(12, 8), top=.03)


def flag(m: Model, x: float, y: float, z0: float, z1: float, color: str = ORANGE) -> None:
    limb(m, [(x, y, z0), (x, y, z1)], .008, GRAPHITE, "plastic", (8, 6))
    m.prism([(x, z1 - .17), (x, z1 - .01), (x - .22, z1 - .07)], y - .004, y + .004, color, "fabric", "Y")


def rover_six(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-.42, -.22, .15), (.42, .22, .28), GRAPHITE, "plastic", .02)
    tier_z(m, [(.24, -.42, .43, .25), (.29, -.47, .48, .3), (.5, -.47, .47, .31), (.52, -.46, .45, .3)], SHELL, power=6.)
    tier_z(m, [(.525, -.45, .44, .295), (.58, -.44, .43, .29), (.62, -.36, .34, .23)], TEAL, power=6.)
    block(m, (.462, -.2, .34), (.486, .2, .46), GLASS, "glass", .008)
    for side in (-1., 1.):
        block(m, (.45, side * .13, .28), (.488, side * .22, .32), WARM, "lamp", .006)
        block(m, (-.48, side * .15, .33), (-.462, side * .23, .39), RED, "lamp", .006)
        for x in (-.33, 0., .33):
            wheel(m, x, side * .31, .125, .09)
    flag(m, -.38, .22, .56, 1.25)


def rover_barrel(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-.42, .36, .52, .14), (-.36, .22, .68, .27), (.0, .2, .72, .3), (.34, .22, .68, .27), (.44, .34, .54, .14)], AMBER,
           power=2.2)
    m.cylinder((0., 0., .46), "X", .305, .06, GRAPHITE, "rubber", 8 if m.far else m.seg(40, 24))
    body_x(m, [(.3, .42, .58, .16), (.42, .38, .58, .17), (.47, .42, .53, .1)], GLASS, "glass", 3.)
    for side in (-1., 1.):
        ball(m, (.465, side * .07, .49), (.016, .022, .03), "#9be7ff", "lamp", (12, 8))
        for x in (-.26, .26):
            wheel(m, x, side * .33, .15, .1, SHELL)
            limb(m, [(x, side * .3, .15), (x * .7, side * .2, .27)], .028, GRAPHITE, "metal")
    flag(m, -.3, 0., .66, 1.1, TEAL)


def rover_tower(m: Model, w: float, d: float, h: float) -> None:
    tier_z(m, [(.12, -.38, .38, .28), (.18, -.42, .42, .32), (.3, -.42, .42, .32), (.33, -.38, .38, .29)], GRAPHITE, "plastic", 6.)
    tier_z(m, [(.33, -.34, .34, .27), (.36, -.36, .36, .29), (1.3, -.36, .34, .29), (1.36, -.3, .28, .24)], SHELL, power=8.)
    for side in (-1., 1.):
        for k, z in enumerate((.42, .72, 1.02)):
            block(m, (-.29, side * .283, z), (.27, side * .297, z + .26), COBALT if k == 1 else "#cfd6d8", "paint", .01)
            if not m.far:
                block(m, (.2, side * .295, z + .11), (.23, side * .306, z + .17), GRAPHITE, "metal")
        for x in (-.27, .27):
            wheel(m, x, side * .27, .1, .07)
    block(m, (.335, -.18, 1.02), (.362, .18, 1.24), GLASS, "glass", .01)
    block(m, (.41, -.2, .2), (.43, .2, .24), WARM, "lamp", .004)
    post(m, 0., 0., 1.35, 1.44, .07, GRAPHITE, "plastic")
    m.cylinder((0., 0., 1.46), "Z", .05, .04, AMBER, "lamp", m.seg(14, 8))


def tracked(m: Model, w: float, d: float, h: float) -> None:
    for side in (-1., 1.):
        y0, y1 = side * .3, side * .48
        outline = [(-.52, .16), (-.4, .02), (.36, .02), (.56, .2), (.5, .34), (-.46, .34)]
        m.prism(outline, min(y0, y1), max(y0, y1), TYRE, "rubber", "Y", .03)
        if not m.far:
            for x in (-.36, -.12, .12, .34):
                m.cylinder((x, side * .485, .14), "Y", .085, .03, GREY, "metal", m.seg(18, 12))
            for k in range(9):
                x = -.38 + k * .09
                block(m, (x, y0, .0), (x + .035, y1, .03), GRAPHITE, "rubber")
    block(m, (-.46, -.3, .16), (.46, .3, .38), ORANGE, "paint", .03)
    block(m, (-.52, -.4, .38), (.4, .4, .42), GRAPHITE, "metal", .01)
    for side in (-1., 1.):
        limb(m, [(-.5, side * .39, .44), (.38, side * .39, .44)], .015, ALLOY, "metal")
    block(m, (-.46, -.32, .42), (.12, .3, .72), KRAFT, "cardboard", .01)
    block(m, (-.3, -.24, .72), (.08, .2, .94), "#b98d5c", "cardboard", .01)
    limb(m, [(.34, 0., .4), (.34, 0., .82)], .02, GRAPHITE, "metal")
    block(m, (.3, -.11, .8), (.4, .11, .87), GRAPHITE, "plastic", .012)
    for side in (-1., 1.):
        m.cylinder((.402, side * .06, .835), "X", .022, .012, GLASS, "glass", m.seg(12, 8))
        block(m, (.455, side * .14, .27), (.472, side * .24, .32), WARM, "lamp", .004)


def dog(m: Model, w: float, d: float, h: float) -> None:
    body_x(m, [(-.38, .46, .54, .06), (-.3, .43, .59, .1), (.28, .43, .59, .1), (.4, .46, .55, .06)], AMBER, power=4.)
    body_x(m, [(.36, .47, .57, .06), (.42, .44, .59, .08), (.52, .46, .56, .05)], GRAPHITE, "plastic", 3.)
    m.cylinder((.525, 0., .515), "X", .025, .014, GLASS, "glass", m.seg(14, 8))
    block(m, (-.27, -.15, .6), (.17, .15, .8), SHELL, "plastic", .025)
    block(m, (-.275, -.155, .72), (.175, .155, .735), GRAPHITE, "plastic")
    for x in (.27, -.27):
        for side in (-1., 1.):
            y = side * .15
            m.cylinder((x, side * .125, .51), "Y", .058, .1, GRAPHITE, "plastic", m.seg(18, 10))
            limb(m, [(x, y, .51), (x - .07, y * 1.06, .4), (x - .13, y * 1.1, .27)], [.045, .042, .028], AMBER, "paint")
            limb(m, [(x - .13, y * 1.1, .275), (x - .06, y * 1.1, .14), (x, y * 1.1, .028)], [.03, .02, .016], GRAPHITE, "plastic")
            ball(m, (x, y * 1.1, .028), (.032, .028, .028), TYRE, "rubber", (12, 8))


def cargo_pod(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.2, -.5, .26), (1.2, .5, .4), GRAPHITE, "plastic", .03)
    tier_z(m, [(.4, -1.28, 1.28, .58), (.48, -1.32, 1.32, .62), (1.5, -1.3, 1.16, .61), (1.72, -1.18, .9, .52), (1.78, -1., .7, .4)],
           SHELL, power=7.)
    tier_z(m, [(1.05, .98, 1.3, .54), (1.2, 1.02, 1.268, .54), (1.44, .98, 1.2, .52)], GLASS, "glass", 6.)
    for side in (-1., 1.):
        block(m, (-1.05, side * .612, .56), (.7, side * .632, 1.42), TEAL, "paint", .015)
        if not m.far:
            for k in range(9):
                block(m, (-1.03, side * .63, .6 + k * .09), (.68, side * .638, .615 + k * .09), "#0f565c", "paint")
        for x in (-.82, .82):
            wheel(m, x, side * .54, .26, .16)
        block(m, (1.28, side * .3, .58), (1.33, side * .5, .68), WARM, "lamp", .01)
        block(m, (-1.33, side * .36, .58), (-1.29, side * .52, .72), RED, "lamp", .01)
    post(m, .55, 0., 1.72, 1.86, .1, GRAPHITE, "plastic")


def tug(m: Model, w: float, d: float, h: float) -> None:
    tier_z(m, [(.12, -.75, .72, .42), (.2, -.8, .78, .46), (.44, -.8, .76, .46), (.5, -.78, .7, .44)], ORANGE, power=7.)
    tier_z(m, [(.5, .12, .7, .4), (.86, .2, .66, .38), (.95, .28, .6, .32)], ORANGE, power=6.)
    block(m, (-.72, -.36, .5), (.1, .36, .56), GRAPHITE, "rubber", .01)
    block(m, (-.62, -.24, .56), (-.18, .24, .68), GRAPHITE, "fabric", .04)
    m.block((.12, .46, .5), pitched(-.66, 0., .9, -.18), GRAPHITE, "fabric", .04)
    limb(m, [(.2, 0., .9), (.08, 0., 1.1)], .025, GREY, "metal")
    spun(m, (.06, 0., 1.12), [(.15, -.012), (.17, 0.), (.15, .012)], GRAPHITE, "plastic", (-.5, 0., .85))
    for side in (-1., 1.):
        wheel(m, -.52, side * .42, .2, .12)
        wheel(m, .46, side * .42, .18, .1)
        limb(m, [(-.74, side * .38, .5), (-.74, side * .38, 1.62), (.3, side * .34, 1.7), (.34, side * .34, .92)], .022, GRAPHITE, "metal")
        block(m, (.755, side * .2, .32), (.785, side * .34, .4), WARM, "lamp", .006)
    block(m, (-.78, -.42, 1.62), (.36, .42, 1.67), SHELL, "plastic", .02)
    block(m, (-.95, -.05, .24), (-.76, .05, .3), GREY, "metal", .01)
    post(m, -.62, 0., 1.67, 1.76, .05, AMBER, "lamp")


def pitched(x: float, y: float, z: float, pitch: float) -> Matrix:
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(pitch, 4, "Y")


def arm_rover(m: Model, w: float, d: float, h: float) -> None:
    tier_z(m, [(.12, -.5, .5, .32), (.18, -.54, .54, .35), (.4, -.54, .54, .35), (.45, -.5, .5, .32)], SHELL, power=5.)
    block(m, (-.46, -.28, .45), (.02, .28, .47), GRAPHITE, "rubber")
    for side in (-1., 1.):
        for x in (-.34, .34):
            wheel(m, x, side * .36, .15, .1, ORANGE)
    spun(m, (.26, 0., .45), [(.13, 0.), (.13, .08), (.1, .16)], GRAPHITE, "plastic")
    chain = [(.26, 0., .66), (.02, 0., 1.12), (.46, 0., 1.34), (.66, 0., 1.02)]
    for a, b, r in zip(chain, chain[1:], (.06, .05, .04)):
        limb(m, [a, b], [r, r * .85], ORANGE, "paint")
    for (x, y, z), r in zip(chain, (.085, .08, .068, .055)):
        m.cylinder((x, y, z), "Y", r, r * 2.4, GRAPHITE, "plastic", m.seg(20, 12))
    for side in (-1., 1.):
        limb(m, [(.66, side * .03, .98), (.7, side * .07, .9), (.7, side * .045, .8)], .014, GREY, "metal")
    block(m, (-.44, -.26, .47), (-.02, .26, .74), TEAL, "plastic", .02)
    block(m, (-.45, -.27, .72), (-.01, .27, .76), GRAPHITE, "plastic", .008)
    block(m, (.525, -.18, .26), (.548, .18, .34), GLASS, "glass", .006)


def shelf_lifter(m: Model, w: float, d: float, h: float) -> None:
    tier_z(m, [(.05, -.46, .46, .34), (.08, -.5, .5, .38), (.2, -.5, .5, .38), (.25, -.46, .46, .35)], TEAL, power=5.)
    block(m, (-.49, -.385, .11), (.49, .385, .135), "#8ff0dd", "lamp")
    for side in (-1., 1.):
        wheel(m, 0., side * .33, .09, .05)
    m.cylinder((0., 0., .27), "Z", .28, .05, GRAPHITE, "metal", m.seg(32, 18))
    for x in (-.52, .52):
        for y in (-.42, .42):
            block(m, (x - .02, y - .02, .0), (x + .02, y + .02, 1.72), COBALT, "paint")
    for z in (.3, .76, 1.2, 1.66):
        block(m, (-.54, -.44, z), (.54, .44, z + .035), "#c2cace", "metal", .005)
    boxes = [(-.45, -.36, .335, .4, .5, .3), (.02, -.34, .335, .44, .6, .24), (-.46, -.38, .795, .5, .38, .3), (.1, -.36, .795, .36, .66, .22),
             (-.42, -.3, 1.235, .3, .5, .32), (-.06, -.36, 1.235, .5, .42, .26)]
    for k, (x, y, z, a, b, c) in enumerate(boxes):
        block(m, (x, y, z), (x + a, y + b, z + c), (KRAFT, "#c29a66", "#4f7ea3")[k % 3], "cardboard", .008)


def rotary(name: str, blades: int) -> Spec:
    return Spec(name, "dressing", "city", (2., 2., .05), rotor, family=FAMILY, variant="part", solid=False, dirt=0.,
                far_budget=900, options=(("blades", blades),))


def flyer(name: str, size: tuple[float, float, float], build: Build, blades: str, *spots: tuple[float, float, float, float],
          tail: str = "") -> Spec:
    places = hubs(*spots) + ((tail,) if tail else ())
    return prop(name, FAMILY, size, build, "aircraft", source={"rotor": f"craft_rotor_{blades}", "hubs": places})


def ground(name: str, size: tuple[float, float, float], build: Build) -> Spec:
    return prop(name, FAMILY, size, build, "robot")


SPECS = (
    rotary("craft_rotor_two", 2), rotary("craft_rotor_three", 3), rotary("craft_rotor_four", 4),
    flyer("craft_quad_courier", (.8, .8, .46), quad, "two", *QUAD),
    flyer("craft_hexa_lifter", (1.75, 2.01, .7), hexa, "two", *HEXA),
    flyer("craft_octo_coaxial", (1.8, 1.8, 1.02), octo, "two", *OCTO, *[(x, y, .63, r) for x, y, _, r in OCTO]),
    flyer("craft_tilt_rotor", (3.2, 3.8, 1.7), tilt, "three", (0., 1.75, 1.72, 1.05), (0., -1.75, 1.72, 1.05)),
    flyer("craft_fixed_wing", (2.4, 3.42, 1.), wing, "two", *[(x, s * .56, .85, .36) for x in (-.72, .82) for s in (-1., 1.)]),
    flyer("craft_cargo_helicopter", (5.6, 1.7, 2.45), helicopter, "four", (-.1, 0., 2.42, 2.9),
          tail="-3.38,1.95,-0.17,0.48,20,z"),
    flyer("craft_tandem_copter", (3.95, 1.41, 2.24), tandem, "three", (-1.4, 0., 2.24, 1.7), (1.2, 0., 1.88, 1.7)),
    flyer("craft_tailsitter", (.6, 2.12, 1.26), tailsitter, "two", (0., .56, .97, .34), (0., -.56, .97, .34)),
    flyer("craft_ducted_quad", (1.5, 1.5, .52), ducted, "four", *DUCTS),
    prop("craft_airship", FAMILY, (8., 3.3, 4.4), airship, "aircraft"),
    prop("craft_helipad", FAMILY, (10., 10., .42), helipad, "pad"),
    ground("craft_rover_six", (1.09, .72, 1.25), rover_six),
    ground("craft_rover_barrel", (1., .78, 1.1), rover_barrel),
    ground("craft_rover_tower", (.86, .66, 1.48), rover_tower),
    ground("craft_rover_tracked", (1.1, .99, .94), tracked),
    ground("craft_robot_dog", (.95, .4, .8), dog),
    ground("craft_cargo_pod", (2.66, 1.28, 1.86), cargo_pod),
    ground("craft_warehouse_tug", (1.74, .98, 1.76), tug),
    ground("craft_arm_rover", (1.26, .84, 1.42), arm_rover),
    ground("craft_shelf_lifter", (1.1, .9, 1.72), shelf_lifter),
)
