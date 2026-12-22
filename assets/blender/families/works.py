"""Building and road work site models."""
from __future__ import annotations

import math

import bmesh

from families.delivery import lathe
from form_kit import Build, ball, block, limb, post, prop, skin, spun, tier_z
from minimac_kit import Model, Spec

IRON = "#2a3034"
STEEL = "#98a2a7"
PALE = "#ced2d2"
YELLOW = "#e4a823"
ORANGE = "#d9661f"
CONCRETE = "#a6a59e"
PLANK = "#b58a57"
GLASS = "#2f4857"
TYRE = "#1c2125"
BLUE = "#2f5f95"
GREEN = "#417a50"
RED = "#bf3a2c"
RUBBLE = "#9a8d7a"
FAMILY = "works"


def truss(m: Model, a: tuple[float, float, float], b: tuple[float, float, float], half: float, bays: int, color: str, r: float = .05) -> None:
    upright = abs(b[2] - a[2]) > abs(b[0] - a[0])
    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    at = lambda t, u, v: tuple(p + (q - p) * t + o for p, q, o in zip(a, b, (u, v, 0.) if upright else (0., u, v)))
    count = max(2, bays // 3) if m.far else bays
    for u, v in corners:
        limb(m, [at(0., u, v), at(1., u, v)], r, color, "paint", (6, 4))
    for k in range(count):
        for j in range(4):
            if m.far and j % 2:
                continue
            p, q = corners[j], corners[(j + 1) % 4]
            limb(m, [at(k / count, *p), at((k + 1) / count, *q)], r * .5, color, "paint", (4, 4))


def tower_crane(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-2.2, -2.2, 0.), (2.2, 2.2, .6), CONCRETE, "concrete", .05)
    truss(m, (0., 0., .6), (0., 0., 27.), .75, 13, YELLOW, .09)
    block(m, (-1.05, -1.05, 27.), (1.05, 1.05, 27.6), IRON, "metal", .05)
    block(m, (.2, -2.1, 26.6), (1.9, -.95, 28.5), PALE, "paint", .06)
    block(m, (.9, -2.14, 27.3), (1.94, -.98, 28.3), GLASS, "glass", .04)
    truss(m, (.6, 0., 28.2), (28., 0., 28.2), .55, 16, YELLOW, .07)
    truss(m, (-9., 0., 28.2), (-.6, 0., 28.2), .5, 5, YELLOW, .07)
    truss(m, (0., 0., 27.6), (0., 0., 33.), .42, 3, YELLOW, .07)
    for end in ((18., 0., 28.8), (-8.4, 0., 28.8), (9., 0., 28.8)):
        limb(m, [(0., 0., 33.), end], .05, IRON, "metal", (5, 4))
    for k in range(3):
        block(m, (-8.9 + k * .75, -.95, 26.4), (-8.25 + k * .75, .95, 28.), CONCRETE, "concrete", .04)
    block(m, (15.2, -.7, 27.4), (16.8, .7, 27.65), IRON, "metal")
    for y in (-.35, .35):
        limb(m, [(16., y, 27.4), (16., y * .4, 17.)], .03, IRON, "metal", (4, 4))
    block(m, (15.65, -.3, 16.4), (16.35, .3, 17.1), YELLOW, "paint", .08)
    limb(m, [(16., 0., 16.4), (16., 0., 15.9), (16.25, 0., 15.6), (16., 0., 15.35), (15.8, 0., 15.5)], .07, IRON, "metal")
    ball(m, (0., 0., 33.1), (.16, .16, .2), RED, "lamp", (12, 8))


def centred(m: Model, shift: float) -> None:
    bmesh.ops.translate(m.bm, verts=list(m.bm.verts), vec=(shift, 0., 0.))


def track(m: Model, y: float, half: float, r: float, width: float) -> None:
    steps = 3 if m.far else m.seg(10, 6)
    outline = [(half + r * math.sin(math.pi * k / steps), r - r * math.cos(math.pi * k / steps)) for k in range(steps + 1)]
    outline += [(-half - r * math.sin(math.pi * k / steps), r + r * math.cos(math.pi * k / steps)) for k in range(steps + 1)]
    m.prism(outline, y - width / 2, y + width / 2, TYRE, "rubber", "Y")
    if m.far:
        return
    for k in range(12):
        x = -half + 2 * half * k / 11
        for z in (-.0, 2 * r - .03):
            block(m, (x - .04, y - width / 2 - .02, z), (x + .04, y + width / 2 + .02, z + .03), "#30383d", "metal")
    for x in (-half, -half * .33, half * .33, half):
        m.cylinder((x, y, r), "Y", r * .72, width + .04, STEEL if abs(x) == half else IRON, "metal", m.seg(24, 14))


def excavator(m: Model, w: float, d: float, h: float) -> None:
    for y in (-1., 1.):
        track(m, y, 1.35, .42, .5)
    block(m, (-1.1, -.78, .35), (1.1, .78, .72), IRON, "metal", .03)
    post(m, 0., 0., .7, .92, .6, IRON, "metal", (28, 16))
    tier_z(m, [(.92, -1.75, 1.15, 1.18), (1.0, -1.82, 1.2, 1.22), (1.55, -1.8, 1.2, 1.22), (1.62, -1.72, 1.12, 1.16)], YELLOW, power=9.)
    block(m, (-1.78, -1.15, 1.6), (-.45, 1.15, 2.1), YELLOW, "paint", .1)
    block(m, (-1.86, -1.0, 1.15), (-1.76, 1.0, 1.9), IRON, "metal", .02)
    m.prism([(-.4, 1.6), (1.05, 1.6), (1.12, 2.2), (.75, 2.85), (-.4, 2.85)], .2, 1.16, YELLOW, "paint", "Y", .04)
    m.prism([(-.28, 1.95), (1.0, 1.95), (1.05, 2.2), (.7, 2.74), (-.28, 2.74)], .185, 1.175, GLASS, "glass", "Y")
    skin(m, [[(1.1, .28, 1.9), (1.1, 1.08, 1.9), (1.13, 1.08, 1.9), (1.13, .28, 1.9)], [(.79, .28, 2.8), (.79, 1.08, 2.8), (.82, 1.08, 2.8), (.82, .28, 2.8)]], GLASS, "glass")
    boom = [(.6, 1.3), (1.0, 1.35), (2.6, 3.05), (4.3, 2.6), (4.25, 2.35), (2.6, 2.6), (.75, 1.05)]
    m.prism(boom, -.55, -.2, YELLOW, "paint", "Y", .03)
    stick = [(3.95, 3.0), (4.35, 2.85), (4.8, .95), (4.55, .85), (4.0, 2.45)]
    m.prism(stick, -.52, -.23, YELLOW, "paint", "Y", .03)
    limb(m, [(1.35, -.375, 1.35), (2.3, -.375, 2.4)], .07, STEEL, "metal")
    limb(m, [(2.7, -.375, 3.1), (3.95, -.375, 2.98)], .06, STEEL, "metal")
    limb(m, [(4.45, -.375, 2.4), (4.9, -.375, 1.2)], .045, STEEL, "metal")
    bucket = [(4.55, .95), (4.95, 1.0), (5.0, .55), (4.75, .2), (4.3, .12), (4.02, .3), (4.4, .3), (4.6, .55)]
    m.prism(bucket, -.8, .05, IRON, "metal", "Y")
    for k in range(4):
        y = -.76 + k * .245
        skin(m, [[(4.1, y, .24), (4.1, y + .1, .24), (4.1, y + .1, .32), (4.1, y, .32)], [(3.88, y + .03, .36), (3.88, y + .07, .36), (3.88, y + .07, .4), (3.88, y + .03, .4)]], STEEL, "metal")
    post(m, -1.1, -.7, 2.1, 2.5, .06, IRON, "metal")
    centred(m, -1.57)


def scaffold(m: Model, w: float, d: float, h: float) -> None:
    for x in (-3., -1., 1., 3.):
        for y in (-.5, .5):
            post(m, x, y, .06, 6.4, .035, STEEL, "galvanised", (8, 5))
            block(m, (x - .12, y - .12, 0.), (x + .12, y + .12, .06), PLANK, "wood")
    for level in range(3):
        z = .3 + level * 2.
        for y in (-.5, .5):
            limb(m, [(-3.1, y, z + (1.7 if level else 0.)), (3.1, y, z + (1.7 if level else 0.))], .028, STEEL, "galvanised", (6, 4))
        for x in (-3., -1., 1., 3.):
            limb(m, [(x, -.58, z + 1.62), (x, .58, z + 1.62)], .028, STEEL, "galvanised", (6, 4))
        for k in range(1 if m.far else 4):
            pitch = 1. / (1 if m.far else 4)
            block(m, (-3.05, -.48 + k * pitch, z + 1.66), (3.05, -.5 + (k + 1) * pitch, z + 1.71), PLANK, "wood")
    for level in (1, 2):
        for up in (.55, 1.05):
            z = .01 + level * 2. + up
            limb(m, [(-3.1, -.52, z), (3.1, -.52, z)], .024, YELLOW, "metal", (6, 4))
        block(m, (-3.05, -.54, level * 2. + .0), (3.05, -.51, level * 2. + .17), PLANK, "wood")
    for a, b in (((-3., .2), (-1., 1.9)), ((1., 1.9), (3., .2)), ((-1., 2.2), (1., 3.9)), ((-3., 4.2), (-1., 5.9)), ((3., 4.2), (1., 5.9))):
        limb(m, [(a[0], .54, a[1]), (b[0], .54, b[1])], .024, STEEL, "galvanised", (6, 4))
    for y in (-.2, .2):
        limb(m, [(1.35, y, .05), (2.1, y, 3.)], .022, YELLOW, "metal", (6, 4))
    for k in range(3 if m.far else 8):
        t = (k + .6) / (3 if m.far else 8.4)
        limb(m, [(1.35 + .75 * t, -.2, .05 + 2.95 * t), (1.35 + .75 * t, .2, .05 + 2.95 * t)], .015, YELLOW, "metal", (5, 4))


def cabin(m: Model, w: float, d: float, h: float) -> None:
    for x in (-2.4, 0., 2.4):
        for y in (-.95, .95):
            block(m, (x - .18, y - .18, 0.), (x + .18, y + .18, .25), CONCRETE, "concrete", .01)
    block(m, (-3., -1.22, .25), (3., 1.22, .42), IRON, "metal", .01)
    block(m, (-2.96, -1.18, .42), (2.96, 1.18, 2.72), GREEN, "paint", .015)
    for side in (-1., 1.):
        for k in range(0 if m.far else 19):
            x = -2.8 + k * .311
            block(m, (x - .035, side * 1.17, .5), (x + .035, side * 1.205, 2.64), "#396d47", "paint")
    skin(m, [[(-3.05, -1.27, 2.7), (3.05, -1.27, 2.7), (3.05, 1.27, 2.7), (-3.05, 1.27, 2.7)], [(-3.05, -1.27, 2.78), (3.05, -1.27, 2.78), (3.05, 1.27, 2.78), (-3.05, 1.27, 2.78)],
              [(-3.05, -.03, 2.92), (3.05, -.03, 2.92), (3.05, .03, 2.92), (-3.05, .03, 2.92)]], PALE, "metal")
    block(m, (1.4, -1.25, .46), (2.3, -1.17, 2.46), PALE, "paint", .01)
    block(m, (1.6, -1.262, 1.5), (2.1, -1.24, 2.2), GLASS, "glass")
    block(m, (1.46, -1.29, 1.36), (1.58, -1.24, 1.42), IRON, "metal")
    for x in (-1.9, .1):
        block(m, (x - .62, -1.25, 1.2), (x + .62, -1.17, 2.2), PALE, "metal", .01)
        block(m, (x - .55, -1.26, 1.27), (x + .55, -1.24, 2.13), GLASS, "glass")
        for k in range(0 if m.far else 5):
            limb(m, [(x - .4 + k * .2, -1.285, 1.22), (x - .4 + k * .2, -1.285, 2.18)], .01, IRON, "metal", (4, 4))
    for k in range(2):
        block(m, (1.35, -1.8 + k * .28, 0.), (2.35, -1.22, .14 + k * .14), PLANK, "wood", .006)


def generator(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.45, -.55, .28), (1.35, .55, .42), IRON, "metal", .02)
    tier_z(m, [(.42, -1.4, 1.2, .54), (.48, -1.42, 1.22, .56), (1.5, -1.42, 1.22, .56), (1.62, -1.34, 1.14, .48)], ORANGE, power=10.)
    for side in (-1., 1.):
        for x0 in (-1.2, -.35):
            block(m, (x0, side * .55, .62), (x0 + .75, side * .572, 1.4), "#c55c1c", "paint", .01)
            for k in range(1 if m.far else 6):
                block(m, (x0 + .12, side * .57, .74 + k * .09), (x0 + .63, side * .582, (1.24 if m.far else .78) + k * .09), IRON, "metal")
        m.cylinder((-.35, side * .66, .3), "Y", .3, .18, TYRE, "rubber", 8 if m.far else m.seg(28, 16))
        m.cylinder((-.35, side * .757, .3), "Y", .16, .02, PALE, "metal", m.seg(18, 10))
        skin(m, [[(x, side * .56, z) for x, z in ((-.78, .5), (-.6, .66), (-.1, .66), (.08, .5))], [(x, side * .78, z) for x, z in ((-.78, .5), (-.6, .66), (-.1, .66), (.08, .5))]], IRON, "metal")
    block(m, (.6, -.578, .8), (1.05, -.55, 1.35), PALE, "metal", .01)
    for k in range(3):
        m.cylinder((.7 + k * .125, -.585, 1.2), "Y", .045, .02, (GREEN, YELLOW, RED)[k], "glow", 6 if m.far else m.seg(14, 8))
    limb(m, [(1.3, -.4, .35), (2.1, 0., .38), (2.45, 0., .4)], .04, IRON, "metal")
    limb(m, [(1.3, .4, .35), (2.1, 0., .38)], .04, IRON, "metal")
    limb(m, [(2.1, 0., .38), (2.1, 0., .0)], .035, STEEL, "metal")
    limb(m, [(-1., .25, 1.6), (-1., .25, 1.86), (-1.12, .25, 1.92)], .045, STEEL, "metal")
    limb(m, [(-.2, 0., 1.6), (-.1, 0., 1.72), (.1, 0., 1.72), (.2, 0., 1.6)], .03, IRON, "metal")
    centred(m, -.5)


def mixer(m: Model, w: float, d: float, h: float) -> None:
    for y in (-.36, .36):
        limb(m, [(-.55, y, .24), (0., y, .95), (.55, y, .04)], .035, YELLOW, "paint", (8, 5))
        m.cylinder((-.55, y * 1.12, .22), "Y", .22, .08, TYRE, "rubber", 8 if m.far else m.seg(26, 16))
        m.cylinder((-.55, y * 1.24, .22), "Y", .11, .02, PALE, "metal", m.seg(16, 10))
    limb(m, [(-.2, -.36, .66), (-.2, .36, .66)], .03, YELLOW, "paint")
    axis = (.62, 0., .78)
    spun(m, (-.06, 0., .98), [(.16, -.42), (.36, -.3), (.42, -.06), (.42, .08), (.27, .46), (.29, .5), (.24, .5), (.22, .44)], ORANGE, "paint", axis, (36, 20))
    lathe(m, (-.06, 0., .98), axis, [(.42, -.05), (.47, -.05), (.47, .05), (.42, .05)], 10 if m.far else m.seg(36, 20), IRON, "metal", loop=True)
    block(m, (-.75, -.2, .5), (-.38, .2, .92), IRON, "metal", .03)
    grille = 0 if m.far else 4
    for k in range(grille):
        block(m, (-.765, -.14, .58 + k * .07), (-.745, .14, .61 + k * .07), PALE, "metal")
    lathe(m, (.02, .46, .98), (0., 1., 0.), [(.24, -.014), (.27, -.014), (.27, .014), (.24, .014)], 8 if m.far else m.seg(26, 16), YELLOW, "metal", loop=True)
    for k in range(3):
        a = math.tau * k / 3 + .5
        limb(m, [(.02, .46, .98), (.02 + .25 * math.cos(a), .46, .98 + .25 * math.sin(a))], .013, YELLOW, "metal", (5, 4))


def skip(m: Model, w: float, d: float, h: float) -> None:
    skin(m, [[(-1.1, -.82, .06), (1.1, -.82, .06), (1.1, .82, .06), (-1.1, .82, .06)], [(-1.8, -.88, 1.05), (1.8, -.88, 1.05), (1.8, .88, 1.05), (-1.8, .88, 1.05)]], YELLOW, "paint")
    for side in (-1., 1.):
        block(m, (-1.85, side * .84, 1.05), (1.85, side * .92, 1.2), YELLOW, "paint", .01)
        block(m, (side * 1.77, -.9, 1.05), (side * 1.87, .9, 1.2), YELLOW, "paint", .01)
        for x in (-.75, .0, .75):
            limb(m, [(x, side * .83, .1), (x * 1.3, side * .9, 1.06)], .04, "#c58f1a", "paint", (6, 4))
        for x in (-1.05, 1.05):
            m.cylinder((x, side * .94, .78), "Y", .05, .14, IRON, "metal", m.seg(14, 8))
        block(m, (side * .9, -.7, 0.), (side * 1.05, .7, .08), IRON, "metal")
    ball(m, (0., 0., 1.0), (1.7, .84, .38), RUBBLE, "concrete", (24, 12))
    for k in range(9):
        a, r = k * 2.4, .3 + .11 * k
        x, y = r * math.cos(a), r * .5 * math.sin(a)
        z = 1.34 - .22 * (x / 1.7) ** 2 - .2 * (y / .84) ** 2
        block(m, (x - .15, y - .09, z - .1), (x + .13, y + .08, z + .04), (CONCRETE, "#96543f", PLANK)[k % 3], "masonry", .012)
    limb(m, [(-.9, -.3, 1.2), (.4, .35, 1.6)], .045, PLANK, "wood", (6, 4))
    limb(m, [(.2, -.4, 1.2), (1.3, .1, 1.5)], .035, STEEL, "metal", (8, 5))


def light_tower(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-.75, -.45, .3), (.75, .45, .4), IRON, "metal", .01)
    tier_z(m, [(.4, -.7, .7, .42), (.44, -.72, .72, .44), (1.05, -.72, .72, .44), (1.15, -.66, .66, .38)], YELLOW, power=9., around=(40, 24))
    for side in (-1., 1.):
        m.cylinder((0., side * .54, .28), "Y", .28, .16, TYRE, "rubber", 8 if m.far else m.seg(26, 16))
        m.cylinder((0., side * .627, .28), "Y", .14, .02, PALE, "metal", m.seg(16, 10))
        for x in (-.6, .6):
            limb(m, [(x, side * .42, .36), (x * 1.5, side * .85, .32), (x * 1.5, side * .85, .04)], .03, IRON, "metal", (6, 4))
            m.cylinder((x * 1.5, side * .85, .02), "Z", .1, .04, IRON, "metal", m.seg(14, 8))
        for k in range(0 if m.far else 5):
            block(m, (-.5, side * .44, .55 + k * .08), (.1, side * .452, .58 + k * .08), IRON, "metal")
    for (z0, z1), r in zip(((.4, 2.9), (2.7, 4.7), (4.5, 6.3)), (.08, .06, .045)):
        post(m, .35, 0., z0, z1, r, STEEL, "galvanised", (16, 8))
    limb(m, [(.35, -.85, 6.3), (.35, .85, 6.3)], .035, IRON, "metal")
    for y in (-.66, -.22, .22, .66):
        skin(m, [[(.36, y - .19, 6.08), (.36, y + .19, 6.08), (.42, y + .19, 6.46), (.42, y - .19, 6.46)], [(.5, y - .2, 6.03), (.5, y + .2, 6.03), (.57, y + .2, 6.43), (.57, y - .2, 6.43)]], IRON, "metal")
        skin(m, [[(.5, y - .165, 6.06), (.5, y + .165, 6.06), (.565, y + .165, 6.4), (.565, y - .165, 6.4)], [(.52, y - .165, 6.055), (.52, y + .165, 6.055), (.585, y + .165, 6.395), (.585, y - .165, 6.395)]], "#fff1c8", "lamp")


def roller(m: Model, w: float, d: float, h: float) -> None:
    for x in (-1.15, 1.15):
        m.cylinder((x, 0., .5), "Y", .5, 1.2, STEEL, "metal", 12 if m.far else m.seg(44, 28))
        for side in (-1., 1.):
            limb(m, [(x, side * .66, .5), (x, side * .66, .95), (x * .6, side * .5, 1.02)], .055, YELLOW, "paint", (8, 5))
            m.cylinder((x, side * .625, .5), "Y", .2, .06, IRON, "metal", m.seg(20, 12))
    tier_z(m, [(.62, -.62, .62, .5), (.7, -.68, .68, .54), (1.05, -.72, .72, .54), (1.12, -.7, .7, .52)], YELLOW, power=8., around=(36, 22))
    block(m, (.35, -.5, 1.1), (1.5, .5, 1.42), YELLOW, "paint", .08)
    block(m, (-1.5, -.5, 1.05), (-.75, .5, 1.3), YELLOW, "paint", .08)
    for k in range(0 if m.far else 4):
        block(m, (1.49, -.38, 1.14 + k * .06), (1.515, .38, 1.17 + k * .06), IRON, "metal")
    block(m, (-.5, -.26, 1.12), (-.05, .26, 1.32), IRON, "fabric", .04)
    block(m, (-.64, -.26, 1.2), (-.46, .26, 1.78), IRON, "fabric", .05)
    limb(m, [(.42, 0., 1.4), (.2, 0., 1.68)], .025, IRON, "metal")
    lathe(m, (.18, 0., 1.7), (-.7, 0., .7), [(.15, -.012), (.175, -.012), (.175, .012), (.15, .012)], 8 if m.far else m.seg(24, 14), IRON, "plastic", loop=True)
    for side in (-1., 1.):
        limb(m, [(-.7, side * .48, 1.1), (-.7, side * .48, 2.5)], .03, IRON, "metal", (8, 5))
        limb(m, [(.5, side * .48, 1.4), (.45, side * .48, 2.5)], .03, IRON, "metal", (8, 5))
    block(m, (-.85, -.6, 2.5), (.65, .6, 2.58), YELLOW, "paint", .02)
    spun(m, (-.5, 0., 2.58), [(.08, 0.), (.08, .1), (.04, .14)], "#ff9e2c", "lamp", seg=(16, 10))


def works(name: str, size: tuple[float, float, float], build: Build, variant: str = "plant") -> Spec:
    return prop(name, FAMILY, size, build, variant)


SPECS = (
    works("works_tower_crane", (56.1, 4.4, 33.3), tower_crane), works("works_excavator", (6.88, 2.56, 3.16), excavator),
    works("works_scaffold", (6.24, 1.24, 6.4), scaffold, "site"), works("works_cabin", (6.1, 3.1, 2.92), cabin, "site"),
    works("works_generator", (3.9, 1.56, 1.96), generator), works("works_mixer", (1.36, .94, 1.55), mixer),
    works("works_skip", (3.74, 1.98, 1.62), skip, "site"), works("works_light_tower", (2., 1.9, 6.47), light_tower),
    works("works_roller", (3.3, 1.44, 2.72), roller),
)
