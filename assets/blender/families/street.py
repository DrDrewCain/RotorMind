"""Pavement and square furniture for the mapped cities."""
from __future__ import annotations

import math

from families.delivery import lathe
from form_kit import Build, arc, ball, block, leaves, limb, post, prop, skin, spun, tier_z
from minimac_kit import Model, Spec

IRON = "#262c30"
STEEL = "#8d979c"
PALE = "#c9ced0"
GLASS = "#3d5866"
OAK = "#9a6b40"
STONE = "#b9b2a2"
CONCRETE = "#a5a49d"
RED = "#b3302a"
GREEN = "#2c5f46"
BLUE = "#2a5c94"
YELLOW = "#e0a62a"
CREAM = "#e3dcc8"
BRONZE = "#5f7a68"
WATER = "#7fb4c4"
SOIL = "#4a3a2c"
LEAF = ("#4f7d3d", "#5d8c46", "#3f6d3a")
BLOOM = ("#d9483b", "#e8b23a", "#e9e4d6")
WARM = "#ffe7b0"
FAMILY = "street"


def bus_shelter(m: Model, w: float, d: float, h: float) -> None:
    for x in (-1.95, 1.95):
        for y in (.62, -.4):
            block(m, (x - .04, y - .04, 0.), (x + .04, y + .04, 2.4), IRON, "metal", .008)
        block(m, (x - .012, -.36, .25), (x + .012, .58, 2.2), GLASS, "glass")
    for k in range(3):
        block(m, (-1.88 + k * 1.27, .6, .25), (-.65 + k * 1.27, .624, 2.2), GLASS, "glass")
        block(m, (-1.93 + k * 1.27, .59, 2.2), (-.6 + k * 1.27, .65, 2.26), IRON, "metal")
    m.prism([(-.75, 2.4), (.72, 2.52), (.75, 2.62), (-.75, 2.5)], -2.12, 2.12, IRON, "metal", "X", .015)
    block(m, (-1.3, .16, .44), (.9, .5, .5), OAK, "wood", .015)
    for x in (-1.05, -.2, .65):
        block(m, (x - .03, .2, 0.), (x + .03, .46, .44), IRON, "metal")
    block(m, (1.28, .5, .5), (1.86, .59, 1.95), CREAM, "label", .01)
    block(m, (1.36, .49, 1.3), (1.78, .505, 1.85), BLUE, "label")
    post(m, 2.05, -.62, 0., 2.95, .035, STEEL, "metal")
    block(m, (1.8, -.65, 2.42), (2.3, -.6, 2.96), BLUE, "label", .015)
    block(m, (1.88, -.66, 2.6), (2.22, -.645, 2.84), CREAM, "label")
    block(m, (1.91, -.665, 2.71), (2.19, -.655, 2.81), BLUE, "label")
    for x in (1.96, 2.14):
        block(m, (x - .03, -.66, 2.55), (x + .03, -.645, 2.61), CREAM, "label")


def hydrant(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(.17, 0.), (.17, .04), (.12, .06), (.115, .48), (.15, .5), (.15, .54), (.125, .56), (.12, .62), (.08, .69), (.04, .72), (.035, .77)], RED, "paint")
    for side in (-1., 1.):
        spun(m, (side * .1, 0., .42), [(.06, 0.), (.06, .05), (.075, .055), (.075, .09), (.03, .1), (.03, .13)], YELLOW, "paint", (side, 0., 0.), (20, 10))
    spun(m, (0., -.1, .36), [(.08, 0.), (.08, .05), (.098, .055), (.098, .1), (.035, .11), (.035, .15)], YELLOW, "paint", (0., -1., 0.), (24, 12))
    for k in range(0 if m.far else 6):
        a = math.tau * k / 6
        m.cylinder((.135 * math.cos(a), .135 * math.sin(a), .53), "Z", .014, .05, STEEL, "metal", 6)


def post_box(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(.25, 0.), (.25, .14), (.225, .16), (.225, 1.32), (.265, 1.35), (.27, 1.42), (.2, 1.5), (.08, 1.55)], RED, "paint", seg=(40, 24))
    block(m, (-.13, -.235, 1.14), (.13, -.2, 1.19), IRON, "plastic")
    block(m, (-.15, -.24, 1.2), (.15, -.18, 1.23), RED, "paint", .006)
    block(m, (-.08, -.236, .86), (.08, -.2, 1.06), CREAM, "label", .004)
    block(m, (-.12, -.232, .3), (.12, -.19, .8), "#a42a25", "paint", .01)
    spun(m, (0., 0., 0.), [(.27, 0.), (.27, .1), (.24, .12)], IRON, "paint", seg=(40, 24))


def signal_mast(m: Model, w: float, d: float, h: float) -> None:
    post(m, -2.2, 0., 0., 5.6, .09, IRON, "paint")
    post(m, -2.2, 0., 0., .5, .15, IRON, "paint")
    limb(m, [(-2.2, 0., 5.2), (-1.7, 0., 5.5), (2.25, 0., 5.62)], [.07, .06, .04], IRON, "paint")
    for x, z in ((2.1, 5.55), (.3, 5.52), (-2.2, 3.4)):
        head(m, x, -.12, z)
    block(m, (-2.34, -.2, 2.2), (-2.06, -.08, 2.55), IRON, "plastic", .02)
    block(m, (-2.29, -.215, 2.25), (-2.11, -.19, 2.5), "#e6872a", "glow")
    block(m, (-2.28, -.16, 1.0), (-2.12, -.07, 1.2), YELLOW, "paint", .015)


def head(m: Model, x: float, y: float, z: float) -> None:
    block(m, (x - .2, y - .16, z - .98), (x + .2, y + .06, z + .06), IRON, "plastic", .03)
    for k, color in enumerate((RED, "#e39a25", "#36a35c")):
        at = z - .14 - k * .32
        m.cylinder((x, y - .17, at), "Y", .11, .03, color, "glow", 6 if m.far else m.seg(20, 12))
        if not m.far:
            limb(m, arc((x, y - .195, at), .135, .25, math.pi - .25, 6), .014, IRON, "plastic", (6, 4))


def sign_gantry(m: Model, w: float, d: float, h: float) -> None:
    for x in (-5., 5.):
        for y in (-.35, .35):
            post(m, x, y, 0., 6.3, .1, STEEL, "galvanised", (14, 8))
        block(m, (x - .35, -.6, 0.), (x + .35, .6, .35), CONCRETE, "concrete", .03)
        for k in range(5):
            z = .8 + k * 1.1
            limb(m, [(x, -.35, z), (x, .35, z + (1.0 if k % 2 else .0))], .03, STEEL, "galvanised", (6, 5))
    for y in (-.35, .35):
        for z in (5.7, 6.4):
            limb(m, [(-5.1, y, z), (5.1, y, z)], .055, STEEL, "galvanised", (8, 6))
        for k in range(12):
            x = -5. + k * 10. / 12
            up = k % 2 == 0
            limb(m, [(x, y, 5.7 if up else 6.4), (x + 10. / 12, y, 6.4 if up else 5.7)], .028, STEEL, "galvanised", (5, 4))
    for x, half in ((-2.6, 1.9), (2.3, 1.7)):
        block(m, (x - half, -.52, 5.1), (x + half, -.45, 7.), GREEN, "label", .02)
        for z, reach in ((6.45, .8), (6.0, .6), (5.55, .7)):
            block(m, (x - half + .25, -.53, z), (x - half + .25 + 2 * half * reach * .7, -.51, z + .2), CREAM, "label")
        m.prism([(x + half - .5, 5.35), (x + half - .36, 5.35), (x + half - .36, 6.1), (x + half - .2, 6.1), (x + half - .43, 6.5), (x + half - .66, 6.1), (x + half - .5, 6.1)],
                -.53, -.51, CREAM, "label", "Y")


def slat_bench(m: Model, w: float, d: float, h: float) -> None:
    for x in (-.78, .78):
        limb(m, [(x, -.24, 0.), (x, -.2, .36), (x, -.02, .4), (x, .14, .42), (x, .26, .84)], .026, IRON, "metal", (12, 6))
        limb(m, [(x, .14, .42), (x, .26, 0.)], .026, IRON, "metal", (12, 6))
        limb(m, [(x, -.24, .4), (x, -.24, .62), (x, .0, .65), (x, .2, .64)], .02, IRON, "metal", (12, 6))
    for k in range(4):
        y = -.24 + k * .11
        block(m, (-.92, y, .42), (.92, y + .085, .455), OAK, "wood", .008)
    for k in range(3):
        y, z = .165 + k * .034, .54 + k * .12
        block(m, (-.92, y, z), (.92, y + .03, z + .09), OAK, "wood", .008)


def ring_bench(m: Model, w: float, d: float, h: float) -> None:
    lathe(m, (0., 0., 0.), (0., 0., 1.), [(.86, .4), (1.3, .4), (1.3, .46), (.86, .46)], 12 if m.far else m.seg(48, 28), OAK, "wood", loop=True)
    for k in range(8):
        a = math.tau * k / 8
        c, s = math.cos(a), math.sin(a)
        limb(m, [(1.22 * c, 1.22 * s, 0.), (1.18 * c, 1.18 * s, .4)], .028, IRON, "metal", (8, 5))
        limb(m, [(.92 * c, .92 * s, 0.), (.92 * c, .92 * s, .4)], .028, IRON, "metal", (8, 5))
    lathe(m, (0., 0., 0.), (0., 0., 1.), [(.5, 0.), (.74, 0.), (.74, .1), (.5, .1)], 12 if m.far else m.seg(40, 24), STONE, "masonry", loop=True)
    spun(m, (0., 0., 0.), [(.5, 0.), (.5, .06)], SOIL, "concrete", seg=(24, 16))
    limb(m, [(0., 0., 0.), (.03, .02, 1.2), (-.02, 0., 2.3)], [.13, .1, .07], "#6b5138", "wood", (14, 8))
    for k, (x, y, z, r) in enumerate(((0., 0., 3.1, 1.05), (.55, .25, 2.75, .72), (-.5, -.3, 2.8, .75), (-.1, .5, 3.5, .7))):
        leaves(m, (x, y, z), (r, r, r * .82), LEAF[k % 3], k + 3, (18, 10))


def litter_bin(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(.2, 0.), (.2, .06), (.25, .08), (.27, .78), (.29, .8), (.29, .84), (.25, .85)], IRON, "metal", seg=(32, 20))
    count = 0 if m.far else 14
    for k in range(count):
        a = math.tau * k / count
        c, s = math.cos(a), math.sin(a)
        limb(m, [(.262 * c, .262 * s, .1), (.284 * c, .284 * s, .78)], .017, OAK, "wood", (6, 4))
    for k in range(3):
        a = math.tau * k / 3
        limb(m, [(.23 * math.cos(a), .23 * math.sin(a), .84), (.23 * math.cos(a), .23 * math.sin(a), 1.02)], .014, IRON, "metal", (6, 4))
    spun(m, (0., 0., 1.), [(.31, 0.), (.31, .03), (.2, .1), (.05, .13)], IRON, "metal", seg=(32, 20))


def recycling(m: Model, w: float, d: float, h: float) -> None:
    for k, color in enumerate((GREEN, BLUE, YELLOW)):
        x = -1.25 + k * 1.25
        tier_z(m, [(0., x - .5, x + .5, .5), (.05, x - .54, x + .54, .54), (.95, x - .56, x + .56, .56), (1.3, x - .46, x + .46, .46), (1.46, x - .24, x + .24, .24)],
               color, "plastic", 4., around=(36, 20))
        m.cylinder((x, -.51, 1.08), "Y", .15, .1, IRON, "rubber", 8 if m.far else m.seg(24, 14))
        block(m, (x - .26, -.572, .4), (x + .26, -.53, .78), CREAM, "label", .01)
        limb(m, [(x, 0., 1.44), (x, 0., 1.6)], .05, STEEL, "metal", (10, 6))


def bollards(m: Model, w: float, d: float, h: float) -> None:
    for k in range(4):
        x = -1.8 + k * 1.2
        spun(m, (x, 0., 0.), [(.11, 0.), (.11, .08), (.075, .11), (.06, .7), (.085, .73), (.085, .78), (.06, .81), (.07, .88), (.045, .95)], IRON, "paint", seg=(24, 12))
        if k == 3:
            continue
        dip = [(x + 1.2 * t, 0., .76 - .22 * math.sin(math.pi * t)) for t in (i / 6 for i in range(7))]
        limb(m, dip, .018, STEEL, "metal", (8, 5))


def kiosk(m: Model, w: float, d: float, h: float) -> None:
    n = 8
    ring = lambda r, z: [(r * math.cos(math.tau * (k + .5) / n), r * math.sin(math.tau * (k + .5) / n), z) for k in range(n)]
    skin(m, [ring(1.3, 0.), ring(1.3, .1)], CONCRETE, "concrete")
    skin(m, [ring(1.2, .1), ring(1.2, 2.3)], GREEN, "paint")
    skin(m, [ring(1.62, 2.3), ring(1.62, 2.42)], GREEN, "paint")
    skin(m, [ring(1.5, 2.42), ring(.95, 2.8), ring(.3, 3.05), ring(.12, 3.1)], BRONZE, "metal")
    ball(m, (0., 0., 3.2), (.12, .12, .12), YELLOW, "metal", (16, 10))
    apothem = 1.2 * math.cos(math.pi / 8)
    for k in range(n):
        a = math.tau * k / n
        c, s = math.cos(a), math.sin(a)
        front = k in (5, 6, 7)
        panel = [(apothem * c - u * s, apothem * s + u * c) for u in (-.34, .34)]
        out = [(x + .02 * c, y + .02 * s) for x, y in panel]
        m.prism([panel[0], panel[1], out[1], out[0]], 1. if front else .4, 2.05, GLASS if front else CREAM, "glass" if front else "label")
        if front:
            shelf = [(x + .28 * c, y + .28 * s) for x, y in panel]
            m.prism([panel[0], panel[1], shelf[1], shelf[0]], .92, .97, OAK, "wood")


def phone_box(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-.46, -.46, 0.), (.46, .46, .12), IRON, "paint", .01)
    for x in (-.4, .4):
        for y in (-.4, .4):
            block(m, (x - .055, y - .055, .1), (x + .055, y + .055, 2.2), RED, "paint", .012)
    block(m, (-.37, -.37, .1), (.37, .37, .5), RED, "paint")
    block(m, (-.36, -.36, .5), (.36, .36, 2.1), GLASS, "glass")
    for face in range(4):
        c, s = (1, 0, -1, 0)[face], (0, 1, 0, -1)[face]
        for z in ((1.0, 1.5) if m.far else (.78, 1.04, 1.3, 1.56, 1.82)):
            block(m, (c * .365 - abs(s) * .36, s * .365 - abs(c) * .36, z), (c * .385 + abs(s) * .36, s * .385 + abs(c) * .36, z + .03), RED, "paint")
        for u in (-.12, .12):
            block(m, (c * .365 - s * u - abs(s) * .012, s * .365 + c * u - abs(c) * .012, .5), (c * .385 - s * u + abs(s) * .012, s * .385 + c * u + abs(c) * .012, 2.1), RED, "paint")
        block(m, (c * .44 - abs(s) * .34, s * .44 - abs(c) * .34, 2.18), (c * .462 + abs(s) * .34, s * .462 + abs(c) * .34, 2.3), CREAM, "lamp")
    block(m, (-.45, -.45, 2.1), (.45, .45, 2.36), RED, "paint", .02)
    tier_z(m, [(2.36, -.44, .44, .44), (2.44, -.38, .38, .38), (2.52, -.22, .22, .22), (2.55, -.08, .08, .08)], RED, power=5., around=(28, 16))


def cafe_chair(m: Model, x: float, y: float, turn: float, color: str) -> None:
    c, s = math.cos(turn), math.sin(turn)
    at = lambda u, v, z: (x + u * c - v * s, y + u * s + v * c, z)
    m.cylinder((x, y, .45), "Z", .2, .03, color, "plastic", 6 if m.far else m.seg(20, 12))
    for u, v in ((.13, .13), (.13, -.13), (-.13, .13), (-.13, -.13)):
        limb(m, [at(u, v, .44), at(u * 1.45, v * 1.45, 0.)], .011, IRON, "metal", (6, 4))
    limb(m, [at(-.17, -.14, .44), at(-.23, -.15, .84), at(-.26, 0., .9), at(-.23, .15, .84), at(-.17, .14, .44)], .012, IRON, "metal", (6, 4))
    skin(m, [[at(-.215, -.14, .66), at(-.215, .14, .66), at(-.235, .14, .66), at(-.235, -.14, .66)], [at(-.24, -.14, .84), at(-.24, .14, .84), at(-.26, .14, .84), at(-.26, -.14, .84)]], color, "plastic")


def cafe_set(m: Model, w: float, d: float, h: float) -> None:
    m.cylinder((0., 0., .73), "Z", .36, .03, CREAM, "masonry", 10 if m.far else m.seg(32, 20))
    limb(m, [(0., 0., .02), (0., 0., .72)], .028, IRON, "metal")
    spun(m, (0., 0., 0.), [(.22, 0.), (.22, .015), (.04, .05)], IRON, "metal", seg=(24, 14))
    for k in range(3):
        a = math.tau * k / 3 + .4
        cafe_chair(m, .66 * math.cos(a), .66 * math.sin(a), a + math.pi, GREEN)
    if not m.far:
        for x, y in ((.12, .1), (-.14, -.06)):
            spun(m, (x, y, .745), [(.022, 0.), (.032, .07), (.026, .068)], CREAM, "plastic", seg=(14, 10))


def parasol(m: Model, w: float, d: float, h: float) -> None:
    count = 8
    for k in range(count):
        a0, a1 = math.tau * k / count, math.tau * (k + 1) / count
        rows = []
        for r, z in ((.05, 2.72), (.8, 2.5), (1.5, 2.14)):
            rows.append([(r * math.cos(a0), r * math.sin(a0), z), (r * math.cos(a1), r * math.sin(a1), z),
                         (r * math.cos(a1), r * math.sin(a1), z - .025), (r * math.cos(a0), r * math.sin(a0), z - .025)])
        skin(m, rows, RED if k % 2 else CREAM, "fabric")
        limb(m, [(.05 * math.cos(a0), .05 * math.sin(a0), 2.2), (.8 * math.cos(a0), .8 * math.sin(a0), 2.46)], .01, OAK, "wood", (5, 4))
    limb(m, [(0., 0., .05), (0., 0., 2.8)], .03, OAK, "wood")
    ball(m, (0., 0., 2.82), (.05, .05, .06), OAK, "wood", (12, 8))
    spun(m, (0., 0., 0.), [(.32, 0.), (.32, .06), (.08, .12), (.05, .3)], CONCRETE, "concrete", seg=(28, 16))
    lathe(m, (0., 0., 0.), (0., 0., 1.), [(.045, .9), (.55, .9), (.55, .94), (.045, .94)], 10 if m.far else m.seg(32, 20), OAK, "wood", loop=True)


def planter(m: Model, w: float, d: float, h: float) -> None:
    for y in (-.3, .27):
        for k in range(4):
            block(m, (-.92, y, .06 + k * .13), (.92, y + .03, .175 + k * .13), OAK, "wood", .006)
    for x in (-.92, .89):
        block(m, (x, -.28, .06), (x + .03, .28, .575), OAK, "wood", .006)
        for y in (-.32, .26):
            block(m, (x - .02, y, 0.), (x + .05, y + .06, .62), "#7d5633", "wood", .008)
    block(m, (-.9, -.28, .4), (.9, .28, .5), SOIL, "concrete")
    for k in range(5):
        x = -.7 + k * .35
        leaves(m, (x, .03 * (-1) ** k, .62 + .05 * (k % 2)), (.24, .24, .22), LEAF[k % 3], k + 1, (12, 8))
        for j in range(0 if m.far else 3):
            a = j * 2.1 + k
            ball(m, (x + .13 * math.cos(a), .13 * math.sin(a), .8 + .05 * (k % 2)), (.045, .045, .04), BLOOM[(j + k) % 3], "foliage", (12, 7))


def bowl_planter(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(.3, 0.), (.28, .06), (.34, .16), (.58, .42), (.68, .62), (.7, .68), (.62, .68), (.58, .6)], STONE, "masonry", seg=(40, 24))
    spun(m, (0., 0., .56), [(.6, 0.), (.6, .05)], SOIL, "concrete", seg=(24, 16))
    limb(m, [(0., 0., .6), (.02, 0., 1.05)], [.05, .035], "#6b5138", "wood")
    if m.far:
        spun(m, (0., 0., 1.15), [(.42, 0.), (.38, .18), (.03, 1.6)], LEAF[0], "foliage")
    for k in range(0 if m.far else 5):
        z, r = 1.15 + .3 * k, .06 * k
        spun(m, (0., 0., z), [(.42 - r, 0.), (.38 - r, .18), (.12, .36), (.03, .4)], LEAF[0], "foliage", seg=(18, 11))
    for k in range(0 if m.far else 9):
        a = math.tau * k / 9
        ball(m, (.5 * math.cos(a), .5 * math.sin(a), .67), (.09, .09, .08), BLOOM[k % 3], "foliage", (12, 8))


def cycle_rack(m: Model, w: float, d: float, h: float) -> None:
    for k in range(5):
        x = -1.6 + k * .8
        points = [(x, -.35, 0.), (x, -.35, .55)] + arc((x, 0., .55), .35, math.pi, 0., 6, "YZ") + [(x, .35, 0.)]
        limb(m, points, .025, PALE, "metal", (12, 7))
        for y in (-.35, .35):
            m.cylinder((x, y, .008), "Z", .07, .016, STEEL, "metal", 6 if m.far else m.seg(16, 10))
    block(m, (-1.66, -.4, 0.), (1.66, -.36, .012), STEEL, "metal")


def ev_charger(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-.32, -.24, 0.), (.32, .24, .1), CONCRETE, "concrete", .015)
    tier_z(m, [(.1, -.25, .25, .17), (.14, -.26, .26, .18), (1.62, -.26, .26, .18), (1.7, -.22, .22, .14)], PALE, "plastic", 6., around=(32, 18))
    block(m, (-.18, -.196, 1.16), (.18, -.17, 1.5), IRON, "plastic", .012)
    block(m, (-.15, -.202, 1.24), (.15, -.19, 1.46), "#7fe0c0", "glow")
    block(m, (-.262, -.186, .3), (-.2, .186, 1.6), "#2f9c6a", "paint", .006)
    for side in (-1., 1.):
        x = side * .3
        block(m, (side * .255, -.08, .9), (side * .34, .06, 1.1), IRON, "plastic", .015)
        limb(m, [(x, -.05, .92), (side * .4, -.14, .5), (side * .38, -.18, .24), (side * .3, -.18, .3), (side * .27, -.14, .7)], .02, IRON, "rubber", (10, 6))
        limb(m, [(x, -.02, 1.06), (side * .34, -.14, 1.1)], .032, IRON, "plastic", (12, 6))


def street_clock(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(.3, 0.), (.3, .12), (.2, .16), (.18, .5), (.22, .54), (.12, .62), (.075, .8), (.06, 2.9), (.1, 2.94), (.1, 3.), (.05, 3.06), (.05, 3.2)], GREEN, "paint", seg=(28, 14))
    m.cylinder((0., 0., 3.62), "Y", .46, .26, GREEN, "paint", 12 if m.far else m.seg(40, 28), bevel=0. if m.far else .02)
    for side in (-1., 1.):
        m.cylinder((0., side * .135, 3.62), "Y", .39, .02, CREAM, "lamp", 12 if m.far else m.seg(40, 28))
        y0, y1 = sorted((side * .147, side * .156))
        m.prism([(-.018, 3.6), (.018, 3.6), (.012, 3.92), (-.012, 3.92)], y0, y1, IRON, "plastic", "Y")
        m.prism([(-.02, 3.64), (.0, 3.6), (.22, 3.72), (.21, 3.745)], y0, y1, IRON, "plastic", "Y")
        for k in range(0 if m.far else 12):
            a = math.tau * k / 12
            block(m, (.33 * math.cos(a) - .014, y0, 3.62 + .33 * math.sin(a) - .014), (.33 * math.cos(a) + .014, y1, 3.62 + .33 * math.sin(a) + .014), IRON, "plastic")
    spun(m, (0., 0., 4.05), [(.12, 0.), (.09, .06), (.03, .12), (.03, .2), (.0, .32)], YELLOW, "metal", seg=(18, 10))


def fountain(m: Model, w: float, d: float, h: float) -> None:
    wall = [(1.95, 0.), (2.2, 0.), (2.2, .42), (2.26, .44), (2.26, .52), (1.9, .52), (1.9, .44), (1.95, .42)]
    lathe(m, (0., 0., 0.), (0., 0., 1.), wall, 14 if m.far else m.seg(56, 36), STONE, "masonry", loop=True)
    spun(m, (0., 0., 0.), [(2., 0.), (2., .34)], WATER, "glass", seg=(48, 30))
    spun(m, (0., 0., .3), [(.42, 0.), (.4, .1), (.2, .2), (.16, .75), (.3, .9), (.9, 1.08), (1.02, 1.18), (1.02, 1.24), (.9, 1.2)], STONE, "masonry", seg=(44, 26))
    spun(m, (0., 0., 1.42), [(.88, 0.), (.88, .06)], WATER, "glass", seg=(32, 20))
    spun(m, (0., 0., 1.46), [(.16, 0.), (.1, .1), (.09, .5), (.2, .6), (.48, .7), (.54, .76), (.5, .8)], STONE, "masonry", seg=(32, 18))
    spun(m, (0., 0., 2.22), [(.45, 0.), (.45, .04)], WATER, "glass", seg=(24, 16))
    spun(m, (0., 0., 2.24), [(.05, 0.), (.08, .2), (.03, .5), (.0, .62)], "#cfe6ea", "glass", seg=(16, 10))
    for k in range(6 if m.far else 10):
        a = math.tau * k / (6 if m.far else 10)
        c, s = math.cos(a), math.sin(a)
        limb(m, [(.98 * c, .98 * s, 1.54), (1.18 * c, 1.18 * s, 1.36), (1.3 * c, 1.3 * s, .9), (1.36 * c, 1.36 * s, .34)], [.02, .03, .035, .05], "#cfe6ea", "glass", (6, 4))


def statue(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1., -.8, 0.), (1., .8, .22), STONE, "masonry", .02)
    block(m, (-.72, -.56, .22), (.72, .56, 1.7), STONE, "masonry", .02)
    block(m, (-.82, -.66, 1.7), (.82, .66, 1.86), STONE, "masonry", .03)
    block(m, (-.42, -.575, .8), (.42, -.55, 1.25), "#7c6a3c", "metal", .008)
    for side in (-1., 1.):
        limb(m, [(side * .13, -.02 - .06 * side, 1.86), (side * .12, 0., 2.3), (side * .1, 0., 2.75)], [.085, .08, .12], BRONZE, "metal", (14, 8))
        ball(m, (side * .13, -.08 - .06 * side, 1.9), (.07, .14, .05), BRONZE, "metal", (12, 8))
    tier_z(m, [(2.4, -.24, .24, .2), (2.7, -.2, .2, .15), (3.1, -.25, .25, .17), (3.35, -.25, .25, .15), (3.45, -.1, .1, .09)], BRONZE, "metal", 2.4, around=(24, 14))
    ball(m, (0., -.02, 3.66), (.115, .13, .16), BRONZE, "metal", (18, 12))
    skin(m, [[(-.24, .1, 3.36), (.24, .1, 3.36), (.24, .16, 3.36), (-.24, .16, 3.36)], [(-.34, .2, 2.7), (.34, .2, 2.7), (.34, .27, 2.7), (-.34, .27, 2.7)],
              [(-.38, .3, 2.0), (.38, .3, 2.0), (.38, .36, 2.0), (-.38, .36, 2.0)]], BRONZE, "metal")
    limb(m, [(-.26, 0., 3.3), (-.4, -.06, 3.0), (-.28, -.24, 2.86)], [.07, .06, .05], BRONZE, "metal")
    block(m, (-.36, -.36, 2.76), (-.12, -.2, 3.04), BRONZE, "metal", .01)
    limb(m, [(.26, 0., 3.3), (.44, -.12, 3.5), (.56, -.3, 3.85)], [.07, .055, .04], BRONZE, "metal")


def pay_station(m: Model, w: float, d: float, h: float) -> None:
    post(m, 0., 0., 0., .9, .07, IRON, "paint")
    spun(m, (0., 0., 0.), [(.14, 0.), (.14, .02), (.08, .05)], IRON, "paint", seg=(20, 12))
    m.prism([(-.14, .85), (.13, .85), (.13, 1.62), (-.03, 1.62), (-.14, 1.4)], -.17, .17, BLUE, "paint", "X", .02)
    block(m, (-.11, -.15, 1.06), (.11, -.135, 1.2), PALE, "metal", .004)
    block(m, (-.1, -.15, .92), (.1, -.13, .98), IRON, "plastic")
    skin(m, [[(-.12, -.142, 1.4), (.12, -.142, 1.4), (.12, -.125, 1.4), (-.12, -.125, 1.4)], [(-.12, -.055, 1.575), (.12, -.055, 1.575), (.12, -.035, 1.575), (-.12, -.035, 1.575)]], "#9ed8c4", "glow")
    limb(m, [(0., .05, 1.6), (0., .05, 1.95)], .02, STEEL, "metal")
    skin(m, [[(-.2, -.12, 1.9), (.2, -.12, 1.9), (.2, -.12, 1.925), (-.2, -.12, 1.925)], [(-.2, .2, 2.06), (.2, .2, 2.06), (.2, .2, 2.085), (-.2, .2, 2.085)]], "#26384c", "glass")


def finger_post(m: Model, w: float, d: float, h: float) -> None:
    post(m, 0., 0., 0., 2.9, .05, IRON, "paint")
    spun(m, (0., 0., 0.), [(.16, 0.), (.16, .05), (.08, .14)], IRON, "paint", seg=(20, 12))
    ball(m, (0., 0., 2.96), (.08, .08, .09), YELLOW, "metal", (16, 10))
    for turn, z, color in ((.2, 2.68, GREEN), (1.9, 2.44, BLUE), (3.5, 2.2, "#7a4a2a"), (4.8, 2.68, GREEN)):
        c, s = math.cos(turn), math.sin(turn)
        outline = [(.05, 0.), (.72, 0.), (.84, .09), (.72, .18), (.05, .18)]
        side = [[(u * c - t * s, u * s + t * c, z + v) for u, v in outline] for t in (-.014, .014)]
        skin(m, side, color, "label")
        for t in (-.017, .017):
            row = [(.14, .07), (.6, .07), (.6, .11), (.14, .11)]
            skin(m, [[(u * c - q * s, u * s + q * c, z + v) for u, v in row] for q in (t, t * .8)], CREAM, "label")


def info_totem(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-.52, -.18, 0.), (.52, .18, .08), CONCRETE, "concrete", .01)
    block(m, (-.44, -.09, .08), (.44, .09, 2.5), IRON, "metal", .02)
    for side in (-1., 1.):
        y0, y1 = sorted((side * .088, side * .1))
        m.box((-.38, y0, .95), (.38, y1, 2.05), CREAM, "label")
        m.box((-.38, y0, 2.14), (.38, y1, 2.4), YELLOW, "label")
        if m.far:
            continue
        z0, z1 = sorted((side * .098, side * .104))
        for points in ([(-.3, 1.05), (-.22, 1.05), (.1, 1.95), (.02, 1.95)], [(-.34, 1.5), (.34, 1.62), (.34, 1.68), (-.34, 1.56)]):
            m.prism(points, z0, z1, STEEL, "label", "Y")
        m.prism([(.08, 1.1), (.32, 1.1), (.32, 1.42), (.18, 1.44)], z0, z1, "#7fa66a", "label", "Y")
        m.cylinder((-.05, side * .104, 1.42), "Y", .04, .012, RED, "label", 12)


def drinking_fountain(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(.26, 0.), (.26, .08), (.15, .14), (.13, .7), (.2, .78), (.32, .88), (.34, .94), (.29, .94), (.2, .86)], "#4c6f7a", "paint", seg=(32, 18))
    spun(m, (0., 0., .86), [(.24, 0.), (.24, .015)], PALE, "metal", seg=(24, 14))
    limb(m, [(.16, .1, .87), (.15, .1, 1.02), (.08, .04, 1.05)], .016, PALE, "metal", (10, 6))
    limb(m, [(.08, .04, 1.05), (.0, -.02, 1.08), (-.08, -.08, .9)], .008, "#cfe6ea", "glass", (8, 4))
    limb(m, [(0., .12, .6), (0., .24, .7), (0., .24, 1.4)], .035, "#4c6f7a", "paint")
    limb(m, [(0., .24, 1.36), (0., .1, 1.42), (0., .06, 1.32)], .018, PALE, "metal", (10, 6))
    spun(m, (.3, -.16, 0.), [(.13, 0.), (.12, .05), (.15, .09), (.12, .085)], STEEL, "metal", seg=(20, 12))


def parcel_lockers(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.6, -.3, 0.), (1.6, .3, .1), CONCRETE, "concrete", .01)
    block(m, (-1.55, -.28, .1), (1.55, .28, 2.05), YELLOW, "paint", .02)
    m.prism([(-.62, 2.12), (.36, 2.28), (.36, 2.36), (-.62, 2.2)], -1.68, 1.68, IRON, "metal", "X", .01)
    columns = [(-1.5, .5, (4 if m.far else 6)), (-.98, .5, 3 if m.far else 4), (.46, .5, 3 if m.far else 4), (.98, .5, 4 if m.far else 6)]
    for x, width, count in columns:
        pitch = 1.84 / count
        for k in range(count):
            z = .16 + k * pitch
            block(m, (x + .01, -.296, z + .015), (x + width - .01, -.27, z + pitch - .015), CREAM, "paint", .004)
            if not m.far:
                block(m, (x + width - .07, -.302, z + pitch * .45), (x + width - .04, -.29, z + pitch * .6), IRON, "plastic")
    block(m, (-.44, -.3, .9), (.42, -.27, 1.95), IRON, "plastic", .01)
    block(m, (-.26, -.306, 1.35), (.24, -.29, 1.75), "#8fd0e8", "glow")
    block(m, (-.2, -.306, 1.08), (.18, -.29, 1.22), STEEL, "metal")


def flagpole(m: Model, w: float, d: float, h: float) -> None:
    spun(m, (0., 0., 0.), [(.5, 0.), (.5, .2), (.3, .22), (.3, .4), (.1, .44)], STONE, "masonry", seg=(32, 20))
    m.cylinder((0., 0., 4.2), "Z", .06, 7.6, PALE, "metal", 6 if m.far else m.seg(18, 10), top=.035)
    ball(m, (0., 0., 8.06), (.09, .09, .09), YELLOW, "metal", (16, 10))
    steps = 5 if m.far else m.seg(20, 10)
    bands = ((7.8, 7.4, BLUE), (7.4, 7., CREAM), (7., 6.6, YELLOW))
    for top, low, color in bands:
        rows = []
        for i in range(steps + 1):
            t = i / steps
            y = .16 * math.sin(t * 7.) * t
            drop = .12 * t * t
            rows.append([(.05 + 1.9 * t, y - .01, top - drop), (.05 + 1.9 * t, y + .01, top - drop), (.05 + 1.9 * t, y + .01, low - drop), (.05 + 1.9 * t, y - .01, low - drop)])
        skin(m, rows, color, "fabric")


def market_stall(m: Model, w: float, d: float, h: float) -> None:
    for x in (-1.35, 1.35):
        limb(m, [(x, -.8, 0.), (x, -.8, 2.15)], .03, OAK, "wood", (8, 5))
        limb(m, [(x, .8, 0.), (x, .8, 2.55)], .03, OAK, "wood", (8, 5))
    stripes = 8
    for k in range(stripes):
        x0, x1 = -1.6 + 3.2 * k / stripes, -1.6 + 3.2 * (k + 1) / stripes
        rows = [[(x0, y, z), (x1, y, z), (x1, y, z - .03), (x0, y, z - .03)] for y, z in ((.98, 2.6), (.8, 2.62), (-1.05, 2.12), (-1.1, 1.92))]
        skin(m, rows, GREEN if k % 2 else CREAM, "fabric")
    skin(m, [[(-1.4, -.75, .72), (1.4, -.75, .72), (1.4, -.75, .78), (-1.4, -.75, .78)], [(-1.4, .3, .95), (1.4, .3, .95), (1.4, .3, 1.01), (-1.4, .3, 1.01)]], OAK, "wood")
    block(m, (-1.35, -.72, 0.), (1.35, -.68, .72), "#b98d5c", "wood")
    for x in (-1.35, 1.3):
        block(m, (x, -.7, 0.), (x + .05, .3, .74), "#b98d5c", "wood")
    fruit = ("#d9482f", "#e08a26", "#7fa33c", "#d8b93a", "#8a3a2a")
    for k in range(5):
        x = -1.12 + k * .56
        block(m, (x - .25, -.6, .84), (x + .25, .2, .98), "#b98d5c", "wood", .008)
        for i in range(2 if m.far else 3):
            for j in range(2 if m.far else 4):
                ball(m, (x - .15 + i * (.3 if m.far else .15), -.5 + j * (.45 if m.far else .19), .98 + .02 * ((i + j) % 2)), (.075, .085, .07), fruit[k], "foliage", (8, 5))


def utility_cabinet(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-.62, -.24, 0.), (.62, .24, .08), CONCRETE, "concrete", .01)
    block(m, (-.58, -.2, .08), (.58, .2, 1.28), "#5e7a66", "paint", .015)
    m.prism([(-.25, 1.28), (.25, 1.28), (.25, 1.32), (0., 1.4), (-.25, 1.32)], -.63, .63, "#546d5b", "paint", "X", .01)
    for side in (-1., 1.):
        x0, x1 = sorted((side * .01, side * .54))
        block(m, (x0, -.212, .16), (x1, -.19, 1.2), "#668370", "paint", .006)
        for k in range(0 if m.far else 5):
            block(m, (x0 + .08, -.22, .92 + k * .045), (x1 - .08, -.208, .94 + k * .045), IRON, "metal")
    block(m, (.04, -.225, .62), (.07, -.2, .78), PALE, "metal", .004)
    m.prism([(.2, .4), (.4, .4), (.3, .58)], -.218, -.206, YELLOW, "label", "Y")


def item(name: str, size: tuple[float, float, float], build: Build, variant: str = "furniture") -> Spec:
    return prop(name, FAMILY, size, build, variant)


SPECS = (
    item("street_bus_shelter", (4.42, 1.5, 3.04), bus_shelter), item("street_hydrant", (.46, .42, .77), hydrant),
    item("street_post_box", (.54, .54, 1.55), post_box), item("street_signal_mast", (4.7, .47, 5.66), signal_mast),
    item("street_sign_gantry", (10.7, 1.2, 7.), sign_gantry), item("street_slat_bench", (1.84, .58, .88), slat_bench),
    item("street_ring_bench", (2.6, 2.6, 4.07), ring_bench), item("street_litter_bin", (.62, .62, 1.13), litter_bin),
    item("street_recycling_bank", (3.62, 1.12, 1.6), recycling), item("street_chain_bollards", (3.82, .22, .95), bollards),
    item("street_kiosk", (3., 3., 3.32), kiosk), item("street_phone_box", (.92, .92, 2.55), phone_box),
    item("street_cafe_set", (1.72, 1.6, .91), cafe_set), item("street_parasol_table", (3., 3., 2.88), parasol),
    item("street_flower_planter", (1.96, .64, .89), planter), item("street_bowl_planter", (1.4, 1.4, 2.75), bowl_planter),
    item("street_cycle_rack", (3.34, .84, .92), cycle_rack), item("street_ev_charger", (.84, .48, 1.7), ev_charger),
    item("street_clock", (.92, .6, 4.37), street_clock), item("street_fountain", (4.52, 4.52, 2.86), fountain),
    item("street_statue", (2., 1.6, 3.9), statue), item("street_pay_station", (.4, .35, 2.08), pay_station),
    item("street_finger_post", (1.6, 1.6, 3.05), finger_post), item("street_info_totem", (1.04, .36, 2.5), info_totem),
    item("street_drinking_fountain", (.78, .68, 1.43), drinking_fountain), item("street_parcel_lockers", (3.36, 1., 2.36), parcel_lockers),
    item("street_flagpole", (3.9, 1., 8.15), flagpole), item("street_market_stall", (3.2, 2.08, 2.62), market_stall),
    item("street_utility_cabinet", (1.26, .5, 1.4), utility_cabinet),
)
