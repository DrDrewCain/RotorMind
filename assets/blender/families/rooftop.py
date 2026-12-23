"""Roof plant, roof gardens and parts that hang on building walls."""
from __future__ import annotations

import math
from typing import Sequence

from families.delivery import lathe
from form_kit import Build, ball, block, leaves, limb, post, prop, skin, spun, tier_z
from minimac_kit import Model, Point, Spec

STEEL = "#99a3a8"
PALE = "#c6ccce"
IRON = "#2b3236"
DARK = "#4a5459"
CEDAR = "#8a6446"
OAK = "#a87a4b"
BRICK = "#96543f"
CLAY = "#b4694a"
CONCRETE = "#a8a69e"
PLASTER = "#d8d0bf"
SLATE = "#525a60"
GLASS = "#46697c"
CELL = "#1c2b4a"
CREAM = "#dedacb"
RED = "#b3372d"
TEAL = "#2f6f73"
LEAF = ("#4f7d3d", "#648f49", "#3f6d3a")
SOIL = "#4a3a2c"
FAMILY = "rooftop"


def sheet(m: Model, corners: Sequence[Point], thick: float, color: str, part: str) -> None:
    skin(m, [list(corners), [(x, y, z - thick) for x, y, z in corners]], color, part)


def fan(m: Model, x: float, y: float, z: float, r: float) -> None:
    m.cylinder((x, y, z + .03), "Z", r, .06, IRON, "metal", 8 if m.far else m.seg(28, 16))
    if m.far:
        return
    hoop(m, x, y, z, r)
    for k in range(4):
        a = math.tau * k / 4 + .3
        limb(m, [(x, y, z + .075), (x + r * .9 * math.cos(a), y + r * .9 * math.sin(a), z + .075)], .03, PALE, "metal", (5, 4))
    m.cylinder((x, y, z + .08), "Z", r * .2, .05, DARK, "metal", m.seg(14, 8))


def hoop(m: Model, x: float, y: float, z: float, r: float) -> None:
    lathe(m, (x, y, z), (0., 0., 1.), [(r * .96, 0.), (r * 1.08, 0.), (r * 1.08, .1), (r * .96, .1)], 8 if m.far else m.seg(28, 16), STEEL, "galvanised", loop=True)


def grille(m: Model, x0: float, x1: float, y: float, z0: float, z1: float, count: int, color: str = DARK) -> None:
    if m.far:
        block(m, (x0, y - .005, z0), (x1, y + .005, z1), color, "metal")
        return
    pitch = (z1 - z0) / count
    for k in range(count):
        block(m, (x0, y - .012, z0 + k * pitch), (x1, y + .012, z0 + (k + .5) * pitch), color, "metal")


def water_tank(m: Model, w: float, d: float, h: float) -> None:
    for sx in (-1., 1.):
        for sy in (-1., 1.):
            limb(m, [(sx * 1.05, sy * 1.05, 0.), (sx * .95, sy * .95, 1.9)], .07, IRON, "metal", (8, 5))
            m.cylinder((sx * 1.05, sy * 1.05, .03), "Z", .16, .06, IRON, "metal", m.seg(12, 8))
    for a, b in (((-1., -1.), (1., -1.)), ((1., -1.), (1., 1.)), ((1., 1.), (-1., 1.)), ((-1., 1.), (-1., -1.))):
        limb(m, [(a[0] * 1.03, a[1] * 1.03, .3), (b[0] * .96, b[1] * .96, 1.75)], .025, IRON, "metal", (6, 4))
        limb(m, [(b[0] * 1.03, b[1] * 1.03, .3), (a[0] * .96, a[1] * .96, 1.75)], .025, IRON, "metal", (6, 4))
    for k in range(4):
        block(m, (-1.45, -1.1 + k * .7, 1.9), (1.45, -1. + k * .7, 2.02), CEDAR, "wood")
    spun(m, (0., 0., 2.02), [(1.42, 0.), (1.42, .06), (1.36, .08), (1.33, 2.2)], CEDAR, "wood", seg=(48, 28))
    for z in (2.35, 2.8, 3.3, 3.85):
        lathe(m, (0., 0., z), (0., 0., 1.), [(1.33, 0.), (1.385, 0.), (1.385, .045), (1.33, .045)], 10 if m.far else m.seg(48, 28), IRON, "metal", loop=True)
    for k in range(0 if m.far else 28):
        a = math.tau * k / 28
        limb(m, [(1.365 * math.cos(a), 1.365 * math.sin(a), 2.1), (1.335 * math.cos(a), 1.335 * math.sin(a), 4.2)], .012, "#6f4f37", "wood", (4, 4))
    spun(m, (0., 0., 4.2), [(1.52, 0.), (1.52, .05), (.1, .92), (.06, 1.02), (.0, 1.1)], SLATE, "wood", seg=(40, 24))
    limb(m, [(0., 0., 2.0), (0., 0., .1)], .07, STEEL, "metal")
    for side in (-.16, .16):
        limb(m, [(1.44, side, .2), (1.44, side, 4.3)], .018, IRON, "metal", (6, 4))
    for k in range(0 if m.far else 12):
        limb(m, [(1.44, -.16, .4 + k * .32), (1.44, .16, .4 + k * .32)], .012, IRON, "metal", (5, 4))


def stair_head(m: Model, w: float, d: float, h: float) -> None:
    m.prism([(-1.3, 0.), (1.3, 0.), (1.3, 1.5), (.5, 2.35), (-1.3, 2.35)], -.85, .85, PLASTER, "masonry", "Y")
    m.prism([(-1.42, 2.35), (.52, 2.35), (1.4, 1.42), (1.45, 1.52), (.56, 2.46), (-1.42, 2.46)], -.94, .94, SLATE, "metal", "Y", .01)
    block(m, (-1.33, -.46, .06), (-1.28, .46, 2.08), DARK, "metal", .01)
    block(m, (-1.35, -.4, .1), (-1.32, .4, 2.02), TEAL, "paint", .008)
    block(m, (-1.38, .24, .98), (-1.34, .34, 1.02), PALE, "metal")
    block(m, (-1.36, -.18, 1.4), (-1.345, .18, 1.8), GLASS, "glass")
    for side in (-1., 1.):
        block(m, (-.6, side * .84, 1.2), (.1, side * .87, 1.8), GLASS, "glass", .01)
    block(m, (-1.44, -.16, 2.16), (-1.3, .16, 2.26), "#ffe7b0", "lamp", .01)


def condensers(m: Model, w: float, d: float, h: float) -> None:
    for y in (-.28, .28):
        block(m, (-1.1, y - .04, 0.), (1.1, y + .04, .12), IRON, "metal")
    for x in (-.56, .56):
        block(m, (x - .48, -.24, .12), (x + .48, .2, 1.12), PALE, "paint", .025)
        m.cylinder((x - .08, -.245, .62), "Y", .34, .03, IRON, "metal", 8 if m.far else m.seg(32, 18))
        for r in () if m.far else (.12, .22, .32):
            lathe(m, (x - .08, -.268, .62), (0., 1., 0.), [(r - .009, -.008), (r + .009, -.008), (r + .009, .008), (r - .009, .008)], m.seg(28, 16), PALE, "metal", loop=True)
        for k in range(0 if m.far else 4):
            a = math.tau * k / 4 + .4
            limb(m, [(x - .08, -.268, .62), (x - .08 + .33 * math.cos(a), -.268, .62 + .33 * math.sin(a))], .009, PALE, "metal", (4, 4))
        grille(m, x - .42, x + .42, .2, .24, 1.0, 8)
        limb(m, [(x + .4, .22, .3), (x + .4, .36, .3), (x + .4, .36, .04), (1.05, .36, .04)], .025, "#c79a5a", "metal", (8, 5))


def chiller(m: Model, w: float, d: float, h: float) -> None:
    for y in (-.75, .75):
        block(m, (-1.75, y - .07, 0.), (1.75, y + .07, .18), IRON, "metal")
    block(m, (-1.75, -.55, .18), (1.75, .55, .72), DARK, "metal", .02)
    m.prism([(-.32, .7), (.32, .7), (.85, 1.62), (-.85, 1.62)], -1.72, 1.4, STEEL, "galvanised", "X")
    for side in (-1., 1.):
        for k in range(0 if m.far else 9):
            t = (k + .5) / 9
            y = side * (.33 + .53 * t)
            block(m, (-1.66, y - .012, .72 + .9 * t), (1.34, y + .012, .75 + .9 * t), DARK, "metal")
    block(m, (-1.78, -.89, 1.62), (1.45, .89, 1.72), PALE, "paint", .015)
    for x in (-1.25, -.17, .91):
        for y in (-.42, .42):
            fan(m, x, y, 1.72, .35)
    block(m, (1.42, -.7, .18), (1.78, .7, 1.7), PALE, "paint", .02)
    block(m, (1.77, -.3, 1.0), (1.8, .3, 1.4), GLASS, "glass", .005)
    for y in (-.3, .3):
        limb(m, [(-1.7, y, .45), (-1.9, y, .45), (-1.9, y, .05)], .06, TEAL, "metal", (12, 7))


def air_handler(m: Model, w: float, d: float, h: float) -> None:
    for x in (-1., 0., 1.):
        block(m, (x - .05, -.55, 0.), (x + .05, .5, .16), IRON, "metal")
    block(m, (-1.18, -.5, .16), (.62, .45, 1.2), PALE, "paint", .02)
    for x in (-.58, .02):
        block(m, (x - .008, -.51, .2), (x + .008, -.49, 1.16), DARK, "metal")
    for x in (-.88, -.28, .32):
        block(m, (x - .22, -.515, .28), (x + .22, -.49, 1.08), "#b4bcbf", "paint", .008)
        block(m, (x + .14, -.53, .62), (x + .18, -.51, .76), IRON, "metal")
    m.prism([(-1.18, .5), (-1.18, 1.1), (-1.28, 1.02), (-1.28, .62)], -.4, .36, DARK, "metal", "Y")
    m.prism([(.6, .3), (.6, 1.1), (.84, .98), (.84, .42)], -.36, .32, STEEL, "galvanised", "Y", .01)
    rings = [[(.84, -.28, .42), (.84, .24, .42), (.84, .24, .98), (.84, -.28, .98)], [(1.0, -.28, .4), (1.0, .24, .4), (.86, .24, 1.12), (.86, -.28, 1.12)]]
    skin(m, rings, STEEL, "galvanised")
    block(m, (.72, -.28, .02), (1.22, .24, .98), STEEL, "galvanised", .01)
    for z in (.3, .62):
        block(m, (.7, -.3, z), (1.24, .26, z + .04), PALE, "metal")
    fan(m, -.7, 0., 1.2, .3)
    spun(m, (.1, 0., 1.2), [(.14, 0.), (.14, .16), (.24, .18), (.2, .28), (.04, .33)], STEEL, "galvanised", seg=(24, 14))


def cooling_tower(m: Model, w: float, d: float, h: float) -> None:
    for sx in (-1., 1.):
        for sy in (-1., 1.):
            block(m, (sx * .95 - .06, sy * .75 - .06, 0.), (sx * .95 + .06, sy * .75 + .06, .45), IRON, "metal")
    block(m, (-1.12, -.88, .4), (1.12, .88, .72), DARK, "metal", .02)
    tier_z(m, [(.72, -1.08, 1.08, .84), (1.7, -1.02, 1.02, .8), (1.95, -.8, .8, .74)], TEAL, "plastic", 8., around=(40, 24))
    for side in (-1., 1.):
        grille(m, -.85, .85, side * .835, .82, 1.4, 6)
    spun(m, (0., 0., 1.9), [(.72, 0.), (.66, .2), (.7, .48), (.74, .5), (.74, .56), (.6, .56), (.58, .4)], PALE, "plastic", seg=(40, 24))
    m.cylinder((0., 0., 2.32), "Z", .58, .02, IRON, "metal", 8 if m.far else m.seg(28, 18))
    for k in range(5):
        a = math.tau * k / 5
        limb(m, [(0., 0., 2.36), (.55 * math.cos(a), .55 * math.sin(a), 2.36)], .035, PALE, "metal", (5, 4))
    limb(m, [(1.0, .5, .55), (1.2, .5, .55), (1.2, .5, .05)], .07, STEEL, "metal", (12, 7))


def solar_array(m: Model, w: float, d: float, h: float) -> None:
    for row, y in enumerate((-.85, .55)):
        for x in (-1.9, -.63, .63, 1.9):
            limb(m, [(x, y - .45, 0.), (x, y - .45, .24)], .022, STEEL, "metal", (6, 4))
            limb(m, [(x, y + .4, 0.), (x, y + .4, .74)], .022, STEEL, "metal", (6, 4))
            block(m, (x - .12, y - .6, 0.), (x + .12, y + .55, .05), CONCRETE, "concrete")
        for k in range(4):
            x = -2.02 + k * 1.02
            low, high = (y - .55, .22), (y + .48, .82)
            sheet(m, [(x, low[0], low[1]), (x + .98, low[0], low[1]), (x + .98, high[0], high[1]), (x, high[0], high[1])], .04, PALE, "metal")
            at = lambda u, v, up: (x + .98 * u, low[0] + (high[0] - low[0]) * v - up * .5, low[1] + (high[1] - low[1]) * v + up * .86)
            columns, rows = (1, 1) if m.far else (3, 4)
            for i in range(columns):
                for j in range(rows):
                    u0, u1 = .03 + .94 * i / columns, .03 + .94 * (i + 1) / columns - (.02 if columns > 1 else 0.)
                    v0, v1 = .03 + .94 * j / rows, .03 + .94 * (j + 1) / rows - (.02 if rows > 1 else 0.)
                    sheet(m, [at(u0, v0, .008), at(u1, v0, .008), at(u1, v1, .008), at(u0, v1, .008)], .006, CELL, "glass")


def dish(m: Model, w: float, d: float, h: float) -> None:
    for k in range(3):
        a = math.tau * k / 3 + math.pi / 2
        c, s = math.cos(a), math.sin(a)
        limb(m, [(0., 0., .7), (.8 * c, .8 * s, .05)], .035, STEEL, "metal")
        block(m, (.8 * c - .16, .8 * s - .16, 0.), (.8 * c + .16, .8 * s + .16, .1), CONCRETE, "concrete", .01)
    post(m, 0., 0., .05, 1.2, .07, STEEL, "metal")
    axis = (0., -.72, .69)
    spun(m, (0., -.02, 1.2), [(.1, -.02), (.5, .1), (.85, .3), (1.05, .5), (1.07, .5), (.86, .34), (.5, .15), (.1, .04)], CREAM, "paint", axis, (44, 26))
    focus = (0., -.02 - .72 * .95, 1.2 + .69 * .95)
    for k in range(3):
        a = math.tau * k / 3 + math.pi / 2
        rim = (1.0 * math.cos(a), -.02 - .72 * .48 + 1.0 * math.sin(a) * .69, 1.2 + .69 * .48 + 1.0 * math.sin(a) * .72)
        limb(m, [rim, focus], .016, STEEL, "metal", (6, 4))
    spun(m, focus, [(.05, -.12), (.08, -.1), (.08, .1), (.04, .14)], IRON, "plastic", axis, (16, 10))
    block(m, (-.12, .0, .95), (.12, .3, 1.3), DARK, "metal", .02)


def chimney(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-.8, -.36, 0.), (.8, .36, 1.45), BRICK, "masonry", .01)
    for k in range(0 if m.far else 9):
        z = .1 + k * .15
        block(m, (-.806, -.366, z), (.806, .366, z + .014), "#b3a797", "masonry")
    block(m, (-.87, -.43, 1.45), (.87, .43, 1.54), BRICK, "masonry", .01)
    block(m, (-.92, -.48, 1.54), (.92, .48, 1.66), CONCRETE, "concrete", .02)
    for k, x in enumerate((-.57, -.19, .19, .57)):
        top = .52 if k % 2 else .64
        spun(m, (x, 0., 1.64), [(.15, 0.), (.13, .05), (.11, top - .1), (.14, top - .06), (.14, top), (.09, top), (.08, top - .15)], CLAY, "masonry", seg=(24, 12))
    skin(m, [[(-.86, -.42, 0.), (.86, -.42, 0.), (.86, .42, 0.), (-.86, .42, 0.)], [(-.81, -.37, .16), (.81, -.37, .16), (.81, .37, .16), (-.81, .37, .16)]], DARK, "metal")


def dormer(m: Model, w: float, d: float, h: float) -> None:
    m.prism([(-.85, 0.), (.85, 0.), (.85, 1.25), (0., 1.85), (-.85, 1.25)], -1.1, -1.0, PLASTER, "paint", "Y")
    for side in (-1., 1.):
        rings = [[(side * u, -1.05, 0.), (side * u, -1.05, 1.25), (side * u, 1.05, 1.25)] for u in (.76, .85)]
        skin(m, rings, SLATE, "masonry")
        eave, ridge = (side * 1.0, 1.14), (0., 1.86)
        roof = [[(eave[0], -1.25, eave[1]), (ridge[0], -1.25, ridge[1]), (ridge[0], 1.15 + .9, ridge[1]), (eave[0], 1.02, eave[1])]]
        roof.append([(x, y, z + .08) for x, y, z in roof[0]])
        skin(m, roof, CLAY, "masonry")
        for k in range(0 if m.far else 5):
            t = (k + .5) / 5
            x, z = eave[0] * (1 - t), eave[1] + (ridge[1] - eave[1]) * t + .08
            limb(m, [(x, -1.25, z), (x, 1.02 + 1.03 * t, z)], .018, "#9c573c", "masonry", (5, 4))
    limb(m, [(0., -1.26, 1.95), (0., 2.04, 1.95)], .06, "#9c573c", "masonry")
    block(m, (-.55, -1.14, .22), (.55, -1.09, 1.22), CREAM, "wood", .012)
    for side in (-1., 1.):
        x0, x1 = sorted((side * .03, side * .49))
        for z in (.28, .74):
            block(m, (x0, -1.155, z), (x1, -1.135, z + .42), GLASS, "glass")
    block(m, (-.65, -1.24, .14), (.65, -1.05, .22), CREAM, "wood", .01)


def pyramid_light(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.15, -.85, 0.), (1.15, .85, .3), PALE, "metal", .015)
    base = [(-1.08, -.78, .3), (1.08, -.78, .3), (1.08, .78, .3), (-1.08, .78, .3)]
    ridge = [(-.34, -.02, 1.15), (.34, -.02, 1.15), (.34, .02, 1.15), (-.34, .02, 1.15)]
    skin(m, [base, ridge], GLASS, "glass")
    for a, b in zip(base, ridge):
        limb(m, [a, b], .028, CREAM, "metal", (6, 4))
    limb(m, [(-.36, 0., 1.16), (.36, 0., 1.16)], .035, CREAM, "metal", (8, 5))
    for k in range(4):
        limb(m, [base[k], base[(k + 1) % 4]], .025, CREAM, "metal", (6, 4))
    for x in (-.54, 0., .54):
        for side in (-1., 1.):
            limb(m, [(x, side * .78, .32), (x * .55, side * .02, 1.15)], .016, CREAM, "metal", (5, 4))


def barrel_light(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.7, -.72, 0.), (1.7, .72, .25), PALE, "metal", .015)
    steps = 6 if m.far else m.seg(20, 12)
    curve = [(.64 * math.cos(math.pi * k / steps), .25 + .55 * math.sin(math.pi * k / steps)) for k in range(steps + 1)]
    skin(m, [[(x, y, z) for y, z in curve] for x in (-1.62, 1.62)], GLASS, "glass")
    for k in range(3 if m.far else 6):
        x = -1.62 + 3.24 * k / (2 if m.far else 5)
        limb(m, [(x, y * 1.015, .25 + (z - .25) * 1.02) for y, z in curve], .024, CREAM, "metal", (6, 4))


def roof_garden(m: Model, w: float, d: float, h: float) -> None:
    for k in range(5 if m.far else 14):
        pitch = 4.8 / (5 if m.far else 14)
        block(m, (-2.4 + k * pitch, -1.9, 0.), (-2.4 + (k + .94) * pitch, 1.9, .1), OAK, "wood")
    for x0, x1, y0, y1 in ((-2.4, 2.4, 1.4, 1.9), (-2.4, -1.9, -1.9, 1.4)):
        block(m, (x0, y0, .1), (x1, y1, .6), CEDAR, "wood", .015)
        block(m, (x0 + .05, y0 + .05, .55), (x1 - .05, y1 - .05, .63), SOIL, "concrete")
    for k in range(7):
        leaves(m, (-2.05 + k * .68, 1.65, .8 + .1 * (k % 2)), (.3, .24, .28 + .08 * (k % 3)), LEAF[k % 3], k, (12, 7))
    for k in range(4):
        leaves(m, (-2.15, -1.55 + k * .72, .78), (.24, .3, .26), LEAF[(k + 1) % 3], k + 9, (12, 7))
    for x in (-1.5, 1.9):
        for y in (-1.4, 1.1):
            block(m, (x - .05, y - .05, .1), (x + .05, y + .05, 2.3), CEDAR, "wood")
    for y in (-1.4, 1.1):
        block(m, (-1.75, y - .04, 2.3), (2.15, y + .04, 2.42), CEDAR, "wood")
    for k in range(4 if m.far else 8):
        x = -1.5 + 3.4 * k / (3 if m.far else 7)
        block(m, (x - .03, -1.7, 2.42), (x + .03, 1.4, 2.52), CEDAR, "wood")
    block(m, (-.8, .3, .1), (1.4, .95, .48), CREAM, "fabric", .05)
    block(m, (-.8, .78, .48), (1.4, .98, .86), CREAM, "fabric", .05)
    m.cylinder((.3, -.5, .42), "Z", .42, .05, OAK, "wood", 8 if m.far else m.seg(28, 16))
    m.cylinder((.3, -.5, .25), "Z", .06, .32, IRON, "metal", m.seg(12, 8))


def greenhouse(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.8, -1.2, 0.), (1.8, 1.2, .45), BRICK, "masonry", .01)
    wall, ridge = 1.65, 2.45
    skin(m, [[(x, -1.14, .45), (x, 1.14, .45), (x, 1.14, wall), (x, 0., ridge), (x, -1.14, wall)] for x in (-1.74, 1.74)], "#7fa3a6", "clear")
    ribs = 4 if m.far else 7
    for k in range(ribs):
        x = -1.76 + 3.52 * k / (ribs - 1)
        limb(m, [(x, -1.16, .45), (x, -1.16, wall), (x, 0., ridge + .02), (x, 1.16, wall), (x, 1.16, .45)], .025, CREAM, "metal", (6, 4))
    for y, z in ((-1.16, wall), (1.16, wall), (0., ridge + .02), (-1.16, 1.05), (1.16, 1.05)):
        limb(m, [(-1.78, y, z), (1.78, y, z)], .022, CREAM, "metal", (6, 4))
    for side in (-1., 1.):
        block(m, (-1.5, side * .75 - .3, .45), (1.5, side * .75 + .3, .8), CEDAR, "wood")
        for k in range(4):
            leaves(m, (-1.15 + k * .76, side * .75, 1.05), (.3, .26, .3), LEAF[k % 3], k + 4, (10, 6))
    block(m, (1.72, -.4, .06), (1.83, .4, 2.), CREAM, "metal", .01)
    block(m, (1.8, -.33, .55), (1.84, .33, 1.92), "#7fa3a6", "clear")


def lattice(m: Model, w: float, d: float, h: float) -> None:
    levels = 7
    at = lambda k, i: ((.5 - .055 * i) * math.cos(math.tau * k / 3 + math.pi / 2), (.5 - .055 * i) * math.sin(math.tau * k / 3 + math.pi / 2), .12 + i * 1.05)
    m.cylinder((0., 0., .06), "Z", .66, .12, CONCRETE, "concrete", 6 if m.far else m.seg(24, 14))
    for k in range(3):
        limb(m, [at(k, 0), at(k, levels)], .035, RED, "metal", (8, 5))
    for i in range(levels):
        for k in range(3):
            if i % 2 and m.far:
                continue
            limb(m, [at(k, i), at((k + 1) % 3, i + 1)], .016, PALE if i % 2 else RED, "metal", (4, 4))
            limb(m, [at(k, i + 1), at((k + 1) % 3, i + 1)], .016, PALE if i % 2 else RED, "metal", (4, 4))
    limb(m, [(0., 0., 7.4), (0., 0., 9.4)], [.035, .012], PALE, "metal")
    for z, a in ((5.2, .4), (6.3, 2.6)):
        c, s = math.cos(a), math.sin(a)
        spun(m, (.36 * c, .36 * s, z), [(.12, -.1), (.36, 0.), (.38, .14), (.36, .16)], CREAM, "plastic", (c, s, 0.), (24, 14))
    ball(m, (0., 0., 9.44), (.06, .06, .08), RED, "lamp", (12, 8))


def cell_panels(m: Model, w: float, d: float, h: float) -> None:
    for sx in (-1., 1.):
        for sy in (-1., 1.):
            block(m, (sx * .75 - .2, sy * .75 - .2, 0.), (sx * .75 + .2, sy * .75 + .2, .14), CONCRETE, "concrete", .01)
            limb(m, [(sx * .75, sy * .75, .1), (0., 0., 1.5)], .03, STEEL, "metal", (8, 5))
    post(m, 0., 0., .1, 3.5, .05, STEEL, "metal")
    for k in range(3):
        a = math.tau * k / 3 + math.pi / 6
        c, s = math.cos(a), math.sin(a)
        for z in (2.2, 3.):
            limb(m, [(0., 0., z), (.62 * c, .62 * s, z)], .022, STEEL, "metal", (6, 4))
        for u in (-.24, .24):
            x, y = .7 * c - u * s, .7 * s + u * c
            panel(m, (x, y), (c, s), .11, .06, 1.9, 3.5, PALE)
        panel(m, (.5 * c, .5 * s), (c, s), .14, .07, 1.35, 1.75, DARK)
    limb(m, [(0., 0., 3.5), (0., 0., 3.75)], .012, IRON, "metal")


def panel(m: Model, at: tuple[float, float], out: tuple[float, float], half: float, deep: float, z0: float, z1: float, color: str) -> None:
    (x, y), (c, s) = at, out
    ring = [(x + u * c - v * s, y + u * s + v * c) for u, v in ((-deep, -half), (deep, -half), (deep, half), (-deep, half))]
    m.prism(ring, z0, z1, color, "plastic", "Z", .02)


def turbine_vents(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.15, -.42, 0.), (1.15, .42, .22), DARK, "metal", .01)
    for x in (-.75, 0., .75):
        spun(m, (x, 0., .2), [(.24, 0.), (.2, .1), (.18, .34), (.22, .38)], STEEL, "galvanised", seg=(24, 14))
        fins = 8 if m.far else 14
        spun(m, (x, 0., .58), [(.1, 0.), (.22, .1), (.24, .22), (.16, .38), (.06, .43)], DARK, "metal", seg=(20, 12))
        for k in range(0 if m.far else fins):
            a = math.tau * k / fins
            points = [(x + r * math.cos(a + t), r * math.sin(a + t), .58 + z) for r, z, t in ((.2, .02, 0.), (.31, .13, .12), (.32, .25, .24), (.2, .4, .36))]
            limb(m, points, .018, PALE, "metal", (5, 4))
        m.cylinder((x, 0., 1.0), "Z", .12, .05, STEEL, "galvanised", m.seg(18, 10))


def lift_room(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.3, -.85, 0.), (1.3, .85, 2.15), CONCRETE, "concrete", .02)
    block(m, (-1.42, -.97, 2.15), (1.42, .97, 2.3), SLATE, "metal", .02)
    grille(m, -1.05, -.05, -.86, 1.2, 1.9, 7)
    block(m, (.3, -.885, .05), (1.1, -.84, 1.95), DARK, "metal", .01)
    for z in (.35, 1.15):
        block(m, (.4, -.9, z), (1.0, -.88, z + .6), "#5d686e", "metal", .01)
    block(m, (-.7, -.35, 2.3), (.5, .45, 2.62), STEEL, "galvanised", .02)
    grille(m, -.6, .4, -.36, 2.36, 2.56, 3)
    for y in (-.6, -.3):
        limb(m, [(1.36, y, .3), (1.36, y, 2.5), (1.1, y, 2.6)], .02, IRON, "metal", (6, 4))
    for k in range(0 if m.far else 7):
        limb(m, [(1.36, -.6, .5 + k * .28), (1.36, -.3, .5 + k * .28)], .013, IRON, "metal", (5, 4))


def davit(m: Model, w: float, d: float, h: float) -> None:
    for y in (-.5, .5):
        block(m, (-1.6, y - .04, 0.), (1.6, y + .04, .08), IRON, "metal")
        for x in (-.7, .7):
            m.cylinder((x, y, .16), "Y", .1, .08, IRON, "rubber", m.seg(18, 10))
    block(m, (-.95, -.58, .2), (.95, .58, .42), "#e0a62a", "paint", .02)
    block(m, (-.92, -.5, .42), (-.1, .5, 1.05), "#e0a62a", "paint", .03)
    grille(m, -.8, -.25, -.51, .55, .95, 4)
    post(m, .4, 0., .4, 1.9, .13, PALE, "metal", (24, 14))
    limb(m, [(.0, 0., 1.5), (.4, 0., 1.95), (2.2, 0., 2.5)], [.09, .1, .06], "#e0a62a", "paint")
    limb(m, [(.4, 0., 1.0), (1.3, 0., 2.18)], .045, PALE, "metal")
    for y in (-.35, .35):
        limb(m, [(2.15, y, 2.48), (2.15, y, 1.35)], .01, IRON, "metal", (4, 4))
    limb(m, [(2.15, -.45, 2.48), (2.15, .45, 2.48)], .035, IRON, "metal")
    block(m, (1.95, -.62, .8), (2.4, .62, .86), STEEL, "metal")
    for z in (1.1, 1.35):
        for x in (1.96, 2.39):
            limb(m, [(x, -.61, z), (x, .61, z)], .014, STEEL, "metal", (5, 4))
        for y in (-.61, .61):
            limb(m, [(1.96, y, z), (2.39, y, z)], .014, STEEL, "metal", (5, 4))
    for x in (1.96, 2.39):
        for y in (-.61, .61):
            limb(m, [(x, y, .84), (x, y, 1.36)], .016, STEEL, "metal", (5, 4))


def beehives(m: Model, w: float, d: float, h: float) -> None:
    for k, (x, color) in enumerate(((-.8, "#d9cf9f"), (0., "#8fb2b8"), (.8, "#d8a45c"))):
        for sx in (-.2, .2):
            for sy in (-.2, .2):
                block(m, (x + sx - .025, sy - .025, 0.), (x + sx + .025, sy + .025, .22), CEDAR, "wood")
        block(m, (x - .28, -.36, .2), (x + .28, .27, .25), CEDAR, "wood")
        for j in range(2 + k % 2):
            block(m, (x - .25, -.24, .25 + j * .21), (x + .25, .24, .45 + j * .21), color, "wood", .01)
            if not m.far:
                block(m, (x - .06, -.255, .34 + j * .21), (x + .06, -.235, .37 + j * .21), IRON, "wood")
        top = .25 + (2 + k % 2) * .21
        block(m, (x - .29, -.28, top - .01), (x + .29, .28, top + .07), PALE, "metal", .01)
        block(m, (x - .14, -.25, .25), (x + .14, -.236, .275), IRON, "wood")


def awning(m: Model, w: float, d: float, h: float) -> None:
    stripes = 8
    for k in range(stripes):
        x0, x1 = -1.6 + 3.2 * k / stripes, -1.6 + 3.2 * (k + 1) / stripes
        curve = ((.7, 1.05), (.2, .92), (-.3, .66), (-.68, .32), (-.7, .06))
        skin(m, [[(x0, y, z), (x1, y, z), (x1, y, z - .025), (x0, y, z - .025)] for y, z in curve], TEAL if k % 2 else CREAM, "fabric")
    limb(m, [(-1.6, -.68, .3), (1.6, -.68, .3)], .022, IRON, "metal", (8, 5))
    block(m, (-1.62, .62, .98), (1.62, .7, 1.1), IRON, "metal", .01)
    for side in (-1., 1.):
        limb(m, [(side * 1.55, .68, .25), (side * 1.55, -.67, .3)], .018, IRON, "metal", (6, 4))
        limb(m, [(side * 1.55, .68, .85), (side * 1.55, -.1, .74)], .014, IRON, "metal", (6, 4))


def fire_escape(m: Model, w: float, d: float, h: float) -> None:
    for level in range(3):
        z = level * 3.2
        block(m, (-1.7, -.6, z), (1.7, .6, z + .06), IRON, "metal")
        for zz in (z + .5, z + 1.):
            limb(m, [(-1.68, .58, zz), (-1.68, -.58, zz), (1.68, -.58, zz), (1.68, .58, zz)], .02, IRON, "metal", (6, 4))
        count = 5 if m.far else 12
        for k in range(count + 1):
            x = -1.68 + 3.36 * k / count
            limb(m, [(x, -.58, z + .05), (x, -.58, z + 1.)], .011, IRON, "metal", (4, 4))
        for side in (-1., 1.):
            limb(m, [(side * 1.5, .6, z - .5 if level else z), (side * 1.5, -.5, z + .01)], .022, IRON, "metal", (5, 4))
        if level == 2:
            continue
        turn = 1. if level % 2 else -1.
        for y in (-.02, .42):
            limb(m, [(turn * 1.25, y, z + .06), (-turn * 1.05, y, z + 3.2)], .032, IRON, "metal", (5, 4))
        for k in range(5 if m.far else 11):
            t = (k + .5) / (5 if m.far else 11)
            x, zz = turn * (1.25 - 2.3 * t), z + .06 + 3.14 * t
            block(m, (x - .11, -.02, zz), (x + .11, .42, zz + .02), DARK, "metal")


def balcony(m: Model, w: float, d: float, h: float) -> None:
    block(m, (-1.5, -.65, .12), (1.5, .65, .28), PLASTER, "concrete", .02)
    for x in (-1.1, 1.1):
        m.prism([(.65, -.32), (.65, .12), (-.45, .12), (-.4, .02)], x - .08, x + .08, PLASTER, "concrete", "X", .015)
    ends = [(-1.44, .64, 0.), (-1.44, -.59, 0.), (1.44, -.59, 0.), (1.44, .64, 0.)]
    for z, r in ((1.22, .028), (.4, .016)):
        limb(m, [(x, y, z) for x, y, _ in ends], r, IRON, "metal", (8, 5))
    count = 8 if m.far else 22
    for k in range(count + 1):
        x = -1.44 + 2.88 * k / count
        limb(m, [(x, -.59, .28), (x, -.59, 1.2)], .009, IRON, "metal", (4, 4))
    for side in (-1., 1.):
        for k in range(2 if m.far else 7):
            y = -.45 + 1. * k / (1 if m.far else 6)
            limb(m, [(side * 1.44, y, .28), (side * 1.44, y, 1.2)], .009, IRON, "metal", (4, 4))
    block(m, (-.72, .58, .28), (.72, .65, 2.45), CREAM, "wood", .01)
    for side in (-1., 1.):
        x0, x1 = sorted((side * .05, side * .64))
        block(m, (x0, .56, .75), (x1, .59, 2.36), GLASS, "glass")
    for x in (-1.1, 1.1):
        block(m, (x - .28, -.5, .28), (x + .28, -.24, .5), CLAY, "masonry", .02)
        leaves(m, (x, -.37, .66), (.3, .2, .22), LEAF[0 if x < 0 else 1], 3, (12, 7))


def bay_window(m: Model, w: float, d: float, h: float) -> None:
    plan = lambda grow: [(-1.1 - grow, .45), (-.7 - grow * .6, -.45 - grow), (.7 + grow * .6, -.45 - grow), (1.1 + grow, .45)]
    skin(m, [[(x * .5, .45 + (y - .45) * .4, 0.) for x, y in plan(0.)], [(x, y, .4) for x, y in plan(0.)]], PLASTER, "masonry")
    m.prism(plan(0.), .4, .95, PLASTER, "masonry")
    m.prism(plan(.05), .92, 1.0, CREAM, "wood")
    m.prism(plan(-.04), 1.0, 2.4, GLASS, "glass")
    m.prism(plan(.05), 2.4, 2.52, CREAM, "wood")
    skin(m, [[(x, y, 2.52) for x, y in plan(.1)], [(x * .55, .45 + (y - .45) * .3, 3.0) for x, y in plan(.1)]], SLATE, "metal")
    corners = plan(-.01)
    for x, y in corners:
        block(m, (x - .05, y - .05 if y < 0 else y - .09, 1.), (x + .05, y + .05 if y < 0 else y, 2.4), CREAM, "wood")
    block(m, (-.03, -.47, 1.), (.03, -.4, 2.4), CREAM, "wood")
    for a, b in zip(corners, corners[1:]):
        limb(m, [(a[0], a[1], 1.95), (b[0], b[1], 1.95)], .025, CREAM, "wood", (6, 4))


def part(name: str, size: tuple[float, float, float], build: Build, variant: str = "roof") -> Spec:
    return prop(name, FAMILY, size, build, variant)


SPECS = (
    part("rooftop_water_tank", (3.1, 3.1, 5.3), water_tank), part("rooftop_stair_head", (2.9, 1.9, 2.46), stair_head),
    part("rooftop_condensers", (2.2, .72, 1.12), condensers), part("rooftop_chiller", (3.8, 1.8, 1.85), chiller),
    part("rooftop_air_handler", (2.52, 1.05, 1.53), air_handler), part("rooftop_cooling_tower", (2.4, 1.76, 2.46), cooling_tower),
    part("rooftop_solar_array", (4.1, 2.6, .85), solar_array), part("rooftop_dish", (2.14, 2.08, 2.32), dish),
    part("rooftop_chimney_stack", (1.84, .96, 2.28), chimney), part("rooftop_dormer", (2., 3.3, 2.), dormer),
    part("rooftop_pyramid_light", (2.3, 1.7, 1.2), pyramid_light), part("rooftop_barrel_light", (3.4, 1.44, .84), barrel_light),
    part("rooftop_garden", (4.8, 3.8, 2.52), roof_garden), part("rooftop_greenhouse", (3.64, 2.4, 2.5), greenhouse),
    part("rooftop_lattice_mast", (1.32, 1.32, 9.5), lattice), part("rooftop_cell_panels", (1.9, 1.9, 3.76), cell_panels),
    part("rooftop_turbine_vents", (2.3, .84, 1.03), turbine_vents), part("rooftop_lift_room", (2.84, 1.94, 2.62), lift_room),
    part("rooftop_window_davit", (4.8, 1.26, 2.56), davit), part("rooftop_beehives", (2.18, .64, .95), beehives),
    part("rooftop_shop_awning", (3.24, 1.4, 1.1), awning, "wall"), part("rooftop_fire_escape", (3.44, 1.2, 7.44), fire_escape, "wall"),
    part("rooftop_balcony", (3., 1.3, 2.8), balcony, "wall"), part("rooftop_bay_window", (2.4, 1., 3.), bay_window, "wall"),
)
