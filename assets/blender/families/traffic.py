"""Cars, working trucks, public transport and two wheelers for the mapped streets."""
from __future__ import annotations

import math
from typing import Sequence

from families.delivery import lathe
from form_kit import Build, ball, block, body_x, limb, post, prop, skin, spun, tier_z
from minimac_kit import Model, Spec
from vehicle_kit import (AMBER, CHROME, GLASS, HEAD, PAINT, STEEL, TAIL, TRIM, TYRE, Car, Section, Wheels, along, car,
                         lamp_pair, mirrors, pane, seams, shell, side_box, wheelset)

CREAM = "#dcd6c4"
WHITE = "#dcdedb"
INK = "#23292e"
LEATHER = "#6b4632"
RED = "#b8332a"
GREEN = "#2f7a4c"
BLUE = "#28538f"
YELLOW = "#e2ab2c"
ORANGE = "#d26a1f"
FAMILY = "traffic"

SALOON = Car(a=2.2, nose=2.2, hy=.9, cabin=.78, belt=.94, roof=1.4, cowl=1.02, roof_front=.22, roof_rear=-.95, deck_x=-1.62, deck=.98,
             hood=.86, pillars=(-.32,), quarter=0., door_end=-1.3, spoiler=False, wheels=Wheels((1.36, -1.36), .33, .22, .95, .9))
ESTATE = Car(a=2.2, nose=2.2, hy=.9, cabin=.8, belt=.95, roof=1.47, cowl=1.08, roof_front=.3, roof_rear=-1.92, deck_x=-2.14, deck=.99,
             hood=.87, pillars=(-.28, -1.2), quarter=.1, door_end=-1.24, spoiler=True, wheels=Wheels((1.36, -1.36), .33, .22, .95, .9))
SUV = Car(a=2.2, nose=2.2, hy=.95, cabin=.86, belt=1.12, roof=1.72, cowl=1.12, roof_front=.4, roof_rear=-1.86, deck_x=-2.12, deck=1.14,
          hood=1.06, pillars=(-.24, -1.16), quarter=.12, door_end=-1.2, spoiler=True, wheels=Wheels((1.38, -1.36), .39, .25, .99, .95))
MICRO = Car(a=1.4, nose=1.4, hy=.8, cabin=.74, belt=.92, roof=1.54, cowl=.98, roof_front=.34, roof_rear=-1.05, deck_x=-1.34, deck=.95,
            hood=.82, pillars=(-.42,), quarter=.05, door_end=-.42, spoiler=False, wheels=Wheels((.93, -.95), .28, .18, .83, .8))
CAB = Car(a=2.28, nose=2.28, hy=.9, cabin=.82, belt=1.06, roof=1.78, cowl=1.0, roof_front=.52, roof_rear=-1.62, deck_x=-2.02, deck=1.08,
          hood=1.0, pillars=(-.1, -1.1), quarter=.05, door_end=-1.14, spoiler=False, wheels=Wheels((1.42, -1.36), .35, .21, .94, .9))


def saloon(m: Model, w: float, d: float, h: float) -> None:
    car(m, SALOON, PAINT)


def rails(m: Model, x0: float, x1: float, y: float, z: float) -> None:
    for side in (-1., 1.):
        limb(m, [(x0, side * y, z - .02), (x0 + .08, side * y, z + .05), (x1 - .08, side * y, z + .05), (x1, side * y, z - .02)], .016,
             CHROME, "metal", (10, 6))


def estate(m: Model, w: float, d: float, h: float) -> None:
    car(m, ESTATE, PAINT)
    rails(m, -1.7, .2, .66, 1.47)
    body_x(m, [(-1.5, 1.52, 1.6, .3), (-1.3, 1.52, 1.78, .42), (-.4, 1.52, 1.8, .42), (.1, 1.52, 1.6, .3)], INK, "plastic", 4., around=(24, 16), steps=(16, 7))


def suv(m: Model, w: float, d: float, h: float) -> None:
    car(m, SUV, PAINT)
    rails(m, -1.66, .24, .72, 1.72)
    side_box(m, -.84, .86, .3, .42, .94, .03, TRIM, "plastic")
    m.cylinder((-2.24, 0., .84), "X", .33, .16, TYRE, "rubber", 10 if m.far else m.seg(28, 16))
    m.cylinder((-2.33, 0., .84), "X", .2, .03, CHROME, "metal", m.seg(20, 12))


def roadster(m: Model, w: float, d: float, h: float) -> None:
    wheels = Wheels((1.25, -1.2), .32, .22, .9, .86)
    shell(m, [(-2.02, .7, .36, .7, .1), (-1.9, .82, .3, .84, .13), (-1.2, .86, .26, .92, .15), (-.75, .86, .26, .86, .13)], RED, "paint")
    shell(m, [(-.8, .86, .26, .84, .12), (.6, .86, .26, .84, .12)], RED, "paint")
    shell(m, [(.55, .86, .26, .88, .13), (1.2, .84, .27, .84, .15), (1.8, .76, .3, .72, .14), (2.05, .6, .36, .58, .1)], RED, "paint")
    block(m, (-.7, -.7, .8), (.52, .7, .852), INK, "fabric")
    for side in (-1., 1.):
        y = side * .36
        block(m, (-.42, y - .24, .84), (.06, y + .24, .92), LEATHER, "fabric", .03)
        block(m, (-.62, y - .23, .84), (-.44, y + .23, 1.2), LEATHER, "fabric", .05)
        spun(m, (1.93, side * .56, .6), [(.09, 0.), (.1, .05), (.07, .09)], HEAD, "glass", (1., 0., 0.), (18, 12))
        block(m, (-2.04, side * .42, .56), (-1.98, side * .62, .64), TAIL, "glass", .01)
    pane(m, (.42, 1.17), (.66, .86), .68, GLASS, "glass", .02)
    limb(m, [(.42, -.7, 1.17), (.42, .7, 1.17)], .015, CHROME, "metal", (8, 6))
    limb(m, [(.5, .36, .92), (.24, .36, 1.0)], .016, INK, "metal", (8, 6))
    spun(m, (.22, .36, 1.01), [(.15, -.012), (.16, 0.), (.15, .012)], INK, "plastic", (-.9, 0., .4), (20, 12))
    block(m, (1.98, -.32, .4), (2.06, .32, .52), INK, "plastic", .015)
    mirrors(m, .5, .72, .95, .16, RED)
    seams(m, (-.62, .45), .86, .36, .8)
    wheelset(m, wheels, RED)


def micro(m: Model, w: float, d: float, h: float) -> None:
    car(m, MICRO, PAINT)


def cab(m: Model, w: float, d: float, h: float) -> None:
    car(m, CAB, INK)
    block(m, (.05, -.32, 1.77), (.24, .32, 1.92), YELLOW, "glow", .04)
    block(m, (2.24, -.3, .6), (2.32, .3, .94), CHROME, "metal", .02)


def pickup(m: Model, w: float, d: float, h: float) -> None:
    hy, wheels = .97, Wheels((1.72, -1.62), .41, .27, 1.02, .97)
    shell(m, [(-.62, hy, .42, 1.16, .1), (1.02, hy, .42, 1.18, .12), (2.3, hy - .02, .44, 1.12, .14), (2.72, hy - .08, .5, 1.0, .12), (2.78, hy - .14, .56, .92, .08)],
          PAINT, "paint")
    m.prism([(-.6, 1.14), (1.16, 1.14), (.42, 1.76), (-.42, 1.78), (-.56, 1.74)], -.86, .86, PAINT, "paint", "Y", .035)
    pane(m, along((.47, 1.75), (1.16, 1.15), .05), along((.47, 1.75), (1.16, 1.15), .94), .76, GLASS, "glass")
    for side in (-1., 1.):
        y0, y1 = sorted((side * .857, side * .868))
        m.prism([(-.02, 1.2), (.92, 1.2), (.4, 1.68), (-.02, 1.7)], y0, y1, GLASS, "glass", "Y")
        m.prism([(-.48, 1.2), (-.1, 1.2), (-.1, 1.7), (-.42, 1.7)], y0, y1, GLASS, "glass", "Y")
        block(m, (-2.78, side * (hy - .1), .5), (-.6, side * hy, 1.12), PAINT, "paint", .02)
        block(m, (-2.8, side * .72, .8), (-2.76, side * .9, 1.04), TAIL, "glass")
    block(m, (-2.76, -.9, .5), (-.6, .9, .68), INK, "plastic")
    block(m, (-2.78, -.88, .52), (-2.7, .88, 1.1), PAINT, "paint", .015)
    block(m, (-2.2, -.6, .68), (-1.2, .2, 1.06), "#a87b4b", "wood", .012)
    limb(m, [(-.72, -.82, 1.1), (-.72, -.8, 1.66), (-.72, .8, 1.66), (-.72, .82, 1.1)], .032, INK, "metal", (10, 6))
    lamp_pair(m, 2.7, 2.79, .5, .82, .74, .9, HEAD)
    block(m, (2.72, -.46, .62), (2.8, .46, .94), INK, "plastic", .02)
    block(m, (2.62, -.94, .42), (2.86, .94, .58), STEEL, "metal", .03)
    block(m, (-2.86, -.92, .42), (-2.7, .92, .56), STEEL, "metal", .02)
    mirrors(m, .86, .87, 1.2, .2, INK)
    seams(m, (-.55, -.06, .98), hy, .5, 1.12)
    wheelset(m, wheels, PAINT)


VAN_WHEELS = Wheels((1.9, -1.72), .37, .25, 1.02, .98)


def nosed(m: Model, a: float, hy: float, roof: float, split: float, color: str) -> None:
    rows: list[Section] = [(-a, hy - .05, .42, roof - .06, .1), (-a + .06, hy, .38, roof, .14), (split, hy, .38, roof, .16),
                           (split + .55, hy - .02, .38, 1.32, .14), (a - .12, hy - .06, .4, 1.06, .12), (a, hy - .14, .46, .9, .1)]
    shell(m, rows, color, "paint")
    top, low = (split, roof), (split + .55, 1.32)
    pane(m, along(top, low, .08), along(top, low, .95), hy - .14, GLASS, "glass")
    side_box(m, split + .02, split + .5, 1.14, 1.9, hy - .006, .014, GLASS, "glass")
    lamp_pair(m, a - .12, a + .012, .5, hy - .2, .72, .86, HEAD)
    lamp_pair(m, -a - .01, -a + .05, hy - .18, hy - .06, .7, 1.1, TAIL)
    block(m, (a - .1, -hy + .05, .3), (a + .05, hy - .05, .5), TRIM, "plastic", .015)
    block(m, (-a - .05, -hy + .05, .3), (-a + .06, hy - .05, .46), TRIM, "plastic", .012)
    block(m, (a - .06, -.32, .58), (a + .008, .32, .84), TRIM, "plastic", .01)
    mirrors(m, split + .45, hy - .02, 1.5, .2, TRIM)


def minibus(m: Model, w: float, d: float, h: float) -> None:
    a, hy = 2.82, .98
    nosed(m, a, hy, 2.55, 1.68, PAINT)
    for k in range(4):
        side_box(m, -2.6 + k * 1.05, -1.66 + k * 1.05, 1.24, 2.06, hy - .004, .014, GLASS, "glass")
    block(m, (-2.835, -.74, 1.3), (-2.8, .74, 2.1), GLASS, "glass")
    side_box(m, -2.7, 2.2, .96, 1.06, hy - .004, .01, TRIM, "plastic")
    body_x(m, [(-1.6, 2.5, 2.62, .3), (-1.3, 2.5, 2.74, .5), (-.3, 2.5, 2.74, .5), (0., 2.5, 2.62, .3)], WHITE, "plastic", 5., around=(24, 16), steps=(12, 5))
    seams(m, (.5, 1.62), hy, .5, 2.2)
    wheelset(m, VAN_WHEELS, PAINT)


def parcel_van(m: Model, w: float, d: float, h: float) -> None:
    hy, brown = 1.05, "#4e6b57"
    shell(m, [(-2.8, hy - .02, .5, 2.86, .1), (-2.74, hy, .46, 2.92, .12), (1.5, hy, .46, 2.92, .12), (2.0, hy - .02, .46, 2.72, .14),
              (2.12, hy - .06, .5, 1.3, .1)], brown, "paint")
    shell(m, [(1.9, .82, .5, 1.28, .12), (2.5, .8, .5, 1.2, .14), (2.76, .74, .56, 1.04, .12)], brown, "paint")
    pane(m, (2.0, 2.52), (2.12, 1.36), .9, GLASS, "glass", .02)
    side_box(m, 1.2, 1.92, .5, 2.4, hy - .004, .012, INK, "plastic")
    side_box(m, 1.28, 1.86, 1.4, 2.3, hy + .006, .01, GLASS, "glass")
    side_box(m, -2.6, 1.0, 1.7, 1.82, hy - .002, .008, YELLOW, "paint")
    lamp_pair(m, 2.66, 2.78, .4, .62, .8, .96, HEAD)
    block(m, (2.7, -.3, .66), (2.78, .3, 1.0), INK, "plastic", .02)
    block(m, (2.6, -.98, .42), (2.86, .98, .58), STEEL, "metal", .02)
    block(m, (-2.82, -.9, .6), (-2.79, .9, 2.6), "#435e4c", "paint")
    if not m.far:
        for k in range(8):
            block(m, (-2.83, -.88, .7 + k * .24), (-2.81, .88, .72 + k * .24), INK, "paint")
    lamp_pair(m, -2.84, -2.78, .92, 1.02, .8, 1.1, TAIL)
    block(m, (-2.95, -.95, .42), (-2.76, .95, .52), STEEL, "metal", .01)
    mirrors(m, 1.94, hy - .02, 1.6, .13, INK)
    wheelset(m, Wheels((1.98, -1.7), .4, .26, 1.08, 1.05), brown)


def beacons(m: Model, x: float, z: float, half: float, color: str = "#3b78d8") -> None:
    block(m, (x - .12, -half, z), (x + .12, half, z + .05), INK, "plastic", .01)
    for side in (-1., 1.):
        block(m, (x - .1, side * half * .3, z + .05), (x + .1, side * half * .96, z + .16), color, "glow", .03)


def ambulance(m: Model, w: float, d: float, h: float) -> None:
    nosed(m, 2.82, .98, 2.2, 1.5, WHITE)
    shell(m, [(-2.8, 1.06, .56, 2.76, .08), (-2.76, 1.08, .54, 2.8, .1), (1.2, 1.08, .54, 2.8, .1), (1.36, 1.0, .6, 2.66, .12)], WHITE, "paint")
    count = 6 if m.far else 12
    step = 3.7 / count
    for k in range(count):
        side_box(m, -2.6 + k * step, -2.6 + (k + 1) * step, 1.0 + .22 * (k % 2), 1.22 + .22 * (k % 2), 1.078, .008, "#c8d63a", "paint")
        side_box(m, -2.6 + k * step, -2.6 + (k + 1) * step, 1.22 - .22 * (k % 2), 1.44 - .22 * (k % 2), 1.078, .008, GREEN, "paint")
    for side in (-1., 1.):
        y0, y1 = sorted((side * 1.08, side * 1.095))
        m.prism(star(-.6, 2.02, .32), y0, y1, BLUE, "paint", "Y")
        block(m, (.2, side * 1.078, 1.8), (.95, side * 1.09, 2.3), GLASS, "glass", .01)
    block(m, (-2.82, -.02, .6), (-2.8, .02, 2.6), INK, "plastic")
    for side in (-1., 1.):
        block(m, (-2.82, side * .2, 1.7), (-2.79, side * .8, 2.3), GLASS, "glass")
        block(m, (-2.83, side * .78, 2.52), (-2.76, side * .98, 2.66), "#3b78d8", "glow", .02)
    beacons(m, 1.24, 2.76, .82)
    wheelset(m, VAN_WHEELS, WHITE)


def star(x: float, z: float, r: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for k in range(6):
        a = math.pi / 2 + k * math.pi / 3
        c, s = math.cos(a), math.sin(a)
        t = r * .2
        out += [(x + r * c + t * s, z + r * s - t * c), (x + r * c - t * s, z + r * s + t * c)]
        b = a + math.pi / 6
        out.append((x + t * 1.8 * math.cos(b), z + t * 1.8 * math.sin(b)))
    return out


def flat_cab(m: Model, a: float, split: float, color: str, roof: float = 2.8, hy: float = 1.18) -> None:
    shell(m, [(split, hy - .04, .62, roof - .08, .12), (split + .08, hy, .6, roof, .16), (a - .2, hy, .6, roof, .18), (a - .02, hy - .03, .62, 1.7, .16),
              (a, hy - .06, .66, 1.3, .12)], color, "paint")
    pane(m, along((a - .2, roof), (a - .02, 1.7), .08), along((a - .2, roof), (a - .02, 1.7), .98), hy - .13, GLASS, "glass", .02)
    side_box(m, split + .4, a - .3, 1.66, roof - .28, hy - .004, .014, GLASS, "glass")
    lamp_pair(m, a - .05, a + .014, .62, hy - .12, .74, .92, HEAD)
    block(m, (a - .02, -.52, 1.0), (a + .016, .52, 1.46), INK, "plastic", .02)
    block(m, (a - .1, -hy + .02, .46), (a + .08, hy - .02, .68), STEEL, "metal", .02)
    mirrors(m, a - .3, hy - .02, 2.0, .24, INK)
    seams(m, (split + .32,), hy, .8, roof - .2)


def frame(m: Model, x0: float, x1: float) -> None:
    side_box(m, x0, x1, .62, .9, .4, .14, INK, "metal")
    lamp_pair(m, x0 - .02, x0 + .04, .74, 1.08, .64, .82, TAIL)
    block(m, (x0, -1.1, .56), (x0 + .1, 1.1, .66), STEEL, "metal", .01)


HEAVY = Wheels((2.85, -1.6, -2.62), .47, .3, 1.225, 1.18)


def refuse(m: Model, w: float, d: float, h: float) -> None:
    flat_cab(m, 3.9, 2.05, WHITE)
    frame(m, -3.3, 2.1)
    shell(m, [(-2.5, 1.16, .92, 3.1, .3), (-2.4, 1.2, .9, 3.2, .34), (1.8, 1.2, .9, 3.2, .34), (1.92, 1.14, .94, 3.1, .3)], GREEN, "paint")
    if not m.far:
        for k in range(6):
            x = -2.0 + k * .7
            limb(m, [(x, -1.21, 1.2), (x, -1.21, 2.8), (x, -1.0, 3.14), (x, 1.0, 3.14), (x, 1.21, 2.8), (x, 1.21, 1.2)], .035, "#28693f", "paint", (8, 5))
    m.prism([(-2.5, .8), (-2.5, 3.1), (-3.1, 3.0), (-3.86, 1.9), (-3.9, .7), (-3.5, .56)], -1.14, 1.14, GREEN, "paint", "Y", .06)
    block(m, (-3.92, -.98, .86), (-3.5, .98, 1.72), INK, "metal", .03)
    for side in (-1., 1.):
        limb(m, [(-2.6, side * 1.18, 2.9), (-3.5, side * 1.18, 1.5)], .05, CHROME, "metal")
        block(m, (-3.9, side * 1.0, 1.8), (-3.8, side * 1.13, 2.0), TAIL, "glass")
    beacons(m, 2.6, 2.8, .5, AMBER)
    wheelset(m, HEAVY, GREEN, arches=0)


def fire_engine(m: Model, w: float, d: float, h: float) -> None:
    flat_cab(m, 3.9, 1.35, RED, 2.72)
    side_box(m, 1.62, 2.4, 1.66, 2.44, 1.176, .014, GLASS, "glass")
    frame(m, -3.88, 1.4)
    shell(m, [(-3.86, 1.16, .62, 2.6, .06), (1.24, 1.16, .62, 2.6, .06)], RED, "paint")
    for k in range(4):
        side_box(m, -3.6 + k * 1.2, -2.56 + k * 1.2, 1.1 if k in (1, 2) else .8, 2.36, 1.155, .012, CHROME, "metal")
        if not m.far:
            for j in range(6):
                z = 1.2 + j * .19
                side_box(m, -3.6 + k * 1.2, -2.56 + k * 1.2, z, z + .02, 1.166, .006, STEEL, "metal")
    side_box(m, -3.86, 3.7, .96, 1.06, 1.176, .012, "#e6dd4e", "paint")
    for side in (-1., 1.):
        limb(m, [(-3.7, side * .3, 2.82), (2.6, side * .3, 3.04)], .04, CHROME, "metal")
    for k in range(6 if m.far else 15):
        t = (k + .5) / (6 if m.far else 15)
        x = -3.7 + 6.3 * t
        limb(m, [(x, -.3, 2.82 + .22 * t), (x, .3, 2.82 + .22 * t)], .024, CHROME, "metal", (6, 5))
    post(m, -2.9, 0., 2.55, 2.8, .3, INK, "metal")
    limb(m, [(1.0, -.7, 2.58), (1.0, -.7, 3.0), (1.7, -.7, 3.1)], .05, INK, "metal")
    beacons(m, 3.3, 2.72, .9)
    wheelset(m, Wheels((2.7, -2.0), .5, .32, 1.225, 1.18), RED, arches=1)


def tipper(m: Model, w: float, d: float, h: float) -> None:
    flat_cab(m, 3.9, 2.2, YELLOW)
    frame(m, -3.7, 2.3)
    m.prism([(-3.85, 1.2), (-3.5, 1.02), (1.95, 1.02), (2.0, 2.5), (2.7, 2.72), (2.7, 2.8), (1.9, 2.62), (1.9, 2.4), (-3.85, 2.2)], -1.2, -1.1, "#5a6469", "metal", "Y")
    m.prism([(-3.85, 1.2), (-3.5, 1.02), (1.95, 1.02), (2.0, 2.5), (2.7, 2.72), (2.7, 2.8), (1.9, 2.62), (1.9, 2.4), (-3.85, 2.2)], 1.1, 1.2, "#5a6469", "metal", "Y")
    block(m, (-3.6, -1.12, 1.02), (1.96, 1.12, 1.16), "#5a6469", "metal")
    block(m, (1.86, -1.12, 1.02), (1.98, 1.12, 2.66), "#5a6469", "metal")
    block(m, (1.9, -1.2, 2.72), (2.72, 1.2, 2.8), "#5a6469", "metal", .01)
    m.prism([(-3.86, 1.2), (-3.76, 1.16), (-3.76, 2.2), (-3.86, 2.2)], -1.12, 1.12, "#4c555a", "metal", "Y")
    heap(m, -.9, 2.35, 2.0, 1.05, .62)
    if not m.far:
        for k in range(6):
            side_box(m, -3.3 + k * .95, -3.2 + k * .95, 1.06, 2.36, 1.196, .05, "#4c555a", "metal")
    wheelset(m, HEAVY, YELLOW, arches=1)


def heap(m: Model, x: float, z: float, a: float, b: float, h: float) -> None:
    ball(m, (x, 0., z - h * .55), (a * 1.25, b * 1.02, h), "#8d7a5e", "concrete", (24, 14))
    block(m, (x - a * 1.35, -b * 1.05, z - 1.), (x + a * 1.35, b * 1.05, z - .5), "#8d7a5e", "concrete")


def tanker(m: Model, w: float, d: float, h: float) -> None:
    flat_cab(m, 3.9, 2.2, BLUE)
    frame(m, -3.85, 2.3)
    body_x(m, [(-3.86, 1.1, 2.7, .6), (-3.72, .98, 2.86, 1.05), (1.8, .98, 2.86, 1.05), (1.94, 1.1, 2.7, .6)], CHROME, "metal", 2.2, steps=(16, 6))
    for x in (-2.5, -.95, .6):
        if not m.far:
            m.cylinder((x, 0., 1.92), "X", 1.0, .05, STEEL, "metal", m.seg(40, 24))
        post(m, x + .1, 0., 2.8, 2.98, .24, STEEL, "metal", (20, 12))
    side_box(m, -3.6, 1.7, 1.78, 2.0, 1.03, .03, BLUE, "paint")
    block(m, (-3.2, -.3, 2.86), (1.2, .3, 2.89), INK, "metal")
    limb(m, [(-3.8, .5, .9), (-3.8, .5, 2.7), (-3.55, .5, 2.8)], .025, INK, "metal")
    limb(m, [(-3.8, .15, .9), (-3.8, .15, 2.75), (-3.55, .15, 2.88)], .025, INK, "metal")
    side_box(m, -1.3, .8, .62, .94, 1.0, .16, INK, "metal")
    wheelset(m, HEAVY, BLUE, arches=1)


def double_decker(m: Model, w: float, d: float, h: float) -> None:
    a, hy = 5.4, 1.24
    shell(m, [(-a, hy - .06, .38, 4.2, .16), (-a + .1, hy, .34, 4.32, .22), (a - .3, hy, .34, 4.32, .24), (a - .06, hy - .02, .36, 3.2, .2), (a, hy - .08, .42, 1.2, .16)],
          RED, "paint")
    for z0, z1 in ((1.3, 2.12), (2.94, 3.8)):
        side_box(m, -a + .5, a - .7, z0, z1, hy - .004, .014, GLASS, "glass")
        if not m.far:
            for k in range(8):
                side_box(m, -a + 1.6 + k * 1.1, -a + 1.66 + k * 1.1, z0, z1, hy + .008, .008, RED, "paint")
    pane(m, (a - .27, 3.86), (a - .08, 2.95), hy - .14, GLASS, "glass", .03)
    pane(m, (a - .055, 2.3), (a - .005, 1.22), hy - .12, GLASS, "glass", .03)
    block(m, (a - .1, -.8, 2.44), (a - .01, .8, 2.8), INK, "plastic", .01)
    block(m, (a - .05, -.7, 2.52), (a + .0, .7, 2.72), AMBER, "glow")
    lamp_pair(m, a - .05, a + .012, .72, 1.04, .62, .8, HEAD)
    lamp_pair(m, -a - .012, -a + .04, .96, 1.12, .7, 1.2, TAIL)
    block(m, (-a - .012, -.8, 3.0), (-a + .02, .8, 3.7), GLASS, "glass")
    block(m, (-a - .012, -.7, .7), (-a + .02, .7, 1.4), INK, "metal")
    block(m, (a - 1.75, -hy - .014, .46), (a - .65, -hy + .02, 2.3), INK, "plastic")
    block(m, (a - 1.7, -hy - .022, .56), (a - .7, -hy, 2.22), GLASS, "glass")
    side_box(m, -a + .1, a - .1, 2.34, 2.42, hy - .002, .01, CREAM, "paint")
    mirrors(m, a - .2, hy - .02, 2.0, .2, INK)
    wheelset(m, Wheels((3.35, -2.75), .5, .3, 1.275, 1.24), RED)


def tram(m: Model, w: float, d: float, h: float) -> None:
    a, hy = 6., 1.22
    for lo, hi, sign in ((-a, -.35, -1.), (.35, a, 1.)):
        ends = [(lo, hy - .22, .4, 2.7, .2), (lo + .6, hy, .26, 3.2, .24), (hi, hy, .26, 3.2, .2)] if sign < 0 else \
            [(lo, hy, .26, 3.2, .2), (hi - .6, hy, .26, 3.2, .24), (hi, hy - .22, .4, 2.7, .2)]
        shell(m, ends, CREAM, "paint")
        for k in range(3):
            x = lo + (.95 if sign < 0 else .25) + k * 1.5
            side_box(m, x, x + 1.3, 1.24, 2.5, hy - .004, .014, GLASS, "glass")
        side_box(m, lo + (.6 if sign < 0 else 0.), hi - (0. if sign < 0 else .6), .5, 1.06, hy - .002, .014, GREEN, "paint")
        x = sign * a
        block(m, (x - sign * .05, -.86, 1.3), (x + sign * .012, .86, 2.52), GLASS, "glass", .02)
        block(m, (x - sign * .3, -.6, 2.72), (x - sign * .06, .6, 2.94), INK, "plastic", .02)
        lamp_pair(m, x - sign * .04, x + sign * .02, .5, .82, .74, .94, HEAD if sign > 0 else TAIL)
    shell(m, [(-.42, hy - .1, .5, 3.08, .1), (.42, hy - .1, .5, 3.08, .1)], INK, "rubber")
    if not m.far:
        for k in range(5):
            shell(m, [(-.34 + k * .16, hy - .04, .46, 3.13, .1), (-.3 + k * .16, hy - .04, .46, 3.13, .1)], "#343c42", "rubber")
    for x in (-3.4, 3.4):
        block(m, (x - .9, -.6, 3.18), (x + .9, .6, 3.36), STEEL, "metal", .05)
        block(m, (x - 1.15, -1.18, .08), (x + 1.15, 1.18, .5), INK, "metal", .02)
        for u in (-.7, .7):
            for side in (-1., 1.):
                m.cylinder((x + u, side * 1.14, .32), "Y", .32, .12, STEEL, "metal", m.seg(24, 14))
    limb(m, [(-2.9, 0., 3.34), (-2.0, 0., 3.75), (-2.8, 0., 4.15)], .035, INK, "metal")
    limb(m, [(-2.8, -.6, 4.1), (-2.8, -.45, 4.16), (-2.8, .45, 4.16), (-2.8, .6, 4.1)], .03, STEEL, "metal")


def hoop(m: Model, x: float, y: float, r: float, thick: float, color: str = TYRE, part: str = "rubber") -> None:
    n = 4 if m.far else m.seg(10, 6)
    profile = [(r - thick + thick * math.cos(math.tau * k / n), thick * math.sin(math.tau * k / n)) for k in range(n)]
    lathe(m, (x, y, r), (0., 1., 0.), profile, 12 if m.far else m.seg(40, 24), color, part, loop=True)


def spoked(m: Model, x: float, y: float, r: float, count: int, thick: float = .006) -> None:
    m.cylinder((x, y, r), "Y", .03, .08, CHROME, "metal", m.seg(12, 8))
    if m.far:
        return
    for k in range(count):
        a = math.tau * k / count
        m.rod((x + .02 * math.cos(a), y + .02 * (-1) ** k, r + .02 * math.sin(a)), (x + (r - .03) * math.cos(a), y, r + (r - .03) * math.sin(a)), thick, CHROME,
              "metal", 4)


def saddle(m: Model, x: float, z: float) -> None:
    body_x(m, [(x - .13, z - .03, z + .02, .07), (x - .04, z - .035, z + .03, .075), (x + .14, z - .01, z + .02, .02)], INK, "fabric", 2.4, around=(16, 8), steps=(10, 4))


def bicycle(m: Model, w: float, d: float, h: float) -> None:
    r, back, front = .34, -.52, .54
    for x in (back, front):
        hoop(m, x, 0., r, .022)
        spoked(m, x, 0., r, 12)
    crank, seat, head = (-.08, 0., .29), (-.24, 0., .84), (.36, 0., .82)
    tubes = [(crank, seat), (crank, (.4, 0., .7)), ((-.2, 0., .75), head), ((back, 0., r), crank), ((back, 0., r), (-.2, 0., .75))]
    for a, b in tubes:
        limb(m, [a, b], .017, TEAL_FRAME, "paint", (10, 6))
    limb(m, [(front, 0., r), (.42, 0., .66), (.35, 0., .98)], .016, INK, "metal", (10, 6))
    limb(m, [(seat[0], 0., .82), (-.27, 0., .95)], .013, CHROME, "metal", (8, 5))
    saddle(m, -.26, .98)
    limb(m, [(.28, -.28, 1.02), (.38, -.14, 1.03), (.38, .14, 1.03), (.28, .28, 1.02)], .012, INK, "metal", (8, 5))
    m.cylinder(crank, "Y", .09, .02, CHROME, "metal", m.seg(24, 12))
    limb(m, [(-.08, -.06, .29), (.06, -.07, .18), (.06, -.14, .18)], .011, INK, "metal", (6, 5))
    limb(m, [(-.08, .06, .29), (-.22, .07, .4), (-.22, .14, .4)], .011, INK, "metal", (6, 5))
    basket(m, .42, .66, .96, .2, .3)


TEAL_FRAME = "#1f7f86"


def basket(m: Model, x: float, z0: float, z1: float, length: float, width: float) -> None:
    lo, hi = (x + .02, -width / 2, z0 + .1), (x + .02 + length, width / 2, z1)
    block(m, lo, (hi[0], hi[1], lo[2] + .015), "#8a6a45", "wood")
    for y in (lo[1], hi[1] - .012):
        block(m, (lo[0], y, lo[2]), (hi[0], y + .012, hi[2]), "#8a6a45", "wood")
    for u in (lo[0], hi[0] - .012):
        block(m, (u, lo[1], lo[2]), (u + .012, hi[1], hi[2]), "#8a6a45", "wood")


def cargo_bike(m: Model, w: float, d: float, h: float) -> None:
    hoop(m, -.95, 0., .34, .026)
    spoked(m, -.95, 0., .34, 12)
    hoop(m, 1.08, 0., .26, .026)
    spoked(m, 1.08, 0., .26, 10)
    for side in (-1., 1.):
        block(m, (.0, side * .3 - .012, .34), (.82, side * .3 + .012, .84), "#b98d5c", "wood", .004)
    block(m, (-.02, -.3, .3), (.82, .3, .34), "#b98d5c", "wood")
    block(m, (-.02, -.3, .32), (.01, .3, .9), "#b98d5c", "wood")
    block(m, (.8, -.3, .32), (.83, .3, .8), "#b98d5c", "wood")
    block(m, (.08, -.24, .34), (.46, .2, .74), "#c9a06a", "cardboard", .008)
    block(m, (.48, -.2, .34), (.76, .24, .66), "#4f7ea3", "plastic", .02)
    limb(m, [(-.42, 0., .3), (-.1, 0., .26), (.86, 0., .26), (.98, 0., .5)], .026, ORANGE, "paint")
    limb(m, [(-.42, 0., .3), (-.58, 0., .86)], .022, ORANGE, "paint")
    limb(m, [(-.16, 0., .28), (-.2, 0., .98)], .022, ORANGE, "paint")
    limb(m, [(-.55, 0., .74), (-.2, 0., .72)], .02, ORANGE, "paint")
    limb(m, [(-.95, 0., .34), (-.42, 0., .3)], .016, ORANGE, "paint")
    limb(m, [(-.95, 0., .34), (-.55, 0., .74)], .016, ORANGE, "paint")
    limb(m, [(.98, 0., .5), (1.08, 0., .26)], .02, INK, "metal")
    limb(m, [(-.59, 0., .86), (-.61, 0., .97)], .014, CHROME, "metal", (8, 5))
    saddle(m, -.6, 1.0)
    limb(m, [(-.32, -.3, 1.08), (-.2, -.16, 1.06), (-.2, .16, 1.06), (-.32, .3, 1.08)], .013, INK, "metal", (8, 5))
    m.cylinder((-.42, 0., .3), "Y", .1, .03, INK, "metal", m.seg(24, 12))
    block(m, (-1.2, -.08, .74), (-.7, .08, .77), INK, "metal")


def moped(m: Model, w: float, d: float, h: float) -> None:
    for x in (-.62, .64):
        hoop(m, x, 0., .23, .05)
        m.cylinder((x, 0., .23), "Y", .15, .07, CHROME, "metal", m.seg(20, 10))
    body_x(m, [(-.92, .5, .6, .08), (-.78, .36, .78, .16), (-.4, .3, .76, .17), (-.14, .28, .5, .13), (-.08, .28, .34, .12)], MINT, power=2.8, around=(24, 14), steps=(18, 8))
    block(m, (-.2, -.15, .24), (.34, .15, .3), INK, "plastic", .02)
    tier_z(m, [(.28, .28, .38, .16), (.6, .33, .44, .19), (.86, .3, .4, .15), (.98, .27, .36, .08)], MINT, power=4., around=(24, 14))
    body_x(m, [(.44, .34, .44, .03), (.62, .4, .5, .08), (.86, .3, .4, .05)], MINT, power=2.4, around=(20, 10), steps=(12, 5))
    limb(m, [(.64, .06, .24), (.36, .04, .8)], .024, CHROME, "metal")
    body_x(m, [(-.82, .76, .84, .1), (-.5, .75, .85, .14), (-.16, .74, .82, .1)], INK, "fabric", 3., around=(20, 12), steps=(12, 5))
    limb(m, [(.18, -.32, 1.02), (.3, -.12, 1.0), (.3, .12, 1.0), (.18, .32, 1.02)], .016, INK, "metal")
    m.cylinder((.38, 0., .9), "X", .07, .06, HEAD, "glass", m.seg(18, 10))
    block(m, (-.94, -.05, .6), (-.9, .05, .67), TAIL, "glass")
    for side in (-1., 1.):
        limb(m, [(.28, side * .2, 1.0), (.26, side * .3, 1.2)], .006, INK, "metal", (6, 4))
        ball(m, (.26, side * .31, 1.22), (.015, .06, .05), INK, "plastic", (12, 6))
    tier_z(m, [(.86, -1.0, -.62, .18), (.88, -1.02, -.6, .2), (1.18, -1.02, -.6, .2), (1.22, -.98, -.64, .16)], RED, "plastic", 7., around=(28, 16))


MINT = "#8cc7b1"


def motorbike(m: Model, w: float, d: float, h: float) -> None:
    for x in (-.72, .74):
        hoop(m, x, 0., .32, .06)
        m.cylinder((x, 0., .32), "Y", .2, .05, CHROME, "metal", m.seg(20, 10))
    body_x(m, [(-.16, .74, .84, .09), (.05, .7, .98, .15), (.3, .7, .98, .15), (.44, .78, .9, .07)], BLUE, power=2.4, around=(24, 14), steps=(16, 7))
    body_x(m, [(-.92, .84, .92, .06), (-.6, .76, .88, .12), (-.12, .74, .84, .12)], INK, "fabric", 3., around=(20, 12), steps=(12, 5))
    block(m, (-.2, -.16, .3), (.28, .16, .66), STEEL, "metal", .04)
    for k in range(1 if m.far else 5):
        block(m, (-.12, -.19, .44 + k * .045), (.24, .19, .46 + k * .045), CHROME, "metal")
    limb(m, [(.74, .08, .32), (.42, .07, .98)], .024, CHROME, "metal")
    limb(m, [(.74, -.08, .32), (.42, -.07, .98)], .024, CHROME, "metal")
    limb(m, [(-.72, .08, .32), (-.2, .08, .42)], .026, INK, "metal")
    limb(m, [(-.72, -.08, .32), (-.2, -.08, .42)], .026, INK, "metal")
    limb(m, [(-.62, .09, .38), (-.5, .1, .74)], .022, ORANGE, "metal")
    limb(m, [(.2, -.17, .42), (.1, -.19, .24), (-.4, -.2, .24), (-.9, -.2, .32)], [.03, .03, .035, .05], CHROME, "metal")
    limb(m, [(.26, -.36, 1.0), (.4, -.16, 1.04), (.4, .16, 1.04), (.26, .36, 1.0)], .016, INK, "metal")
    spun(m, (.5, 0., .92), [(.08, 0.), (.1, .05), (.09, .1)], HEAD, "glass", (1., 0., 0.), (20, 12))
    body_x(m, [(.44, .62, .68, .03), (.74, .66, .72, .07), (1.0, .5, .56, .05)], BLUE, power=3., around=(16, 10), steps=(10, 4))
    block(m, (-.98, -.05, .8), (-.92, .05, .86), TAIL, "glass")
    for side in (-1., 1.):
        limb(m, [(.36, side * .24, 1.02), (.32, side * .34, 1.16)], .007, INK, "metal", (6, 4))
        ball(m, (.31, side * .35, 1.18), (.012, .05, .035), INK, "plastic", (12, 6))


def sweeper(m: Model, w: float, d: float, h: float) -> None:
    shell(m, [(-2.0, .74, .5, 1.96, .12), (-1.9, .78, .46, 2.04, .16), (.3, .78, .46, 2.04, .16), (.42, .72, .5, 1.96, .12)], ORANGE, "paint")
    shell(m, [(.4, .72, .46, 1.98, .12), (.5, .74, .44, 2.06, .16), (1.4, .74, .44, 2.06, .2), (1.78, .68, .46, 1.1, .16), (1.84, .6, .5, .9, .1)], WHITE, "paint")
    pane(m, along((1.4, 2.06), (1.78, 1.1), .1), along((1.4, 2.06), (1.78, 1.1), .97), .6, GLASS, "glass", .02)
    side_box(m, .62, 1.38, 1.04, 1.86, .736, .014, GLASS, "glass")
    lamp_pair(m, 1.76, 1.85, .34, .54, .62, .74, HEAD)
    lamp_pair(m, -2.02, -1.96, .5, .68, .7, .96, TAIL)
    for side in (-1., 1.):
        spun(m, (1.7, side * .72, .03), [(.36, 0.), (.3, .12), (.14, .2), (.1, .3)], "#3c474d", "rubber", seg=(28, 16))
        limb(m, [(1.7, side * .72, .28), (1.3, side * .5, .5)], .035, STEEL, "metal")
    limb(m, [(.9, 0., .1), (-.2, 0., .3), (-.6, 0., .6)], .13, INK, "rubber")
    beacons(m, .8, 2.06, .4, AMBER)
    side_box(m, -1.8, .2, 1.0, 1.14, .776, .01, INK, "paint")
    wheelset(m, Wheels((.98, -1.2), .33, .2, .8, .78), ORANGE, arches=0)


def food_truck(m: Model, w: float, d: float, h: float) -> None:
    hy, body = 1.05, "#3f8f8a"
    nosed(m, 2.9, .98, 2.1, 1.7, body)
    shell(m, [(-2.9, hy - .03, .46, 2.72, .1), (-2.84, hy, .44, 2.8, .14), (1.36, hy, .44, 2.8, .14), (1.5, hy - .06, .48, 2.7, .12)], body, "paint")
    block(m, (-2.2, -hy - .012, 1.3), (.7, -hy + .02, 2.2), "#30383d", "plastic")
    block(m, (-2.3, -hy - .34, 1.22), (.8, -hy, 1.28), CREAM, "wood", .01)
    stripes = 6 if m.far else 10
    for k in range(stripes):
        x0, x1 = -2.3 + 3.1 * k / stripes, -2.3 + 3.1 * (k + 1) / stripes
        rows = [[(x0, -hy, 2.56), (x1, -hy, 2.56), (x1, -hy, 2.52), (x0, -hy, 2.52)],
                [(x0, -hy - .8, 2.24), (x1, -hy - .8, 2.24), (x1, -hy - .8, 2.2), (x0, -hy - .8, 2.2)]]
        awning_strip(m, rows, RED if k % 2 else CREAM)
    block(m, (-1.9, -hy + .02, 2.84), (.4, -hy + .1, 3.24), CREAM, "wood", .02)
    for k in range(5):
        ball(m, (-1.6 + k * .42, -hy + .01, 3.04), (.12, .02, .12), RED if k % 2 else YELLOW, "label", (12, 8))
    post(m, -2.4, .5, 2.76, 3.02, .16, STEEL, "metal", (18, 10))
    side_box(m, -2.86, 1.4, .62, .8, hy - .002, .01, CREAM, "paint")
    wheelset(m, Wheels((1.98, -1.72), .37, .25, 1.06, 1.05), body)


def awning_strip(m: Model, rows: Sequence[Sequence[tuple[float, float, float]]], color: str) -> None:
    skin(m, rows, color, "fabric")


def vehicle(name: str, size: tuple[float, float, float], build: Build, variant: str = "vehicle") -> Spec:
    return prop(name, FAMILY, size, build, variant)


SPECS = (
    vehicle("traffic_saloon", (4.4, 2., 1.4), saloon), vehicle("traffic_estate", (4.4, 2., 1.8), estate),
    vehicle("traffic_suv", (4.55, 2.1, 1.78), suv), vehicle("traffic_roadster", (4.1, 1.86, 1.2), roadster),
    vehicle("traffic_micro", (2.8, 1.76, 1.54), micro), vehicle("traffic_cab", (4.6, 1.98, 1.92), cab),
    vehicle("traffic_pickup", (5.7, 2.14, 1.78), pickup), vehicle("traffic_minibus", (5.7, 2.32, 2.74), minibus),
    vehicle("traffic_parcel_van", (5.8, 2.32, 2.92), parcel_van), vehicle("traffic_ambulance", (5.7, 2.32, 2.92), ambulance),
    vehicle("traffic_refuse_truck", (7.9, 2.8, 3.2), refuse), vehicle("traffic_fire_engine", (7.86, 2.8, 3.14), fire_engine),
    vehicle("traffic_tipper", (7.84, 2.8, 2.8), tipper), vehicle("traffic_tanker", (7.84, 2.8, 3.), tanker),
    vehicle("traffic_double_decker", (10.8, 2.84, 4.32), double_decker), vehicle("traffic_tram", (12.04, 2.47, 4.18), tram),
    vehicle("traffic_bicycle", (1.76, .56, 1.04), bicycle, "cycle"), vehicle("traffic_cargo_bike", (2.62, .64, 1.09), cargo_bike, "cycle"),
    vehicle("traffic_moped", (1.92, .74, 1.27), moped, "cycle"), vehicle("traffic_motorbike", (2.1, .8, 1.22), motorbike, "cycle"),
    vehicle("traffic_sweeper", (4.1, 2.16, 2.22), sweeper), vehicle("traffic_food_truck", (5.8, 2.9, 3.24), food_truck),
)
