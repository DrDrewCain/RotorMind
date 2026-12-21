# Drone paths

`scripts/drone_paths.js` finds and prices drone paths across a city under planner limits. It has no imports. The planner in `flight.js` can call it, and so can the page and the recorder. Its tests are in `tests/unit/drone_paths.test.mjs`. `scripts/drone_q0.js` produced the tables below.

These limits are limits of the simulator. They do not make a flight legal anywhere.

## Limits

| Limit | Value | Where it comes from |
|---|---|---|
| Floor | 46 m above the ground, en route | Our choice. It lies inside the 150-400 ft range that search results report for delivery drones (Zipline, Amazon MK30 FAA assessments). Those two FAA documents refused automated reading (HTTP 403) and have not been read at the source. |
| Ceiling | 122 m above the ground, or 122 m above the top of a building within 122 m horizontally | 14 CFR 107.51(b), read at the source: 400 ft above ground level, unless within a 400 ft radius of a structure and no higher than 400 ft above its immediate uppermost limit. |
| Wall distance | 5 m | Our assumption (see below). |
| Roof distance | 5 m above the roofs below, en route | Our assumption (see below). `--roof 2` in `drone_q0.js` gives back today's 2 m. |
| Today's clearance | 1.8 m sideways, 2 m above roofs, lowest height 3.4 m | `flight.js` (0.45, 0.5 and 0.85 units at 4 m per unit in Chicago). |

The floor, the wall distance and the roof distance do not apply to the straight climb and descent at a pickup, a drop, a charger or the home pad. Any flight away from the pad keeps all three.

### Why 5 m to walls

- **Our own physics.** Drag area 0.113 m² (energy.js, from 30 degrees of pitch at 23 m/s). Mass 6.47 kg. Air density 1.225 kg/m³.
- **Gust force.** Drag is 4.43 N at 8 m/s and 11.70 N at 13 m/s. A step gust from 8 to 13 m/s therefore adds 7.27 N, or 1.12 m/s².
- **Drift.** If the drone reacts after t seconds and then brakes at 5 m/s², it drifts 1/2 a t² + (a t)²/(2 x 5):
  - 0.17 m at t = 0.5 s;
  - 0.69 m at 1 s;
  - 2.75 m at 2 s.
- **Total.** Half-span to the propeller tip (0.45 + 0.27 m) + GNSS error (1.5 m, DJI M350 hovering accuracy) + drift at 2 s = 4.96 m.

Assumptions:
- the gust is a step;
- the reaction time is 2 s;
- GNSS is as accurate as under open sky (street canyons are worse);
- the wind field has no sideways or vertical gusts.

A 13 m/s gust is above the M350's published 12 m/s wind limit. `energy.js` carries `windLimit: 12`, but nothing reads it.

### Why 5 m above roofs

- **The map.** Building heights in the map are often wrong by more than 2 m. Nothing that stands on a roof (tanks, masts, railings) is in the map at all.
- **The wind.** With today's 2 m, three Chicago legs (S4/1, S11/1 and S17/1) kept only 2 m over the roofs. They were refused for wind in a quarter of all hours in the street-wind check.

**What it costs** (option 0, same legs, 46 m floor, 5 m to walls):

| City | 2 m above roofs | 5 m above roofs |
|---|---|---|
| Chicago, 34 traced legs | 2,276 s, 481 Wh | 2,328 s (+2.3%), 492 Wh (+2.3%) |
| Hong Kong, 15 drawn legs | 930 s, 197 Wh | 928 s (-0.2%), 197 Wh (-0.2%) |

- **Which legs pay.** In Chicago, 16 legs pay and 16 do not change. The largest costs are on S3/1 (+8.6 s, +11%), S11/0 (+5.2 s, +17%, a short leg), and S8/1 and S10/1 (+5.2 s each). S4/1, S11/1 and S17/1 pay 2.7 s each (+3.6%). In Hong Kong, 7 legs pay between 1.0 and 2.9 s each (+1.4% to +3.9%).
- **Why the Hong Kong total falls.** Two legs came out cheaper under the stricter rule. One of them, 正斗粥麵專家 to the Secretary for Justice's Office, fell from 89.0 to 76.1 s. A stricter rule cannot shorten the best path. The search did not stop early: it finds the best path for a price that has no turns in it, and that path flew worse than the one under the stricter rule (6 turns against 2; see "Turns" under "Search"). Without those two legs the cost is +1.6% in Hong Kong. Without its own two such legs (1.5 and 1.8 s cheaper), the cost is +2.6% in Chicago.
- **Amsterdam was not rerun.** The tallest roof under its legs is 33 m (today's planner flies at 35 m without a floor). 33 m plus 5 m is still below the 46 m floor.

## Results

Each leg is flown along three paths, all priced the same way:
- the search's fastest;
- the search's cheapest;
- the stepped straight line.

Option 0 is the faster of the three. The planner is today's single level over the tallest roof on the line, raised where it must be to keep the wall distance.

**Headline:** a 46 m floor, the ceiling rule, 5 m to walls, with turns and braking priced. This table and the three below were made with today's 2 m above roofs. For 5 m above roofs, see "Why 5 m above roofs".

| City | Planner | Option 0 |
|---|---|---|
| Chicago, 34 traced legs (16.4 km) | 4,298 s, 922 Wh | 2,276 s (-47%), 481 Wh (-48%) |
| Hong Kong, 15 drawn legs (7.6 km) | 1,743 s, 374 Wh | 930 s (-47%), 197 Wh (-47%) |
| Amsterdam, 15 drawn legs (7.75 km) | 774 s, 164 Wh | 774 s (0%), 164 Wh (0%) |

What the headline means:
- In Amsterdam every roof is under the floor, so the straight line at the floor is already the best path.
- Today's path breaks the ceiling rule on 5 of 34 legs in Chicago and 6 of 15 in Hong Kong. It holds one level over the tallest tower and is then more than 122 m above the ground far from that tower.
- At 10 m to walls the gain collapses. In most of those legs (30 of 34 in Chicago) the pad lies within 10 m of a building, so the drone must climb above that building before it can move sideways. A narrow street is rarely the cause.

**Pad-forced** in the tables below counts legs whose searched top is more than 8 m above the floor and set by the walls near the pad.


### Chicago, 34 traced legs

| Floor | Wall | Planner s / Wh / top | Option 0 s | Option 0 Wh | Search top | Pad-forced |
|---|---|---|---|---|---|---|
| none (no ceiling rule) | 1.8 m | 4043 / 866 / 187 m | 1902 (-53%) | 398 (-54%) | 24 m | 8 of 34 |
| none | 1.8 m | 4123 / 884 / 203 m | 1902 (-54%) | 398 (-55%) | 24 m | 8 of 34 |
| none | 5 m | 4250 / 911 / 212 m | 2230 (-48%) | 470 (-48%) | 44 m | 18 of 34 |
| none | 10 m | 4389 / 941 / 212 m | 3456 (-21%) | 737 (-22%) | 156 m | 32 of 34 |
| 46 m | 1.8 m | 4173 / 895 / 203 m | 2047 (-51%) | 432 (-52%) | 48 m | 4 of 34 |
| 46 m | 5 m | 4298 / 922 / 212 m | 2276 (-47%) | 481 (-48%) | 56 m | 13 of 34 |
| 46 m | 10 m | 4407 / 945 / 212 m | 3453 (-22%) | 737 (-22%) | 156 m | 30 of 34 |
| 60 m | 1.8 m | 4205 / 901 / 203 m | 2110 (-50%) | 446 (-50%) | 60 m | 1 of 34 |
| 60 m | 5 m | 4330 / 929 / 212 m | 2310 (-47%) | 490 (-47%) | 60 m | 4 of 34 |
| 60 m | 10 m | 4425 / 949 / 212 m | 3455 (-22%) | 737 (-22%) | 156 m | 28 of 34 |
| 90 m | 1.8 m | 4272 / 916 / 203 m | 2511 (-41%) | 534 (-42%) | 92 m | 1 of 34 |
| 90 m | 5 m | 4397 / 943 / 212 m | 2643 (-40%) | 562 (-40%) | 92 m | 4 of 34 |
| 90 m | 10 m | 4466 / 958 / 212 m | 3527 (-21%) | 753 (-21%) | 156 m | 28 of 34 |
| 120 m | 1.8 m | 4340 / 931 / 203 m | 2968 (-32%) | 633 (-32%) | 120 m | 1 of 34 |
| 120 m | 5 m | 4465 / 958 / 212 m | 3039 (-32%) | 648 (-32%) | 120 m | 4 of 34 |
| 120 m | 10 m | 4506 / 967 / 212 m | 3588 (-20%) | 766 (-21%) | 156 m | 24 of 34 |

### Hong Kong, 15 drawn legs

| Floor | Wall | Planner s / Wh / top | Option 0 s | Option 0 Wh | Search top | Pad-forced |
|---|---|---|---|---|---|---|
| none (no ceiling rule) | 1.8 m | 1691 / 363 / 162 m | 910 (-46%) | 192 (-47%) | 44 m | 2 of 15 |
| none | 1.8 m | 1707 / 366 / 163 m | 910 (-47%) | 192 (-48%) | 44 m | 2 of 15 |
| none | 5 m | 1727 / 371 / 163 m | 942 (-45%) | 199 (-46%) | 44 m | 3 of 15 |
| none | 10 m | 1768 / 379 / 163 m | 1088 (-38%) | 231 (-39%) | 76 m | 12 of 15 |
| 46 m | 1.8 m | 1723 / 370 / 163 m | 890 (-48%) | 189 (-49%) | 52 m | 2 of 15 |
| 46 m | 5 m | 1743 / 374 / 163 m | 930 (-47%) | 197 (-47%) | 52 m | 3 of 15 |
| 46 m | 10 m | 1768 / 379 / 163 m | 1067 (-40%) | 226 (-40%) | 76 m | 10 of 15 |
| 60 m | 1.8 m | 1729 / 371 / 163 m | 904 (-48%) | 192 (-48%) | 60 m | 2 of 15 |
| 60 m | 5 m | 1750 / 375 / 163 m | 954 (-45%) | 203 (-46%) | 60 m | 3 of 15 |
| 60 m | 10 m | 1768 / 379 / 163 m | 1046 (-41%) | 222 (-41%) | 76 m | 9 of 15 |
| 90 m | 1.8 m | 1743 / 374 / 163 m | 1079 (-38%) | 230 (-38%) | 92 m | 0 of 15 |
| 90 m | 5 m | 1763 / 378 / 163 m | 1080 (-39%) | 230 (-39%) | 92 m | 0 of 15 |
| 90 m | 10 m | 1776 / 381 / 163 m | 1089 (-39%) | 232 (-39%) | 92 m | 0 of 15 |
| 120 m | 1.8 m | 1793 / 385 / 163 m | 1267 (-29%) | 271 (-30%) | 120 m | 0 of 15 |
| 120 m | 5 m | 1813 / 389 / 163 m | 1267 (-30%) | 271 (-30%) | 120 m | 0 of 15 |
| 120 m | 10 m | 1817 / 390 / 163 m | 1271 (-30%) | 272 (-30%) | 120 m | 0 of 15 |

### Amsterdam, 15 drawn legs

| Floor | Wall | Planner s / Wh / top | Option 0 s | Option 0 Wh | Search top | Pad-forced |
|---|---|---|---|---|---|---|
| none (no ceiling rule) | 1.8 m | 676 / 143 / 35 m | 680 (+1%) | 144 (+1%) | 24 m | 1 of 15 |
| none | 1.8 m | 679 / 143 / 35 m | 680 (+0%) | 144 (+0%) | 24 m | 1 of 15 |
| none | 5 m | 681 / 144 / 35 m | 679 (-0%) | 143 (-0%) | 24 m | 5 of 15 |
| none | 10 m | 684 / 144 / 35 m | 694 (+1%) | 147 (+1%) | 28 m | 8 of 15 |
| 46 m | 1.8 m | 774 / 164 / 46 m | 774 (-0%) | 164 (-0%) | 48 m | 0 of 15 |
| 46 m | 5 m | 774 / 164 / 46 m | 774 (-0%) | 164 (-0%) | 48 m | 0 of 15 |
| 46 m | 10 m | 774 / 164 / 46 m | 774 (-0%) | 164 (-0%) | 48 m | 0 of 15 |
| 60 m | 1.8 m | 868 / 184 / 60 m | 868 (+0%) | 184 (+0%) | 60 m | 0 of 15 |
| 60 m | 5 m | 868 / 184 / 60 m | 868 (+0%) | 184 (+0%) | 60 m | 0 of 15 |
| 60 m | 10 m | 868 / 184 / 60 m | 868 (+0%) | 184 (+0%) | 60 m | 0 of 15 |
| 90 m | 1.8 m | 1070 / 228 / 90 m | 1070 (+0%) | 228 (+0%) | 92 m | 0 of 15 |
| 90 m | 5 m | 1070 / 228 / 90 m | 1070 (+0%) | 228 (+0%) | 92 m | 0 of 15 |
| 90 m | 10 m | 1070 / 228 / 90 m | 1070 (+0%) | 228 (+0%) | 92 m | 0 of 15 |
| 120 m | 1.8 m | no path: the floor is above the simulator's ceiling | | | | |
| 120 m | 5 m | no path: the floor is above the simulator's ceiling | | | | |
| 120 m | 10 m | no path: the floor is above the simulator's ceiling | | | | |

## Price

- **Air and load.** Calm air at 15 C, no payload.
- **Power.** From `flightPower` in the sky engineer's `energy.js` (sha256 aebe2ad8...0906):
  - level flight at 15 m/s: 747 W;
  - climb at 5 m/s: 925 W;
  - descent at 4 m/s: 664 W. A descent earns no credit.
- **Straight runs.** `flownCost` starts and ends each straight run at rest. It speeds up at 4 m/s² and brakes at 5 m/s².
- **Corners.** Entry speed into a corner is the cruise speed times the cosine of the turn angle. A turn counts when the corner speed falls below cos(20 degrees) of cruise.
- **What turns and braking add.** On Chicago's headline paths: 8.6 s per leg. Today's path adds 3.4 s (one start and one stop).

## Search

- **Grid.** A 2 m height raster gets the wall distance spread over it. Nodes sit on a 3D grid of 8 m by 4 m.
- **Ceiling.** The ceiling counts a building only if it lies wholly within the radius. The radius is shortened by two cells of the roof raster (4 m in Chicago), because `roofAt` can reach one raster cell beyond its window.
- **Edges.** Every edge is checked along its length against the raster. A node's ceiling is the lowest ceiling over its cell.
- **Smoothing.** Level runs are smoothed by line of sight.
- **Stepped straight line.** `steppedLine` is the fallback over the roofs. It climbs once to the level that clears everything up to the point where the ceiling forces it down, then steps down between towers.
- **Turns.** The search does not price turns while it searches. Turns are priced afterwards, and option 0 is chosen on that price.
  - A heading-aware search would multiply the states by eight (median 12k nodes would become about 95k, the worst 397k about 3.2M), so it is not cheap.
  - Its gain is bounded by the turn cost that remains: at most 8.6 s per leg, about 13% of a searched leg in Chicago. Some of that is probably needed to get around buildings.

### Cost, counted in work, never in time

- **Units.** One unit is one node expanded. The other work is weighted by what it cost here:
  - edge check: 0.75;
  - height sample: 0.08;
  - spread step: 0.015.
- **Budget.** 4,000 units per 1/60 s step. In Chicago the slice times are p95 2.8 ms, p99 3.9 ms, max 6.8 ms. At 6,000 units the p95 was 4.2 ms. The same seed always takes the same number of steps.
- **Order to path, with a grid built per order** (simulated time):
  - Chicago: median 0.38 s, worst 2.12 s;
  - Hong Kong: worst 0.67 s;
  - Amsterdam: worst 0.55 s.

  The climb to 46 m takes at least 4.45 s (median 7.4 s), so a drone taking off is still climbing when its path arrives.
- **Grid once per city.** The grid does not depend on the order, so it is built once per city at load, in slices. The search alone then needs median 11.9k nodes, p90 41k and worst 397k in Chicago.
- **In flight.** A question gets 72,000 units (18 steps, 0.3 s). Questions in flight have no climb to hide in.
- **Workers.** A worker's answer is applied at the step the sliced search would reach (units / 4,000), not when it returns.

## Hook for flight.js

**routes**, asked once per leg (pickup, drop, charger, home) at assignment:

```
routes({id, clock, leg, from, to, payload, wind, options:[{waypoints, length, climb, top, turns, seconds, wh, spare}], searchBest})
```

- **Offered options**, in order:
  - (0) the best of the searched fastest, the searched cheapest and the stepped straight line, by flown seconds;
  - (1) and (2) the other two;
  - (3) the lowest lane band with the fewest turns.
  Near-duplicates are dropped: less than 5% apart in length, with the same top within one lane.
- **An option is offered only if:**
  - every 1 m sample passes `space.safe`, the floor, the wall distance and the ceiling rule;
  - `energy.margin` stays at or above zero, reserve included;
  - the payload is within the limit.
- **If the search finds nothing**, today's path over the roofs is offered, stepped down to keep the ceiling. If that does not exist either, the leg is refused.
- **The answer** is an index. It can come later, but within 30 steps (0.5 s); otherwise option 0 is used. No chooser, a null, a throw or a bad index all mean option 0. The run with no chooser must be byte-identical to today's.
- **The chosen waypoints** go to `routeAlong`. If it throws "Insufficient clearance", option 0 is used and the report says `refused: true`.
- **The ledger** carries `quoted.alternatives`, `searchBest` and `chosen` for every leg, so the model is always compared with the search.

**Questions in flight** are asked only on an event, at most once per 10 s per drone:
- the wind measured at the drone changes by more than 3 m/s;
- another drone's track comes within two lane gaps;
- the order changes.

Each question has a 72,000-unit budget. If it runs out, the drone keeps its current track and asks again at the next event.

**steer**, asked about once a second in transit:
- **Moves:** follow, slow (0.5), hover, one lane up, one lane down.
- **Never asked:** during the winch, during the climb from the pad or the descent onto it, or within 2 s of a lane change.
- **Slow and hover** retime the drone's own remaining track. They are offered only if `conflictAt` is clear against the other tracks and the margin stays at or above zero.
- **Lane changes** replan only this drone, with the other drones' tracks held fixed. They are offered only if the new track is clear and keeps the floor, the wall distance and the ceiling rule.
- **Hovering by choice** for 60 s gives the order back.
- **The default** is follow.

## Not modelled

- Wind between buildings: speed-up along street canyons and over roofs, and sideways and vertical gusts. The wind field has the mean profile, upwind shelter and gusts along the wind only.
- Ground relief: all three cities are flat at 0, so Hong Kong has no hills.
- A minimum height over people, other than the floor.
- GNSS degradation in canyons.
- Payload: the tables are flown empty.
- Battery temperature in the price.
- Other drones and the chargers: the tables are single-drone.
- A drone grounded above its wind limit.

## Checked

- **Paths sampled.** The searched fastest, the searched cheapest and the stepped straight line were each sampled at 1 m.
- **Rules checked:**
  - `space.safe`;
  - the floor on level flight;
  - the wall distance, in 24 directions;
  - the ceiling rule, against every roof cell wholly within 122 m wherever the path is above 122 m.
- **Coverage.** All 16 settings in Hong Kong (531k samples) and Amsterdam (355k), and the Chicago headline (76k). There were zero violations.
- **A first, sparser ceiling check** (36 directions) reported 120 false violations in Hong Kong, because it missed buildings. A dense check found 3 real ones in Chicago, 16 m over the rule at the edge of the radius. Shortening the radius removed them.
- Today's planner paths pass `space.safe` on all 34 Chicago legs.
- **The 5 m above roofs** is checked by a unit test: every level flight en route keeps the lift above the roofs below it, and only the climb and the descent at the pads come closer. The 1 m sampled check above has not been rerun with it.

[Documentation](../README.md)
