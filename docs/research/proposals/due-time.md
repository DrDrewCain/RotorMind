# A due time for the new speeds

> Design or evaluation plan. Implementation status may have changed. [Current documentation](../../README.md)

This is the proposal main asked for in branch 2. I recommend not shipping it yet.

**Today.** An order is due at placed + 60 s + span / 2.5 m/s (`delivery.js`). The 2.5 m/s comes from the old speeds.

**Measured.** I used 242 express trips that a drone took at once: Chicago and Tokyo, seeds 2 and 3, on the 35953b9 code.

- **The trip time.** From dispatch to delivery took 51 s + (the drone's distance to the pickup + span) / 7.8 m/s. The 90% interval for the speed is 6.4 to 10.0 m/s. The distances ran from 534 to 2,034 m, with r = 0.43.
- **Against the cruise speed.** 7.8 m/s is about half the 15 m/s cruise in `drone_limits.js`. That 15 m/s is a chosen setting, under the Matrice 350's sourced top speed of 23 m/s, not a measurement. The rest of the time goes to climbing to the lane, two set-downs and turns.
- **Why not the span alone.** It cannot measure the speed. Spans run only 448 to 722 m in the mapped cities (r = 0.08), and 60 to 148 m on generated sites.

**Proposed.** Due at placed + 225 s + span / 7.5 m/s.

- **7.5 m/s** is the measured speed, rounded down.
- **225 s** gives an order of the median span, 622 m, the same 309 s it gets today. That covers the way to the pickup (median 572 m, about 73 s), the fit's fixed 51 s, and about 100 s for wind and charging.
- **The way to the pickup** is not in the formula, because the due time is set before a drone is chosen.

**What it changes.** I reran the four runs with the proposed formula:

| Run | Delivered/h | On time, today → proposed |
|---|---|---|
| Chicago, seed 2 | unchanged | 86.4% → 84.7% |
| Chicago, seed 3 | unchanged | 79.5% → 74.4% |
| Tokyo, seed 2 | unchanged | 97.5% → 96.3% |
| Tokyo, seed 3 | unchanged | 95.8% → 95.8% |

Vaduz is identical. The spans of seed 3 are not longer than the others (median 608 m). The due time feeds dispatch's slack, so the drones choose differently.

**Why not now.** Within the spans the mapped cities produce, today's formula gives allowances the trips meet as well as the new one does, or better. At 448 to 722 m it allows 239 to 349 s; the proposed formula allows 285 to 321 s. Today's formula goes wrong only outside that range:

- **A 100 m order with the drone 1.3 km away.** Today allows 100 s, for a trip of about 230 s.
- **A 2 km order.** Today allows 860 s, for a trip of about 380 s; the proposed formula allows 492 s.

No mapped city we have produces such orders. The fit covers mapped cities only. Generated sites give spans of 60 to 148 m and trips of 21 to 41 s, where its fixed 51 s does not hold, and 225 s would allow about seven times the trip. If bigger city pieces arrive, this is the formula to start from. `delivery.js` is not my file; the change is one line there.

**Late orders today.** Of 251 express orders in the four runs, 21 were late, and none because of the formula:

- **8 waited** for the fleet before a drone took them.
- **13 were taken at once.** They took 292 to 526 s, against a median trip of 194 s.
