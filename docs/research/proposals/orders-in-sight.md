# Orders that wait in sight

> Design or evaluation plan. Implementation status may have changed. [Current documentation](../../README.md)

Design only; nothing here is built. Branch `feature/orders-in-sight`, from 35953b9. Each run lasted 5,000 s with six drones and six looks a slice, on a scratch copy of 35953b9 (`demand-scratch/orders/`).

**The rule.** The express stream draws at the place's rate, however many orders are open. Drawn orders wait in the stream, outside the fleet. As now, the fleet asks for one order at a time and holds at most three open. When it has room, it takes the newest waiting order. An order not taken within 36 s closes unserved. The due time does not change. The rule lives in `demand.js`.

The release allows 309 s at the median span. The 36 s leaves a taken order the 272 s that nine trips in ten needed when taken at once. Taking the oldest order first was dropped: in Chicago seed 3 its drones flew down to 10.9% and stood 131 s in the air with a parcel.

**The marks, for main to judge first.** Each cell gives the run with waiting, then the release in brackets:

| Run | Placed/h | Not taken | Delivered/h | On time | Lowest charge in the air | Longest stand in the air with a parcel |
|---|---|---|---|---|---|---|
| Chicago, seed 2 | 116.6 | 64% | 39.6 (42.5) | 81.8% (86.4%) | 14.9% (17.1%) | none (none) |
| Chicago, seed 3 | 121.7 | 67% | 36.0 (28.1) | 82.0% (79.5%) | 15.5% (14.7%) | none (none) |
| Tokyo, seed 2 | 541.4 | 88% | 57.6 (58.3) | 96.3% (97.5%) | 17.4% (17.4%) | none (69 s) |
| Tokyo, seed 3 | 548.6 | 91% | 44.6 (51.8) | 91.9% (95.8%) | 16.9% (20.3%) | none (none) |
| Shanghai, seed 2 | 1,630.8 | 97% | 43.2 (40.3) | 71.7% (66.1%) | 21.2% (19.1%) | 115 s (126 s) |
| Chongqing, generated site | 1,417.0 | 86% | 187.2 (183.6) | 95.8% (96.5%) | 12.9% (12.7%) | none (none) |

Vaduz never reaches three open orders, so it is identical to the release. The two seeds of one city differ by 14 deliveries an hour under the same rule, so one seed each cannot tell this rule from the release. I would rerun three seeds each once the fleet engineer's two fixes are in.

**What the visitor sees in Chicago.** Two orders in three close unserved, about one every 45 s. At most two wait at once, and a taken order waited a median of 11 to 12 s. Only 39 to 44% of drone time went to delivering (28% in Chongqing). So the true reason an order closes is the three-order limit, not busy drones. "The fleet already had three orders open" reads as a fleet held back. Only after the limit is raised can the reason be "every drone was carrying", which reads as a busy city. The page takes the reason at the moment an order closes and prints the true one.

- **On the map.** A waiting order shows the drones' own tag over its pickup, "Pizza · waiting 20 s". The tag fades when the order is taken or closes. At most eight tags show.
- **In the events.** There is no row per unserved order. Instead, one row a minute: "Busy · 2 orders not taken this minute · the fleet already had three open".

**Where the count lives.** There is no new panel.

- `demand.js` counts placed, taken, closed and waiting orders for this visit, and `drone.js` passes them up as `drone.demand`.
- The fleet chip in the top bar adds "· 2 waiting" (one line in `world_lab.html`).
- The observatory's totals line adds "71 not taken · 36% served". That line is in `observatory.js`, which is not mine. It takes `drone.demand` only, because the ledger's tallies carry over from earlier visits.

**On time.** On time keeps its meaning: of the orders the fleet carried, the share delivered by their due time. Unserved orders are not late. "Served" is the orders taken over the orders placed: 33 to 36% in Chicago, 9 to 12% in Tokyo and 3% in Shanghai.

**The learner gets nothing.** Unserved orders never reach dispatch, the ledger, the decision keeper or the learner. A test runs Chicago past ten closings and checks two things: no closed order's id appears in any of them, and the fleet never holds a fourth order.

**Cost.** The stream holds at most rate × 36 s orders; the most seen was 2 in Chicago and 19 in Shanghai. It scans them once a tick, which took 0.06 ms at 1,631 orders an hour. The page gets up to eight tags and one row a minute. The ledger and the flight log do not grow.

The due time is in `docs/research/proposals/due-time.md`.
