# Orders that wait in sight

Design only; nothing here is built. Branch `feature/orders-in-sight`, from 35953b9. Numbers come from runs of 5,000 s with six drones and six looks a slice. Each rule ran on a scratch copy of 35953b9 (see the end).

## The rule

The express stream draws at the place's rate, however many orders are open. Drawn orders wait in the stream, outside the fleet. As now, the fleet asks for one order at a time and holds at most three open, so the marks in `docs/city-demand.md` stay the fleet's marks. When the fleet has room, it takes the oldest waiting order. An order the fleet has not taken within 36 s closes on the page, unserved. The waiting list, its count and the closing live in `demand.js`.

The 36 s follows from the due time below. It is the due time less what a drone taking the order at that moment needs in nine trips out of ten (189 s + span / 7.5 m/s). The per-metre terms cancel, so every order gets the same 36 s.

## Due time

Today an order is due at placed + 60 s + span / 2.5 m/s. That 2.5 m/s is the old speed. Proposed: placed + 225 s + span / 7.5 m/s.

- **Where 7.5 m/s comes from.** Over 242 express trips that were taken at once, the measured speed was 7.8 m/s along the straight line from the drone to the pickup and on to the drop (90% interval 6.4 to 10.0 m/s, over 534 to 2,034 m). That is half the 15 m/s cruise in `drone_limits.js`, the figure sourced from the Matrice 350. The rest goes to the climb to the lane, two set-downs and turns. The span alone cannot measure the speed: spans in these sites run only 448 to 722 m.
- **Where 225 s comes from.** It gives an order of the median span, 622 m, the same 309 s it gets today. That covers the way to the pickup (median 572 m, about 73 s), the fit's fixed 51 s, and about 100 s for wind and charging.
- **Why it has to change first.** The 36 s is the same for every order only under the new formula. Under today's formula, the time left after the 189 s margin grows with the span and is below zero under 484 m. The first try used a similar margin, and in Vaduz (spans of 60 to 72 m, trips of 21 to 28 s) it closed all six orders unserved. With the new formula, Vaduz is identical to the release in every measure.
- **What else it changes, with nothing waiting.** Deliveries per hour stay the same. On time moves to 84.7% in Chicago seed 2 (86.4% today), 74.4% in Chicago seed 3 (79.5%), 96.3% in Tokyo seed 2 (97.5%) and 95.8% in Tokyo seed 3 (95.8%). Seed 3's Chicago orders run longer than 622 m, and they get less time than before.
- **Who owns it.** The formula sits in `delivery.js`, which is not my file. The change is one line.

## What the visitor sees in Chicago

| Run, with waiting | Placed/h | Not taken | Delivered/h | On time (same run, nothing waiting) | Waiting, mean / most | Wait before taken, median |
|---|---|---|---|---|---|---|
| Chicago, seed 2 | 116.6 | 62% | 42.5 | 84.7% (84.7%) | 0.9 / 2 | 14 s |
| Chicago, seed 3 | 121.7 | 69% | 33.8 | 72.3% (74.4%) | 1.0 / 2 | 20 s |
| Tokyo, seed 2 | 541.4 | 89% | 55.4 | 94.8% (96.3%) | 5.3 / 8 | 33 s |
| Tokyo, seed 3 | 548.6 | 90% | 49.0 | 95.6% (95.8%) | 5.4 / 8 | 33 s |
| Shanghai, seed 2 (1,638/h) | 1,630.8 | 97% | 41.8 | 65.5% (69.6%) | 16.3 / 19 | 35 s |

In Chicago, an order closes unserved every 43 to 50 s. At most two orders wait at once.

The premise does not hold yet. When an order closes, only half the fleet is working: in Chicago the drones delivered 39 to 45% of the time. The true reason an order closes is the limit of three open orders, not busy drones. Printed plainly, "the fleet already had three orders open" reads as a fleet held back, not as a busy city. It reads as a busy city only when the reason is "every drone was carrying", and that needs the limit raised: the fleet engineer's two fixes first, then the 12- and 24-drone probe. The page therefore takes the reason at the moment of closing and prints whichever one is true.

- **Map.** A waiting order shows the drones' own tag over its pickup, "Pizza · waiting", with its seconds left. It fades when the order is taken or closes. At most eight tags show; the count covers the rest.
- **Events.** There is no row per unserved order. While orders close, one row a minute: "Busy · 3 orders not taken this minute · the fleet already had three open". Rows for orders the fleet takes stay as they are.

## Where the count lives

- **Top bar.** The fleet chip gains "· 2 waiting" while any order waits. That is one line in `world_lab.html`.
- **Observatory.** The totals line becomes "42 delivered · 3 on the way · 71 not taken". That line is in `observatory.js`, which is not mine.

There is no new panel.

## On time

On time keeps its meaning: of the orders the fleet carried, the share delivered by their due time. Unserved orders are not late. They have their own count, and the observatory adds "served", the orders taken over the orders placed: 31 to 38% in Chicago, 10 to 11% in Tokyo, 3% in Shanghai.

The 36 s rule keeps on time within 2.1 points of the same run with nothing waiting, except Shanghai at 4.1. Two other rules were tried and dropped:

- **Oldest first until due.** On time fell to 8% in Chicago and 7% in Tokyo.
- **A cut-off at eight trips in ten (70 s on the page).** On time fell to 75% in Chicago seed 2 and 58% in seed 3.

## The learner

The learner gets nothing. An unserved order never reaches dispatch, the ledger, the decision keeper or the learner, so there is no decision to learn from. The test runs Chicago past ten closings. It requires that no closed order's id appears in a dispatch row, a ledger book or a lesson, and that the fleet never holds a fourth order.

## Cost

- **Fleet.** Unchanged: at most three open.
- **Stream.** A list of at most rate × 36 s orders (in these runs at most 2 in Chicago, 8 in Tokyo and 19 in Shanghai), scanned once a tick. Shanghai, at 1,631 orders an hour, ran at 0.06 ms a tick.
- **Page.** Up to eight more tags and one event row a minute. The ledger and the 120-row flight log do not grow, because unserved orders are never booked.

## Not settled

With orders always waiting, the fleet never idles between orders. In Chicago seed 3 it delivered 33.8 an hour instead of 28.1. It also flew as low as 10.9% charge and stood 131 s in the air with a parcel. These are the faults already with the fleet engineer, now met more often.

The scratch copy, the harness and every run are in `demand-scratch/orders/`.
