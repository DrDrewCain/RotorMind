# Closures test, written before anyone has seen a row

> Design or evaluation plan. Implementation status may have changed. [Current documentation](../../README.md)

**Question.** How many minutes and how much energy does a rover fleet in our Loop lose when it meets pavement closures on the spot, against a planner that knew them all from the morning?

If the loss is under 3% on the day of 2025 with the most closures nobody knew about that morning, the test ends there and nothing more is built for closures.

This page is fixed before the data is downloaded. Anything changed after the first row has been seen is reported as a change, with the reason.

## Data

**The file.**
- Host: data.cityofchicago.org.
- Set: "Transportation Department Permits", pubx-yq2d.
- Rows taken: only those inside our Loop layer (41.86 to 41.901 N, 87.598 to 87.64 W) whose `streetclosure` is Sidewalk, Curblane, Partial, Full or Intermittent, with a start date in 2015 to 2026. That is about 21,121 rows, about 10 to 15 MB (my estimate; the portal publishes no size).
- Columns left out: the applicant's name and address and the emergency contact (`primarycontact*`, `emergencycontactname`).
- When: it is downloaded only after the owner says yes, through the coordinator.

**Terms.** The set says "See Terms of Use", and the portal's terms page refused automated reading. A city disclaimer page says the following (second-hand for the portal):
- the data is given "as is";
- no rights in it are granted;
- the city may ask a user to stop distributing it;
- derived applications must carry the city's disclaimer.

**Where things live.**
- The file and every table made from it live in `data/closures/`, which git ignores. Nothing from it is committed.
- Only aggregate tables leave that folder.

**Rows kept.**
- A row is one place of one permit, so a permit with several places gives several closures.
- Kept: rows with an issued date.
- Left out, each group counted:
  - rows whose status or milestone says cancelled, withdrawn, denied or rejected. The values of those two fields are listed from the file before anything is placed;
  - rows with no start or no end date;
  - rows whose end comes before their start;
  - rows that start before 2015-01-01 or after 2026-12-31.

## 1. How a closure enters the world

**Which street.**
- The row's direction, street name and suffix are matched with the name the map gives the layer's street edges.
- Before matching, abbreviations are spelled out (N to North, ST to Street, AVE to Avenue and so on) and case is ignored.
- A row that matches no street is listed and counted, never guessed.

**Where along it.**
- **Start.** The start is the row's own latitude and longitude, which mark the start of its address range, projected onto the matched street. A row whose point lies more than 30 m from that street is listed as unplaced.
- **End, from the street's own numbers.** Every kept row's start point is a pair of number and place on its street; the median place is taken for each number. The end number is placed linearly between the nearest numbered places on either side of it.
- **End, from the city grid.** If no pair lies within 100 numbers, the city grid is used and the row is flagged. The grid has 800 numbers per mile, and 1,200 per mile on north-south streets between Madison and Roosevelt (second-hand, from the Chicago street-system pages).
- **A single number.** A range whose two numbers are equal closes a single point. A point blocks a lane just as a stretch does, so no length is made up.

**Which side.**
- Chicago puts even numbers on the north and west sides of a street, and odd numbers on the south and east sides. The city's GIS addressing standard says so (second-hand; it is read at the source before use).
- A range whose two numbers have the same parity closes that side. A range of mixed parity closes both sides.

**Which kind.**
- **Sidewalk** closes the pavement on that side over the stretch.
  - In the simulator this means:
    - the rover lane on that side of the street's road edges;
    - every footway edge that runs along that side within 15 m of the street's centre line.
  - The far side stays open.
  - Today each direction keeps its own side of a road edge. For this test, the far side of a closed stretch may be used in both directions, reached by the corner crossings like any other crossing. That is what a real rover does.
- **Full, Partial, Curblane and Intermittent** close lanes of the carriageway.
  - Nothing a rover uses runs there in the simulator: its crossings are at corners and governed by signals.
  - These rows enter as counts only and change no route.
  - Cars in the street life are not rerouted in this test.

**Which days.** Every day from the start date to the end date, both included, all day (see 3).

**What a rover senses.**
- **The barrier,** when it stands within 20 m along the rover's route and is in sight. This is the rover's existing sensor radius (`SENSE_RADIUS_M = 20` in `rover_sense.js`) with its line-of-sight check.
- **The words** of the row, `worktypedescription` and `comments` as written, only when the rover is within 3 m of the barrier.
- Nothing else: not the end date, not the permit.

**What a rover does when it meets a closure it did not know.**
- It stops, replans from where it stands with today's planner with the closed lane taken out, and goes on.
- It does not wait: a closure holds all day, so in this test waiting never helps.
- If no route is left, the rover goes into today's stuck mode, and the count is reported.

## 2. What the planner knows

**The morning.**
- The planner knows every kept row whose processed date is on or before that day.
- The record has no date of submission. The processed date (CDOT began its review) is the earliest date in it.
- Counting a row as known on the morning of that same date is the reading kindest to the planner. Counting it as known only the next morning is reported beside.
- The planner uses each row's final start and end dates. End dates are rewritten when a permit is extended, so this too is kind to the planner.

**The fleet.**
- From the moment any rover senses a closure, every rover knows it, without delay or cost.
- A rover whose remaining route uses that lane replans at once.

**Three planners,** on the same orders and the same street-life seeds:

| Planner | Knows |
|---|---|
| Knows all | every closure of the day, from the morning |
| Honest opponent | the morning records, plus everything any rover has met since |
| Morning only | the morning records; each rover learns only what it meets itself (reported beside) |

The prize is what the honest opponent loses against the planner that knows all. Nothing that learns can know more than a planner that knows every closure, so that loss is the most that learning about closures can win.

## 3. The hour

The hour in which a barrier really stands is not in the records. It is not invented: a closure holds from 00:00 to 24:00 on every day of its permit.

Both readings below lean towards a larger prize:
- Standing all day means more meetings on the spot than standing part of the day.
- "Entered after its start" may partly be late paperwork for works that were signed on site, and here all of it counts as a surprise.

So a prize under 3% under these readings most likely means under 3% in the street too. A prize above 3% is an upper end, not a finding.

## 4. Split by time

- **Learning years:** 2016 to 2024.
- **Test year:** 2025, the last full year.
- **Left out:**
  - 2015, because the set begins in July 2015;
  - 2026, because late entries for it are still arriving.
- **The city never seen** is New York or Amsterdam, later. Its kinds get their own mapping, written before its rows are seen. New York's "Occupancy of sidewalk as stipulated" is not the same as a closed pavement.

The first measurement below learns nothing, so it uses only the test year.

## 5. First measurement: the prize with no model

**Days.**
1. **The upper end:** the day of 2025 with the most pavement closures inside the Loop that the morning records do not hold. Ties go to the earlier date.
2. If the prize on that day is under 3%, the test ends and nothing is built.
3. Otherwise, the 15th of each month of 2025: twelve days, each reported, then their mean.

**Runs.**
- Chicago downtown, rovers docked by the pickups (`roverWorld`, docks "pickup").
- Episode seeds 1 to 8.
- Each episode is run under each planner with the same 4 street-life seeds. An order's cost is its mean over those seeds.
- Dispatch is held fixed: an order goes to the same rover under all three planners, namely the rover chosen in the run of the planner that knows all. Only routes differ, so orders pair exactly.

**Measures,** per order:
- seconds from order to handover;
- Wh;
- deadline misses;
- whether its route touched a closure at all, under each planner.

**The day is described by:**
- closures standing;
- closures known in the morning;
- closures met on the spot;
- closures shared by the fleet;
- rovers that got stuck.

**The prize.** The honest opponent minus the planner that knows all, over all orders of the day, as a share of the planner that knows all, in seconds and in Wh.
- 95% interval: orders resampled, 2,000 draws, as for rover choice.
- The morning-only planner's loss is reported beside.

**Rule, fixed now.**

| Result on the upper-end day | What follows |
|---|---|
| Under 3% in seconds and in Wh | Stop, and say so. Nothing is built. |
| 3% or more, with the lower end of the interval above 0 | Go on to the twelve days. |
| 3% or more, but the lower end at or below 0, or the half-width above 1% | Add episode seeds before deciding. |

## What this test does not measure

- **The hour** a barrier stands (see 3).
- **Closures with no permit,** and permits applied for after the work ended.
- **Pavements narrowed but open:** construction canopies, scaffolds, dumpsters and moving vans. They are in the same set under other permit types and are left out here.
- **Crowds** at festivals and parades beyond the closure itself.
- **Cranes,** which matter to drones. The records name them only in words (141 Loop closure rows in 2024 and 2025 mention a crane), with no position or height.
- **Crashes** (Chicago "Traffic Crashes - Crashes", 85ca-t3if) are kept in reserve.
- **Walkers and drones.** `roverWorld` runs rovers only.

## Results so far (2026-12-16)

These were counted with `scripts/closures.js` (tests in `tests/unit/closures.test.mjs`).

**The file.**
- Size: 21,293 rows and 26 columns, read from the coordinator's download (`chicago-closures-20261216`).
- Status: Open 14,855, Closed 6,438.
- Milestones: Inspection 13,871, Complete 2,961, Cancelled 2,579, Denied 895, and a few smaller ones.
- Closure kinds: Partial 8,672, Curblane 6,515, Full 4,300, Sidewalk 1,806. No row is Intermittent.

**Rows kept.** 17,185 rows were kept. Those left out, counted in this order:

| Reason left out | Rows |
|---|---|
| No issued date | 3,722 |
| Cancelled, withdrawn, denied or rejected after issue | 296 |
| No start or no end | 2 |
| End before start | 0 |
| Start before 2015 or after 2026 | 88 |

The 64 rows with no start date and the 21 rows starting in 2027 fall into these groups, as written. Most rows with no start also have no issued date, so they are counted there first.

**Change after the rows were seen.** Full stops are now dropped from street names before matching. Reason: the map writes "Ida B. Wells", the records "IDA B WELLS". No other alias was added.

**2025 Sidewalk rows standing on at least one day of 2025: 81.**

| Outcome | Rows |
|---|---|
| Placed | 69 (2 of them with the end number from the city grid, flagged) |
| No pavement on the closed side within the stretch | 6 |
| Start more than 30 m from the matched street | 3 (70, 134 and 1,101 m) |
| No street of that name in the map | 3, listed below |

The three unmatched rows: "S Jean Baptiste Pointe DuSable Lake Shore Dr" (2 rows; the map has "Point"), and "N La Salle St" (1 row; the map has "LaSalle"). They are not guessed.

The placed rows:
- Sides: even 36, odd 20, both 12.
- Shape: 28 close a single point. Over the stretches, the median length is 41 m, the 90th percentile 244 m and the longest 620 m.
- Late: 22 of the 69 were processed after their start date.

**The upper-end day is 2025-07-22.**
- 14 closures stand that day. 5 of them are not in that morning's records, under both readings: 1 single point and 4 stretches of 6 to 73 m. 3 of the 5 close both sides of their street.
- Over the year:
  - 87 days have at least one unknown closure;
  - at most 17 closures stand on one day, 8.0 on average.

**Sources checked.**
- The parity rule (even on the north and west sides) is confirmed by the UChicago Chicago Studies grid page. The city's GIS standard refused automated reading (403), so the rule is still second-hand for the standard itself.
- The same page puts Roosevelt at 1200 S, one mile from Madison. That matches the 1,200-per-mile rule.
- The same page implies about 1,000 numbers per mile from Roosevelt to Cermak, not the 800 the grid fallback uses. Only the 2 flagged rows depend on that.

## A count before any routing is built

Written on 2026-12-16 before anything was counted. If few orders drive where the five unknown closures of 2025-07-22 stand, the prize is small by construction and section 5 is not built.

**Runs.**
- Chicago downtown, `roverWorld` with docks "pickup", 4 rovers asked for, 1,800 s of orders and up to 1,800 s to finish. The plan does not fix these; they are the Q0 luck runs' values.
- Episode seeds 1 to 8, each with street-life seeds 1 to 4: 32 runs.
- Today's planner, which knows no closure. Avoiding known closures is not built. With one planner, dispatch needs no holding.

**The unit** is one order in one street-life run. The denominator is every dispatched order.
- An order's routes run from its assignment to its handover: the way to the pickup and the way to the drop. The way home after the handover is reported beside and not counted.
- The share is also taken per order, counted as touched if it is touched in any of its 4 street-life runs. The larger of the two shares decides.

**Touched** (a closed pavement would have blocked the route):
- a step of the route drives a closed pavement's lane: the same edge in the same direction as the placement gives it, so the same side; and
- the part of that step that is driven, placed along the closure's street and widened at both ends by the rover's half-width (0.4 m, `GROUND_KINDS.rover.half`), overlaps the closed stretch.

So a single-point closure blocks a rover whose body would pass it.

**Within 15 m:** the route passes within 15 m of a closed pavement inside the closed stretch, on either side of the street. This is reported beside; it does not decide.

**Rule, fixed now.**

| Orders touched by the 5 unknown closures | What follows |
|---|---|
| Fewer than 3% | The prize cannot reach 3% unless a detour more than doubles a trip. The closures test ends. |
| 3% or more | For each touched order, compare two lengths with today's router and the closed lanes taken out: the best way round from the point where the barrier is first seen, 20 m ahead on the route, against the best way for a planner that knew. Report the mean loss over all orders. Over 3%: stop and report, build nothing more. Under 3%: the test ends. |

**Reported beside, also fixed now:**
- **The 95% interval** of the share, with orders resampled, 2,000 draws.
- **Seconds and Wh.** The touched orders' share of all seconds and of all Wh. The doubling argument holds in seconds. If the seconds share is 3% or more while the order share is under, that is said.
- **All 14 closures.** The share touched by any of the 14 closures standing that day.
  - Today's routes ignore the 9 closures known that morning, which the morning planner would avoid. A route moved off one of those 9 can meet one of the 5 only if it touched one of the 9 to begin with. So the share touched by any of the 14 bounds the share the morning planner would drive into the 5.
  - If that share is also under 3%, the ending does not rest on today's routes. If only the 5-share is under 3%, the count alone does not end the test, and it goes back to the coordinator.
- **Unplaced rows.** How many of the 12 unplaced 2025 Sidewalk rows stand unknown on 2025-07-22.

**Not yet built: the runs in section 5.** They need, in `ground.js` and `trip_record.js`:
- rovers that avoid the closed lanes they know of;
- the far side of a closed stretch usable in both directions;
- a barrier sensed at 20 m in sight, followed by a stop and a replan from where the rover stands;
- fleet sharing;
- the three planners over 8 episode seeds × 4 street-life seeds, with dispatch held fixed through `recordRovers`' `pick` hook.
