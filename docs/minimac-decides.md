# MiniMac decides

Status, 2026-12-17: plan, nothing here is built. Today the route planner gives out every order. MiniMac reads each order on the page, says what it expects, and learns from the result.

Requirement, set by the owner on 2026-12-16: where what the machine has learned predicts better than the hand-written arithmetic, the learned prediction decides, not a predefined choice or path.

## What decides today

- **Which drone:** `bidWeights` in `scripts/dispatch.js`. Seconds, plus energy times 1.5, climb times 0.3, load times 60 and wind times 2. Somebody typed these numbers. Nothing measured them.
- **Drone, rover or courier:** on time first, then the least energy, both from the planner's own quote.
- **The path of a drone:** one route from `detour()`. There is no second one to choose from.

## What stays written by hand

The goal: be on time, then use the least energy; if nobody can be on time, be as early as possible. The limits: payload, charge reserve, no-fly zones, clearance, wind rating. MiniMac chooses only among offers that keep them.

## Step one: which machine

1. The planner lists the machines that can do the order within the limits. The typed weights no longer rank them.
2. For each of them the learner gives the seconds and the energy it expects. Time decides who is on time, energy decides among those.
3. The estimate joins two learned predictors: one on MiniMac's hidden state, one on the same facts as plain numbers. Each counts by how right it has lately been, measured on deliveries. The card says how much of the estimate came from MiniMac's reading. If that share is small, it is shown as small.
4. The facts include the metres and the climb of the route the machine would take. Straight lines alone cannot tell a flight around a tower from a flight over it.
5. A pass takes 1 to 5 s, so MiniMac reads a few of the offers, not all. An order does not wait for it as long as the planner chooses.

**When it takes over.** Two questions with two separate tests: whose number is believed, and who chooses the machine. The measurements of 2026-12-17 showed that the first does not answer the second. In Tokyo, plain numbers added to the quote cut the error on delivered trips from 55 to 35 s and still picked worse machines: 14 s lost per order, against 2.7 s for the planner.

### The number

Fixed on 2026-12-17, before the recordings on the final physics were read. It is not moved afterwards.

- **Candidate:** the joined estimate of point 3, on the facts that include route metres, climb and crossings. The planner's seconds are not among its inputs.
- **Opponent:** the planner's quote after its usual miss has been taken out. Beating the bare quote is not enough.
- **It opens** when at least 10 deliveries have been scored with both, and over the last 40 of them the mean gain is above zero at the lower end of a one-sided 90% interval. **It closes** when that mean is zero or less.
- **Separately** for each place, each kind of machine, and time and energy.
- **Effect:** the expected time and energy that the page states come from the side that is ahead. The card names the side and shows the error of both. The number does not yet count in who is on time for the dispatch, because that would change the choice.

Recomputed with this opponent on the recordings used for tuning, drones only, mean error in seconds from the eleventh delivery on:

| place and run | planner, usual miss out | joined, behind this test | opened at delivery |
|---|---|---|---|
| Chicago 1 | 29.8 | 28.2 | 84 |
| Chicago 2 | 33.3 | 28.7 | 75 |
| Tokyo 1 | 24.0 | 22.0 | 90 |
| Tokyo 2 and 3 | 32.0, 29.6 | the same | never |
| camp 1 to 4, plain part only | 0.87, 1.12, 1.14, 0.94 | 0.66, 1.12, 0.85, 0.91 | 28, never, 14, 56 |

MiniMac's part for the camp on these facts was still being measured. These runs also helped to choose the rule, so they do not confirm it. The recordings on the final physics do, once.

### The choice

The page cannot test it. It sees one machine per order, and a choice depends on the differences between the machines of one order. Only a replay shows them: the same world, from the same moment, once with each machine.

Today no learner picks better than the planner beyond chance, in any place. At best a perfect choice would save 0.16 s per order in the camp, 2.7 s in Tokyo and 5.9 s in Chicago, and letting an order wait for MiniMac's reading costs 5 to 9 s. So the planner keeps the choice, and no test is spent on it now.

The test, for when there is a better candidate:
- One candidate, named beforehand, against the pick the planner makes that day. One replay per version of physics, facts and model, no repeats. The learner has had at least 40 deliveries in that place.
- Enough orders for four chances in five to see a real gain of the size expected. At the effects seen so far that is 170 to 430 orders.
- It passes when the time lost per order is lower, with the upper end of the 90% interval below zero and the waiting for MiniMac's reading counted in; late deliveries rise by no more than one in a hundred orders; and the energy of the whole fleet rises by no more than 2%.
- The page reads the result as a fixed fact of its version. If a later version fails, the planner has the choice back.

**What a better candidate needs.** A delivery teaches what the machine that went needed. It says nothing about the machines that stayed, so a learner fed only with deliveries learns orders and not differences. Replays of the same moment do contain the differences. Whether they can teach on the page, at a cost a visitor does not notice, is open.

## Step two: which path

1. The planner offers two to four routes that can be flown for the same trip, for example over a tower, around it on either side, or along the street. Today it makes one. Sloped flight paths come first.
2. MiniMac expects time and energy for each, and the machine takes the one that meets the goal best. On the way it may choose again when the world has changed.
3. It learns from the route that was flown. A small, recorded share of trips takes another of the safe routes, because a route nobody flies teaches nothing.

Earlier measurements found little to gain from the choice of route: under 0.1% of energy for drones in wind and under 1% of time for rovers. They are to be repeated on what flights really cost, not on quotes, because the quotes are now known to miss about 40 s and some of the climbs. The result is reported whichever way it falls.

## Record

Every decision is kept with its offers, what was expected of each, who chose and why, as described in `docs/thinking.md`. The outcome is added when the trip ends.
