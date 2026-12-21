# Shop wait test, written before anyone has seen a row

> Design or evaluation plan. Implementation status may have changed. [Current documentation](../../README.md)

**Question.** When an order is placed, how well can the time until its pickup be predicted?
1. Is it predictable at all from what is known at that moment?
2. Is it predictable for shops seen on earlier days?
3. Is it predictable for shops never seen before?
4. Is any room left for MiniMac once a table, boosted trees and the platform's own estimate have tried?

This page is fixed before the data is downloaded. Anything changed after the first row has been seen is reported as a change, with the reason.

## Data and rules

**The file.** all_waybill_info_meituan_0322.csv.zip from github.com/meituan/meituan_informs_data: 38.8 MB, 654,343 waybill rows. Licence CC BY-NC 4.0: non-commercial use only, no passing on, no commercial use of derivative works. It is downloaded only after the owner says yes.

**Where things live.**
- Keep the data, intermediate tables and fitted models outside the repository.
- Nothing from it is committed, shipped, shown on the page or merged into MiniMac's weights.
- Only aggregate numbers leave the folder: the error tables below.
- The folder is deleted when the test is reported.
- The report carries the line "This research was supported by data provided by Meituan."

**Compute.** CPU only, through the heavy lane, in pieces under four minutes, three threads.

**Shop names.** The shops are anonymous ids with shifted coordinates, so the language hypothesis (a shop's name and kind predict its wait) **cannot be tested with public data**. It stays open; it is not a likely win.

## Orders kept

- One row per order: the waybill that was accepted and picked up (is_courier_grabbed = 1, fetch_time > 0).
- Pre-booked orders are left out, because their kitchen starts later.
- Orders whose pickup comes before the order time, or more than 3 hours after it, are dropped. The count is reported.
- The hour of day is local time (UTC+8), from platform_order_time.

## What is predicted

**1. Target, measured.** Order to pickup:

T = fetch_time − platform_order_time

It is measured, but it holds three things:
- the kitchen;
- the dispatch;
- the courier's ride to the shop.

That is why the inferred wait is reported beside it.

**2. Inferred shop wait, marked as inferred.**

W = max(0, fetch_time − grab_time − d / v)

- d is the straight-line distance from where the courier accepted to the shop. The coordinates are shifted, not scaled, so distances hold.
- v is an assumed straight-line speed of 3.0 m/s. That is about 14 km/h along streets if streets add 30%. Both numbers are my assumption.
- W is also reported at 1.5 m/s and at 6.0 m/s.
- W is censored: when the courier was late, the food waited and W reads 0. The share of zeros is reported.
- If the three speeds disagree on any conclusion, that conclusion is reported as not shown.

## Split

**By day.** Each of the last three days is a test day in turn. Its training data is every earlier day.

**Shops apart.** On a test day, every order belongs to one of two groups:
- **seen:** its shop had at least one order on an earlier day;
- **never seen:** its shop had none.

A third count is reported inside "never seen": the shop's very first order, with nothing before it at all, not even earlier that day.

## Features: only what is known when the order is placed

**Allowed:**
- hour and minute of day; weekend flag;
- area id; shop id;
- pickup and drop coordinates; the straight-line distance between them;
- how many orders the shop received in the last 10 and 30 minutes;
- how many of the shop's orders are placed but not yet picked up. A dispatcher knows which orders are still pending.

**Never a feature:**
- estimate_meal_prepare_time;
- the promised time (estimate_arrived_time), which is also the platform's estimate;
- dispatch, grab, courier fields;
- the order's own pickup and delivery times;
- anything later than the order time.

## First round, without MiniMac

| Predictor | How it works |
|---|---|
| Hour baseline | Mean of T by hour of day over the training days. |
| Table | Running mean of T per shop and hour, updated after every pickup that happened before the order time. When a cell has fewer than 3 orders it backs off to shop, then area and hour, then hour, then everything. |
| Trees | Gradient-boosted trees (scikit-learn HistGradientBoostingRegressor) on the allowed features: absolute-error loss, 300 rounds, learning rate 0.05, 31 leaves, settings fixed now. Refitted before each test day on all earlier days. The shop id enters as its mean T on the training days, and as nothing for a never-seen shop. |
| Platform's estimate (opponent) | estimate_meal_prepare_time − platform_order_time, used as a guess of T, and also with a straight line fitted on the training days. |
| Same-day oracle (a bound, not a predictor) | The trees plus one feature that is not allowed: the mean T of the shop's *other* orders in the same hour of the same test day. It measures how much a perfect read of today's state of the shop would give. |

**Measures.**
- Mean absolute error in minutes (the main one), median absolute error, and the share of variance explained.
- Reported for T and for W at all three speeds; for each test day and pooled; for seen and never-seen shops separately.
- 95% intervals by resampling shops, not orders, because a shop's orders move together.

## When a second round with MiniMac is pointless

Decided now. Any one of these ends the test after round 1:

1. **No room.** On both groups, seen and never seen, the best round-1 predictor's error is within 10% of the same-day oracle's. Nothing that only knows the moment of ordering can do much better.
2. **Nothing to predict.** On both groups, the trees beat the hour baseline by less than 0.5 min of mean absolute error. Then what is known at the moment of ordering says almost nothing about the wait.
3. **The weaker readings of W decide.** The conclusion for W flips between 1.5 m/s and 6.0 m/s. Then W cannot carry a second round, and only T would be judged, under rules 1 and 2.

If none of these holds, round 2 compares MiniMac with the same allowed information, on the same split, under the rule already accepted:

- If the table and the trees capture 90% or more of MiniMac's luck-free gain on seen shops and on never-seen shops, judged separately, then this job needs a table, not a world model.
- MiniMac would see the shop only as an anonymous id. It brings no names and no kinds.

**What this test does not measure.** Mean absolute error is not minutes saved. Turning a better guess into minutes of shop wait removed would need a dispatch replay that sends couriers later. That is a separate, later step, and only for a predictor that clears round 1.
