# What a delivery machine really meets that our simulator leaves out

So far everything we measured was decided by the map, the weather report and a search:

| What we measured | What it was worth |
|---|---|
| Rover pace | Nothing |
| Rover machine choice and route | About 3%, with luck in it |
| Drone routes under wind | Nothing |

Our simulator hides almost nothing. This page lists what real deliveries hide, largest first in minutes per delivery, with who measured it.

**Rule.** Something enters the simulator only because somebody measured it. Their numbers come with it.

**Marks.** "Read" means I read the number at the source. "Second-hand" means I found it only in a summary, a search snippet or the news.

**Wind.** The grounding rule is changing: mean wind against 12 m/s, and gusts judged by drift into the wall. That changes which flights are refused, not the wind result above.

| Unknown | How large in life | Varies by | Same machine meets it again? | What a map and a search do | What companies do | In our simulator today, and the cost to add it |
|---|---|---|---|---|---|---|
| **Wait at the shop** until the order is ready | **Meituan** (one month, July 2017, more than 1 million orders, 11 regions):<br>- shop waiting is 35% of an order's service time, nearly as much as the delivery leg (41%);<br>- a whole order takes 32-38 min;<br>- food takes 23.2 min on average, standard deviation 11.9 min;<br>- 14.5 min at 7-10 h, 25.7 min at 10-14 h.<br>All read: Zhao, Papier, Teo, SSRN 4612561, 2023.<br><br>**Hangzhou** (2015, 40,786 orders): couriers stayed at the restaurant 5.8 min on average, standard deviation 7.4, longest 94.5. Read: Mao et al., SSRN 3469015, 2019.<br><br>**Grab**, region-wide average wait: 6.4 min, then 5.6 min after just-in-time dispatch (2022, company page, read). | Shop, hour, order size, the queue at the shop, rain | Yes, the same shops every day | Nothing: no map holds it | **Predict the ready time and send the machine late.**<br>- Meituan's model uses shop, weekday, hour, order value, dishes, the queue at the shop and rain. On held-out orders it misses by 6.6 min on average and explains 49% of the variance (read).<br>- In the same paper's simulation, a dispatcher that knows the ready time exactly removes the shop wait entirely. With predicted ready times, part of the cost returns.<br>- Merchants press "ready" (Grab); merchants add 10-20 min when busy (Uber guidance). | An order is ready the moment it is placed; loading takes a fixed 5.4-6 s (ground.js).<br><br>Cheap to add, if order-level data can be had. |
| **Last metres**: getting into the building, lifts, finding the door, handover | **Seattle Municipal Tower** (Urban Freight Lab):<br>- couriers spent 20 min in the tower on average, of which 12.2 min went floor to floor and door to door (read, UFL page);<br>- a shared locker cut the total delivery time there by 78% (read).<br><br>**Meituan** added 8 min to promised times for lifts and crossings (SCMP 2020, second-hand). | Building type and height, hour (lift peaks), front desks | Yes, per building | Nothing: indoor routes and lift waits are not on the map | Lockers, building relay staff, delivery notes, padding the promised time | The drop is a point on the street, with a fixed unload or winch.<br><br>Robots and drones skip the lift, but then wait for the customer to come out. I found no measured figure for that wait.<br><br>Medium cost. |
| **Local knowledge**, all the rows together | Hangzhou, 161 new couriers:<br>- having delivered before within the same 200 m x 200 m square cuts 3.3 min per order (standard error 0.17);<br>- 30 more days of experience cut 5.1 min per order.<br>Read: Mao et al. | Courier, area | This *is* the measure of learning from one's own deliveries | | Mao et al. propose assigning orders by experience | Not a separate effect: it is the sum of the rows |
| **Failed delivery**: nobody home, nobody answers | **Parcels:**<br>- 8-10% of first attempts fail in US urban areas (UFL, read);<br>- first-attempt success in 2023: US 97.2%, UK 93.7% (Parcel Perform, vendor);<br>- each failure costs USD 17.20 (Loqate, 2020 survey of 304 retailers, second-hand).<br><br>**Food:** no measured rate found. | Address, hour, weekday | Partly: repeat customers, who is home at which hour | Nothing | Delivery windows, messages, lockers, safe-place drops | Never happens in our simulator.<br><br>Cheap, once someone's rate by address type and hour is found. |
| **Crossings and crowds by hour** | Chicago commuters lost 73 h a year to traffic (TTI 2019, second-hand).<br><br>Pedestrian signal delay follows a textbook model (HCM): (C-g)²/2C, where C is the signal cycle and g the walk time. In Brisbane the model came within 1% of what was measured at 18 crossings (FHWA). I found no measured mean in seconds. | Hour, crossing | Yes | Mostly known: maps carry typical speeds by hour, and signal plans are public. Only the day-to-day deviation is unknown | Routing on traffic history | We have signals, traffic and people. I have not checked that they vary by hour.<br><br>Medium cost. |
| **Pavements and streets blocked** | **New York sidewalk sheds:**<br>- 9,110 sheds over about 400 miles, average age 485 days (city, 2023, second-hand);<br>- 6,822 sheds averaging 568 days (city, 2026, second-hand).<br><br>Short blockages (vans, bins): no measured rate found. Teleoperation studies name them as a main cause of robot interventions, without rates. | Street, month, hour | Long works: yes, for months. Short ones: no | Long works are in public permit data | Remote operators, rerouting | Medium cost. |
| **Rain** | Rain slowed deliveries about 9% (Shippit, company analysis) and about 12% (a blog of unknown method). Both weak and second-hand. | Day | The machine's own rain slowdown: yes | Mostly known from the forecast | Surge pay, wider promised times | Cheap; weather already exists. |
| **Position error between towers** | Hong Kong:<br>- a consumer receiver erred about 50 m in the city against about 5 m in the open (Hsu group, second-hand);<br>- carrier-phase methods: mean error 1.8 m and 3.0 m in two canyons (arXiv 2109.00683, read). | Place (open sky) | Yes, tied to the buildings | A 3D map predicts it | Lidar, cameras, RTK | Matters for where the parcel is dropped and for the wall distance, rarely for minutes. |
| **Queues at chargers** | No public measurement for robot or drone fleets | Fleet state, hour | The fleet makes its own queue | A scheduler that knows the fleet state solves it | Rotas, battery swaps | Already in energy.js (bays, swaps). |

## My judgement

**What I would put in first: the wait at the shop.** It is the largest measured unknown (35% of an order's service time at Meituan). It applies to drones, rovers and couriers alike. No map or report knows it. The same machine meets the same shops every day.

**The trap.** Somebody has also measured how much of it can be predicted. Meituan's own features (shop, hour, queue, size, rain) explain half the variance, and boosted trees miss by 6.6 min on held-out orders. So the honest opponent for MiniMac is not the search but **a per-shop, per-hour table updated after every delivery, plus boosted trees on the same features**.

**The test.**
1. Run the table, the trees and MiniMac on unseen days.
2. Score each on the minutes of shop wait it removes by sending machines later.
3. Use the fixed threshold rules.

**When I would say no world model is needed.** If the table and the trees capture 90% or more of MiniMac's luck-free gain, this job needs a lookup table, not a world model. MiniMac earns its place only for:
- shops and buildings no machine has visited yet (carry-over by similarity);
- combinations a table cannot hold, such as the queue at the shop together with the hour and the rain.

**A warning about our own hands.** If we write the shop wait as "shop x hour effect plus noise" from the published averages, the result is decided when we write it. A table recovers the shop-and-hour part, and nobody can predict the noise. The test only means something with real order-level ready times.

**Where the data is.**
- **Meituan.** The order-level ready times behind the paper above do not appear to be public.
- **Grubhub.** There are anonymised instances with ready times at github.com/grubhub/mdrplib (240 instances, read second-hand). I have not checked file sizes. I would send you host, file and size before any download.
- **If neither has real ready-time variation:** a generator built from the published averages is the fallback, with the warning above on its results.

**My expectation.** The two unknowns that cost minutes, the shop and the last metres, both belong to a place and an hour. A table learned from one's own deliveries is the natural tool for both. I expect the table to capture most of the gain, and I would not be surprised to report that.

**The honest list is short:**
- two unknowns worth several minutes on every delivery (the shop, the last metres);
- one worth minutes on a few deliveries (failures);
- the rest are seconds, or are already known to a map and a forecast.
