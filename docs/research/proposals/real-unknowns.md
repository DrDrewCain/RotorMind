# What a delivery machine really meets that our simulator leaves out

> Design or evaluation plan. Implementation status may have changed. [Current documentation](../../README.md)

So far everything we measured was decided by the map, the weather report and a search:

| What we measured | What it was worth |
|---|---|
| Rover pace | Nothing |
| Rover machine choice | Nothing once luck is taken out (below) |
| Rover route | Under 1% once luck is taken out (below) |
| Drone routes under wind | Nothing |

Our simulator hides almost nothing. This page lists what real deliveries hide, largest first in minutes per delivery, with who measured it.

**Rule.** Something enters the simulator only because somebody measured it. Their numbers come with it.

**Marks.**
- "read": I read the number at the source.
- "second-hand": I found it only in a summary, a search snippet or the news.
- "memory": I know it but did not check it tonight.
- "my arithmetic": I computed it from the numbers given.

**Rover machine choice without luck.** Street life is drawn again from the moment of each decision; the past and the future orders stay as they were. The machine is picked on 5 draws and scored on 5 others. With rovers docked at the start the gain is 0.1% of seconds (95% interval -1.3% to 1.7%), against 3.7% for the best choice in hindsight on the same draws. With rovers docked by the pickups it is 0.5% (0 to 1.3%), against 1.8%. Both upper bounds are under the 3% we require. This rests on two cities (Boston and Kyiv), 4 seeds each, 24 decisions per layout: about three real choices per episode with today's seven doors. With twelve pickups and twenty-four drops there will be more choices, and the same test is then run once more, as it stands.

**Rover route without luck.** The same test on the route choice, 56 decisions per layout in the same 8 episodes: with rovers docked at the start the gain is 0.9% of seconds (0.2% to 1.7%) and costs 0.7% more energy, against 2.7% in hindsight. Docked by the pickups it is 0.0% (-0.6% to 0.6%), against 2.2%. Both upper bounds are under 3%.

**Wind.** The grounding rule is changing: mean wind against 12 m/s, and gusts judged by drift into the wall. That changes which flights are refused, not the wind result above.

| Unknown | Minutes per delivery | Who measured it | Varies by | Same machine meets it again? At what level | What a map and a search do | What companies do | In our simulator today; cost to add |
|---|---|---|---|---|---|---|---|
| **Wait at the shop** until the order is ready (restaurant food only) | **5.6 to 11.6 min per food order.** The sources disagree. | **Meituan**, one month in 2017, more than 1 million orders, 11 regions (Zhao, Papier, Teo, SSRN 4612561, 2023, read):<br>- shop waiting is 35% of an order's service time;<br>- in the paper's study region, the couriers' observed wait was 693 s per order (11.6 min);<br>- food takes 23.2 min on average, standard deviation 11.9 min;<br>- 14.5 min at 7-10 h, 25.7 min at 10-14 h.<br><br>**Hangzhou**, 2015, 40,786 orders: couriers stayed at the restaurant 5.8 min on average, standard deviation 7.4, longest 94.5 (Mao et al., SSRN 3469015, read).<br><br>**Grab**, region-wide: 6.4 min, then 5.6 min after just-in-time dispatch (2022, company page, read). | Shop, hour, order size, the queue at the shop, rain | Yes, the same shops every day. Learnable per shop and hour across days; it costs minutes on each leg | Nothing: no map holds it | **Predict the ready time and send the machine late.**<br><br>The authors' boosted trees use shop, weekday, hour, value, dishes, the queue at the shop and rain, trained on about 120,000 orders in one region. On held-out orders they miss by 6.6 min on average and explain 49% of the variance (read).<br><br>In the authors' simulation of that region (read):<br>- ready times known exactly: the wait falls to 0;<br>- ready times predicted: 291 s.<br><br>Merchants press "ready" (Grab, read). Uber tells merchants to add 10-20 min when busy (second-hand). | An order is ready the moment it is placed, and loading takes a fixed 5.4-6 s (ground.js).<br><br>Food is the parcel at restaurant, fast-food and café pickups, and 20% of the standard stream. For pharmacy totes and cartons I found no measured wait.<br><br>Cost: cheap, given order-level data. |
| **Last metres**: getting into the building, lifts, finding the door, handover | **Cannot be worked out per delivery** from what I read. In towers it is several minutes. | **Urban Freight Lab, Seattle Municipal Tower:**<br>- a courier's round in the tower took 20 min on average, of which 12.2 min went floor to floor and door to door (read);<br>- the round covered about 7 floors (second-hand);<br>- a shared locker cut the tower's total delivery time by 78% (read).<br><br>**Meituan** added 8 min to promised times for lifts and crossings. That is an allowance, not a measurement (SCMP 2020, second-hand).<br><br>**Hangzhou:** couriers who had delivered before within the same 200 m square as the drop were 3.3 min faster per order, standard error 0.17 (Mao et al., read). This is the only direct measure of learning from one's own deliveries that I found, and it is on the drop side. | Building type and height, hour (lift peaks), front desks | Yes, per building. Learnable across days; it costs minutes on a leg | Nothing: indoor routes and lift waits are not on the map | Lockers, building relay staff, delivery notes, padding the promised time | The drop is a point on the street with a fixed unload or winch.<br><br>Robots and drones skip the lift but wait for the customer to come out. I found no measured figure for that wait.<br><br>Cost: medium. |
| **Failed delivery**: nobody home, nobody answers | **Unknown.** Without a re-attempt time it cannot be worked out. If a failure costs one more leg, it adds 3-10% of a leg (my arithmetic). | **Parcels:**<br>- 2.8% fail in the US (97.2% first-attempt success in 2023, Parcel Perform, vendor, second-hand);<br>- UFL quotes 8-10% for US cities as a general figure, not its own measurement (read).<br>- Each failure costs USD 17.20 (Loqate, 2020, second-hand).<br><br>**Food:** no measured rate found. | Address, hour, weekday | Partly: repeat customers, who is home at which hour. Learnable over days | Nothing | Delivery windows, messages, lockers, safe-place drops | Never happens.<br><br>Cost: cheap, given someone's rates. |
| **Rain** | **About 3 min on a 30-min order, on rainy days only** (my arithmetic from 9-12%) | Shippit company analysis: deliveries about 9% slower in rain (second-hand). A blog of unknown method: about 12% (second-hand). Meituan's ready-time model uses rain as a feature (read). | Day | The machine's own slowdown in rain: yes, at the level of a day | Mostly known from the forecast | Surge pay, wider promised times | Cost: cheap, weather already exists. |
| **Crossings and crowds by hour** | **Seconds per crossing.** No measured mean found. | Chicago commuters lost 73 h a year in traffic (TTI 2019, second-hand).<br><br>The textbook signal-delay model averages (C-g)²/2C per crossing, where C is the signal cycle and g the walk time: about 20 s for a 90 s cycle with 30 s of walk (memory, my arithmetic). Validated within 1% at 18 Brisbane crossings (FHWA, second-hand). | Hour, crossing | Yes, at the level of seconds | Mostly known: typical speeds by hour, public signal plans. Only the day-to-day deviation is unknown | Routing on traffic history | We have signals, traffic and people. I have not checked that they vary by hour.<br><br>Cost: medium. |
| **Pavements and streets blocked** | **Cannot be worked out per delivery** | New York sidewalk sheds: 9,110 over about 400 miles, average age 485 days in 2023; 6,822 averaging 568 days in 2026 (city, second-hand). Short blockages: no rate found. Teleoperation studies name them as a cause of robot interventions, without rates (second-hand). | Street, month, hour | Long works: yes, for months (a day level). Short ones: no | Long works are in public permit data | Remote operators, rerouting | Cost: medium. |
| **Position error between towers** | **Seconds; metres at the drop** | Hong Kong:<br>- a consumer receiver erred about 50 m in the city against about 5 m in the open (Hsu group, second-hand);<br>- carrier-phase methods give mean errors of 1.8 m and 3.0 m in two canyons (arXiv 2109.00683, read). | Place | Yes, tied to the buildings | A 3D map predicts it | Lidar, cameras, RTK | Matters for the drop point and the wall distance, not for minutes. |
| **Queues at chargers** | **Unknown.** No public measurement for robot or drone fleets. | | Fleet state, hour | The fleet makes its own queue | A scheduler that knows the fleet state solves it | Rotas, battery swaps | Bays and swap waits are in the sky engineer's energy.js, which is uncommitted and outside the tree these results came from. |

## My judgement

I would put in first the wait at the shop for food orders. It is the largest measured unknown, 5.6 to 11.6 minutes per order. No map or report knows it, and the same machine meets the same shops every day.

The same paper also measured how much of it a plain model predicts: boosted trees on shop, hour, queue, size and rain explain half the variance and miss by 6.6 minutes on held-out orders. So MiniMac's real opponent is not the search. It is a per-shop, per-hour table updated after every delivery, plus those trees.

My proposal, for you to accept or change: if the table and the trees capture 90% or more of MiniMac's luck-free gain, including on shops no machine has visited, this job needs a lookup table, not a world model. The fixed threshold would still decide the gain over the search.

I expect that result. Both unknowns that cost minutes, the shop and the last metres, belong to a place and an hour. Of all the list, a world model has something only a table cannot do in two cases:
- carrying knowledge over to new places;
- mixing several signals at once.

The honest list is short: two unknowns worth minutes on every delivery, one worth minutes on a few, and the rest seconds or already known to a map and a forecast.
