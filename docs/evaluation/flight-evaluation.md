# RotorMind v1 flight evaluation

The local simulator loads an optional motion checkpoint and shows one-second
predictions in Diagnostics. Each drone uses one of two motion experts according
to current speed. Its 66 features describe the observation and current
guidance. Future positions and velocities supply the labels only. The browser MoE
and its camera readout still handle assignment estimates. The planner retains
dispatch, route, collision and energy decisions. Nothing here sends hardware
commands.

## Reproduce a local run

Use a new output folder. Each run needs the local simulator assets. Keep all
captures, logs and checkpoints outside version control.

```sh
run=$(mktemp -d)
for split in train validation holdout weather
do
    node scripts/flight_trials.mjs "$run/data/$split" "$split"
done
python3 -m scripts.train_flight "$run/data" "$run/model" --epochs 90
python3 -m scripts.evaluate_flight "$run/data" "$run/model" "$run/results.json"
for split in holdout weather
do
    node scripts/flight_trials.mjs "$run/fresh/$split" "$split" 500
done
python3 -m scripts.evaluate_flight "$run/fresh" "$run/model" "$run/verification.json"
```

The last command scores the same weights on fresh seeds. The evaluator checks
track hashes and site/seed combinations against both previous splits. It also
verifies that the PyTorch parameters and browser bytes agree. The simulator
reads `checkpoints/minimac-13-moe-jepa/flight.bin` at startup. Use the
selected model's `flight.bin` there after validation. Launch with
`python3 -m scripts.world_lab --no-live-weather`. The page verifies the byte
count and digest. Without weights, the rest of the simulator works as before.

## What the numbers mean

- **Flight** uses six drones in three mapped cities and three generated
  environments. Each test lasts 20 simulated minutes. Orders stop at minute
  ten. Late, deferred and unfinished orders count against the original total.
  The fleet receives blank label frames in these telemetry trials. Weather
  affects energy and dispatch in the second suite. No physical wind tunnel or
  real aircraft is involved.
- **Action** is the dominant signed velocity axis one second later, or hold
  below 0.25 m/s on every axis. All seven classes have their own recall.
  A change includes starts, stops and shifts between axes or directions.
  The labels describe the resulting motion. The baseline
  continues at the observed velocity. Positions are scored in metres after
  undoing the map scale. Sample counts refer to correlated timesteps.
- **Dispatch** ranks the feasible bids available before an order is sent.
  The learned ranker uses quoted time, energy, wind and load. It never receives
  the dispatcher's cost, choice or post-assignment state at prediction time.
  The score is agreement with the dispatcher among immediate orders with
  multiple options. The nearest eligible drone is the baseline.
- **Orders** compares raw quotes to a robust linear correction trained on
  prior completed trips. Each estimate must be within 10% of the actual
  duration or battery consumption. Eligibility and paired counts are logged.
  Dispatch ranking and this correction are offline diagnostics. The online
  browser comparison in [Panorama](panorama.md) uses a separate learner.
- **Controller** checks clearance, separation and motion on empty batteries
  every tick. Both pickup and delivery must be within 1 cm of the commanded
  hover coordinates. The simulator tracks landing and station keeping at
  discrete ticks. These checks establish no real-world safety guarantee.

## Camera matching

`python3 -m scripts.panorama_match VIEWS OUTPUT CITY1.rgb CITY2.rgb` fits
a small offline scorer on the original encoder maps and selects an epoch on
the original validation map. VIEWS contains 64 raw panoramic captures per
map before yaw augmentation. Each test city supplies 64 same-bearing
candidates per query. The scorer combines rotated encoder predictions with
the four visible seams bordering each candidate. The query never sees its
missing face. Exact ties count against it, including repeated sky tiles.
This measures retrieval, separate from object detection and dispatch.

[Documentation](../README.md)
