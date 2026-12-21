# RotorMind v1 model card

RotorMind is an experimental robotics world model for the local drone
simulator. It forecasts motion, trip time and energy use. The route planner
still decides dispatch and movement. Use it for simulation and research.
There has been no validation for operating physical vehicles.

## What runs

- The sparse transformer has **1,009,661,184 parameters** across 16 layers
  with 101 feed-forward experts in total. Top-one routing selects one expert
  per layer for each token, about 190.8 million active parameters. A batch
  can touch more experts. Text is one input modality.
- The core grew from a 190.7M next-token model and received 24 further
  training steps. It has limited post-growth training. The panoramic encoder,
  motion predictors and audio input were trained separately. Their results
  do not establish end-to-end multimodal control.
- Browser readouts update from eligible completed trips after scoring.
  Core weights stay fixed during ordinary simulation. A local
  [task adapter](docs/guides/fine-tuning.md) can specialize the representation.
- The Q8 package occupies about 1.01 GB on disk. On two overlapping test
  requests `?edge=1` reduced allocated WebAssembly memory from 1,014,562,816
  to 105,971,712 bytes with matching routes and hidden states. Total RAM
  includes the renderer, browser, cached bytes and other allocations.
  Edge mode trades repeated reads for memory. No board benchmark exists.

## Route-free evaluation

The [browser test](tests/integration/flight_e2e.cjs) exercises autonomous
survey, voice review, camera label confirmation, delivery and restoration
of learned state. It uses a prerecorded command and a simulation. The
controller still plans routes. Motion-only experts receive recent position
and velocity, with no destination or assignment. An offline variant also
uses recent orientation.

Across 11 [EuRoC](https://projects.asl.ethz.ch/datasets/euroc-mav/)
recordings, the simulation-only predictor scored 23.16% on 1,330 one-second
action forecasts. With whole-flight training, validation and test splits,
three route-free models scored 60.68% pooled across their test folds.
Adding orientation gave 61.28% (macro F1 0.472), versus 53.83% for holding
velocity constant. It missed all 36 climbs, despite predicting position
within one metre 99.25% of the time. These results use reference telemetry.
They fall short of the 90% action threshold. They do not measure navigation
from raw cameras or inertial measurements.

Use the [reference CSV files](https://github.com/HKUST-Aerial-Robotics/VINS-Mono/tree/90dabb5ec79946ae42fd2e1e91d4e69aabe1e25d/benchmark_publisher/config)
in a local directory. Train one model per fold and keep evaluation data
separate from training and online adaptation.

```sh
for fold in 0 1 2; do
  python -m scripts.train_recorded_motion "$EUROC" "runs/flight-$fold" --fold "$fold" --inertial
done
python -m scripts.cross_validate_motion "$EUROC" "$SIM_MOTION_MODEL" \
  runs/flight-0 runs/flight-1 runs/flight-2 runs/evaluation.json
```

The baseline uses `scripts.train_flight --motion-only`. The default stride
uses one outcome per second. With `--stride 1`, adjacent windows overlap
by 995 ms. Report them separately. The [stress evaluation](scripts/score_cases.py)
scores each capability independently and accepts `--require-pass`.

### Observe learning locally

```sh
python -m scripts.train_recorded_motion "$EUROC" runs/mixed --simulation "$SIM_TRACKS"
python -m scripts.live_motion runs/mixed runs/session --recordings "$EUROC" --simulate
```

Open `http://127.0.0.1:7481/`. The monitor scores each prediction before
updating the active expert’s output layer. The four recorded flights play
once, then new simulated tracks follow at one sample per second. Each change
is logged to `updates.jsonl` and the current local copy to `candidate.bin`.
Use a new run directory for each session. Stop with Ctrl+C. To supply a
local stream instead, replace both source flags with `--stdin` and follow
the [JSONL input format](scripts/live_motion.py). The base model and flight
controller are unchanged. Learning can reduce accuracy.

## Live training and capacity

The [training observatory](docs/evaluation/flight-evaluation.md#live-multimodal-training)
distinguishes total core parameters, parameters active for one token,
parameters eligible to learn, and weights changed by each update. The
current core size is a starting point for further routed growth. In full
mode, the original FP32 checkpoint and the adapters learn together on
alternating instruction and command prompts. The compact mode explicitly
uses cached features and trains only the adapters. Neither mode promotes a
candidate to the browser. All 18 checks must reach 90% before a separate
real-time end-to-end evaluation.

## Local evaluation

| Measure | Previous | Candidate | Test population |
| --- | ---: | ---: | --- |
| One-second motion class | 96.17% | 97.15% | 258,984 observations |
| Moving only | 93.69% | 94.68% | 116,368 observations |
| Action changes | 83.10% | 88.92% | 34,507 changes |
| Starts | 68.69% | 79.63% | Starts in the same tracks |
| Stops | 93.15% | 95.13% | Stops in the same tracks |
| Turns | 86.11% | 91.06% | Turns in the same tracks |
| Masked camera retrieval, top one | 74.48% | 90.80% | 2,304 queries, 64 candidates each |
| ETA within 10% | 70.00% | 75.00% | 60 paired deliveries |
| Energy within 10% | 60.00% | 68.33% | Same 60 deliveries |

Motion compares two predictors on 36 identical simulated tracks across the
holdout and weather suites. Adjacent observations are correlated. The
planner completed 558 of 559 orders and met 556 deadlines. Those counts
measure the simulator controller. The retrieval experiment matches a
withheld face using adjacent views from six held-out cities. It does not
measure obstacle recognition. The route comparison uses the previous
median calibration and the new local correction on Hong Kong, New York
and San Francisco. Mean absolute error fell from 35.53 to 27.75 seconds
and 1.66 to 1.41 battery percentage points. The sample is small.

See [flight evaluation](docs/evaluation/flight-evaluation.md) and
[panorama experiments](docs/evaluation/panorama.md) for protocols and limitations.

## Optional voice input

Voice starts off and requires a tap for each recording. Commands become
drafts for manual review. Anyone nearby can be heard. At a confidence
threshold of 0.8 the encoder accepted the correct intent on 245/360 clean
commands (68.06%) and 215/360 noisy commands (59.72%). Before rejection,
top-one accuracy was 84.72% and 81.11%. False accepts were 1/220 and
2/220 on the corresponding negatives.

Commands used held-out synthesized voices. Background examples included
100 real audiobook samples per condition. Interference used simulated
rotor harmonics, wind and hiss. The estimated signal-to-noise improvement
of 4.54 dB applies to spectral power features. Real microphones, competing
speakers and real rotor recordings remain untested. See
[device controls](docs/guides/edge-voice.md).

## Distribution

The [RotorMind license](LICENSE) permits noncommercial research. Commercial
AI use requires separate written permission. Trained weights, private
examples and recordings stay local. See the [data credits](README.md#data-licences-and-credits)
for map, simulation and asset sources. The internal `minimac-13` path
preserves compatibility with existing checkpoints.
