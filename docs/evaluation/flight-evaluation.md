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

## Live multimodal training

Run the observatory on loopback with Python, CPU PyTorch and Node. It
requires local model and data files. No microphone, flight controller or
cloud account is involved. The directory names below refer to outputs of
the training and capture scripts, outside version control.

| Input | Contents |
| --- | --- |
| `$parent` | Original FP32 `model.pt` and `tokenizer/` for the Q8 manifest |
| `$root/core` | Matching quantized export from `scripts.export_minimac_web` |
| `$root/commands`, `$root/states.json`, `$root/audio1` | Local PCM index, command states and audio input weights |
| `$root/views`, `$root/encoder`, `$root/detail` | Matched RGB and RGB64 views, panoramic encoder and trained detail matcher |
| `$root/motion8/training.json` | Dispatch ranking and calibration from the flight trainer |
| `$frames` | Simulator RGB-D frames, masks and split manifest from the camera capture harness |
| `$motion` | Growing `updates.jsonl` from the separate EuRoC and simulator run of `scripts.live_motion` |

The [simulator pack](../getting-started.md#prepare-the-scene) supplies
`assets/models/manifest.json` for the local fleet episode generator.
The trainer also needs `checkpoints/camera-11/camera.npz` and the local
inputs above. The asset downloads contain no trained weights. Use a new
run directory each time.

```sh
python -m scripts.world_inputs "$root" "$root/world-language.pt"
python -m scripts.live_world "$root" "$run" --core "$parent" \
  --frames "$frames" --motion "$motion" --port 7482
```

Open [the local dashboard](http://127.0.0.1:7482/). Select a row for its
sample count and trend. **Breakdown** shows how the trainable parameters
are distributed. **Guardrails** shows per-class recall and rejection tests.
Use `--steps N` for a finite run. By default the training loop continues
until interrupted. Its HTTP server is read-only. Press Ctrl+C to close it.

The core size is a checkpoint measurement. One expert per layer contributes
to each token. Different tokens can select different experts. The dashboard
counts unique trainable tensors once, including tied embeddings, and counts
actual changed FP32 entries after each step. It excludes the independent
motion learner. The sparse training workflow in `scripts.train_sparse`
evaluates additional experts. The live trainer preserves its loaded layout.

**Full-core mode** recomputes current features from token IDs for all text
examples and command anchors. One prompt per batch retains the backward
graph to limit RAM. The trainer alternates a sampled instruction with one
of the eleven command anchors. Text intent, sound and voice-to-parcel losses
can reach the core. The camera, tag, panorama, assignment, duration and
energy branches also train their own weights. Independent camera and fleet
losses have no gradient path into the core. Choosing `--adapters-only` in
place of `--core "$parent"` explicitly selects the cached-feature experiment.

**Camera growth** is optional. Run
`python -m scripts.world_spatial "$root" "$frames" "$root/spatial.pt"`
and pass `--spatial "$root/spatial.pt"` if the trial produces a checkpoint.
The extra 10,829 weights must improve development pixel accuracy by at least
0.5 percentage points with no class losing more than one point of recall.
Only training images receive material recoloring. The development images
are separate from the two monitored environments.

### Reading the checks

- Each batch produces eight simulated missions and a sample of existing
  sensor examples with fresh perturbations. Rolling scores use the last
  60 batches **before** their own updates. Repeated noisy views of a frame
  or clip are related observations.
- Validation runs every 20 steps on fixed probes. These are development
  measurements after repeated inspection. Keep a separate new test set for
  final acceptance. Original scores use the initial readouts and cached Q8
  features. Use the step-zero measurement to compare a warm start to itself.
- The camera sees 48 maze and yard frames. A pixel is one sample. The
  panorama task retrieves one of 64 views under added noise. Identical top
  scores fail. Tag recognition assumes an already localized crop.
- Text has three intents and 24 distinct validation phrases. Voice uses a
  separate synthetic speaker split, noisy commands and noncommands. Parcel
  lookup requires both an accepted correct command and the correct slot
  from an earlier observation. Corrupt tag rejection uses a fixed check.
- Fleet metrics condition on delivered trips with competing eligible bids.
  Dispatch measures planner agreement. Time and energy each allow 10%
  relative error. Excluded trials are reported separately.
- The two flight rows show cumulative predictions before updates, with a
  120-step rolling view. The recorded replay finishes after four flights.
  Its result stays fixed while fresh simulator data arrives. Evaluate a
  new motion candidate with a fresh replay and a new log.
- All eleven signals and seven guardrails must independently reach 90%.
  Missing evidence, a stale simulator feed and incomplete replay block
  readiness. Passing only indicates eligibility for a separate real-time
  end-to-end test. Neither training nor passing changes the controller.

### Why recorded flight can stay flat

The one-second direction score comes from a separate pair of small motion
experts. The 1B core receives language and spoken-command updates. It does
not make this prediction. The dashboard retains all decisions made before
each motion update. After the four EuRoC flights finish, new simulation
observations cannot change that recorded score.

Use a motion-only model directory in `$base` and the eleven EuRoC CSVs
in `$euroc`. Start with fresh directories for each run. The deterministic
generator accepts a first seed and episode count. Without arguments it
keeps its random, single-flight behavior.

```sh
mkdir "$data"
node scripts/motion_feed.mjs 121700001 288 > "$data/train.jsonl"
node scripts/motion_feed.mjs 231700001 54 > "$data/dev.jsonl"
node scripts/motion_feed.mjs 341700001 96 > "$data/test.jsonl"
python -m scripts.flight_history "$base" "$euroc" "$data" "$history" --epochs 28
python -m scripts.evaluate_history "$base" "$history/history.pt" "$euroc" \
  "$data/test.jsonl" "$data/paired.json"
python -m scripts.live_motion "$base" "$stream" --recordings "$euroc" \
  --history "$history/history.pt" --fast-replay --simulate --port 7484
```

Point the dashboard at `$stream/updates.jsonl`. Fast replay removes sleep
between stored observations. Each prediction still looks one second ahead.
The optional residual uses the most recent six observations, velocity from
150 ms earlier, position changes and elevation relative to the start.
Development data selects the strength of the correction and a vertical
class offset for each source. A zero strength disables the learned residual.
The adaptive readout then still learns with a smaller update bound. The
standalone readout bytes omit the residual, its calibration and its history.
Keep the history checkpoint with the experiment. This path is offline or
simulator only.

Run the following audit in a second terminal after replay finishes. The
log must start with the four recordings in test order. Append additional
model directories to check different frozen predictors.

```sh
python -m scripts.diagnose_recorded "$euroc" "$stream/updates.jsonl" \
  "$data/diagnosis.json" "$base"
```

The audit checks the live labels against the original velocity columns,
counts false climb predictions and separates steady from changing motion.
It compares identical target times across horizons. Each diagnostic model
gets 400 updates per seed with three seeds. The two-flight result averages
all ten pairs in the training split. The 20 overlapping sampling offsets
measure sensitivity only. They do not provide independent test flights.

#### Recorded experiment on December 20, 2026

Five training flights contained 20 climbs in 682 one-second targets. The
four monitored flights had 15 in 448 targets. Only one of those 15 was
already climbing at prediction time. All 448 live labels matched. The
frozen mixed predictor missed all 299 overlapping climb windows across
the 20 offsets. These results describe the same four flights throughout.

| One-second prediction | Correct | Accuracy |
| --- | ---: | ---: |
| Keep the current direction | 230/448 | 51.34% |
| Previous adaptive readout | 241/448 | 53.79% |
| Frozen mixed experts | 248/448 | 55.36% |
| Smaller updates alone | 248/448 | 55.36% |
| Smaller updates and calibration | 249/448 | 55.58% |
| Expanded history experiment | 253/448 | 56.47% |

The live run used zero history gain for recordings and 0.75 for simulation.
It scored 196/230 on steady motion and 53/218 on changes, with zero climb
predictions. The expanded run trained on 864 simulated flights and used
192 fresh flights starting at seed 451700001 for evaluation. It improved
simulation from 19,870 to 20,667 correct in 22,848 steps (90.45%). It
missed all 15 climbs and 15 descents in the recordings. It remains a
research candidate. Neither run qualified for the full test.

| Diagnostic network | Accuracy | Keep direction |
| --- | ---: | ---: |
| 1 second ahead | 48.59% | 51.34% |
| 500 ms ahead | 66.59% | 64.73% |
| 250 ms ahead | 81.18% | 80.13% |
| 100 ms ahead | 92.93% | 91.52% |

At one second, the same diagnostic network averaged 44.00% using two
training flights and 48.59% using five. A linear classifier scored 53.35%.
The five-flight network reached 75.33% on training windows. These gaps
suggest limited generalization. The shorter horizons cannot satisfy the
one-second gate. A new test needs independent recordings with more
changes in direction and synchronized sensor measurements before onset.

### Optional language, speech and panorama evaluation

Train a spectrogram branch using the same command space. Development
speakers must be separate and both clean and noisy unknown rejection must
reach 90%. The lexical branch fits only training wordings and additional
authored vocabulary. The panorama branch compares visible seams at three
scales. All original directions, ties and rejected commands still count.

```sh
python -m scripts.world_audio "$root" "$audio" --epochs 44
python -m scripts.evaluate_refinements "$root" "$frames" "$initial" \
  "$audio/audio.pt" "$data/paired-views.json"
python -m scripts.live_world "$root" "$run" --core "$parent" \
  --initial "$initial" --refine "$audio/audio.pt" --frames "$frames" \
  --motion "$stream/updates.jsonl" --port 7483
```

Use an unrefined adapter checkpoint without FP32 updates for `$initial`.
The paired evaluator compares cached Q8 representations before live
training. It also checks 45 additional wordings plus different noise on
the same speakers and cities. The latter are repeat measurements.
A refined checkpoint already includes the new branches. Omit `--refine`
when resuming it. The dashboard separates successful command recognition
from parcel selection conditional on recognition and shows panorama scores
for sides, upward views and downward views.

### Verification and recovery

`state.json` exposes the last snapshot. `updates.jsonl` logs per-batch
scores, weight changes and validation results. `candidate.pt` stores the
adapter checkpoint and its matching core revision. The private `core.jsonl`
stores the parent hash, token IDs and numerical gradients at the core
output. It avoids repeatedly writing multi-gigabyte model copies. Keep
this journal local with the checkpoint. It is never served by the dashboard.

For a warm start, add `--initial "$previous/candidate.pt"` to a new run.
The full-core trainer replays the sibling journal to the saved step using
the same parent, PyTorch version and CPU thread count. Adapter optimizer
moments and observation history begin fresh. Passing a new `--spatial`
replaces the previous camera with the qualified camera trial. To verify a
journal independently, use the core revision printed by the dashboard.

```sh
python -m scripts.world_core "$parent" "$run/core.jsonl" --steps 20
```

The first and every twentieth step include a full weight digest. The
replayer verifies those hashes and the changed scalar count for every step.
An optional `--export NEW_FILE` writes a separate FP32 checkpoint. Allow
roughly 4 GB of additional disk space for the current core. The original
model and browser package remain unchanged.

[Documentation](../README.md)
