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

### Transfer across flight recordings

The offline forecaster encodes 21 velocity observations spanning the past
second into 64 features. It predicts velocity and direction at 100, 250,
500 and 1,000 ms. The optional maneuver objective uses future motion as a
training label only. Continuing, braking, turning, climbing, descending
and holding are observable outcomes. They do not identify pilot intent.
The model receives no route, setpoint, flight name or future samples.

The same five EuRoC training flights and two development flights were used
in every run. We selected epochs on development accuracy plus 0.15 times
macro recall at one second. The four evaluation flights supply the same
448 one-second targets for every run. Each horizon starts at the same
issue time, so the shorter horizons have different target timestamps.
Only one second counts toward the goal. Means below use three seeds
(183, 37, 91), 35 epochs each, and a fixed number of optimizer steps.
The 45 climb attempts repeat the same 15 events across three runs.

| Training data | Development at 1 s | 100 ms | 250 ms | 500 ms | 1 s | Macro recall at 1 s | Climbs caught / predicted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EuRoC | 63.17% | 89.96% | 85.79% | 70.16% | 53.42% | 43.24% | 2 / 11 |
| Add 36 TII flights | 65.17% | 90.25% | 84.45% | 70.09% | 56.40% | 45.37% | 2 / 7 |
| Add 87 more NanoBench flights | 64.17% | 89.66% | 84.67% | 70.16% | 54.39% | 44.15% | 3 / 25 |
| All data with maneuver objective | 64.00% | 90.48% | 85.64% | 70.39% | 54.76% | 43.66% | 2 / 12 |

Adding TII improved two runs and tied one. Pooling NanoBench changed
the training distribution and reduced average accuracy. A third of each
full minibatch comes from the extra pool. Across all sources we constructed
116,482 overlapping training windows at a 50 ms stride. Each epoch samples
a subset. These windows do not represent independent flights. The test
flights have been inspected repeatedly during development. Evaluate on
fresh recordings before making generalization claims. None of these
forecasters controls the simulator or changes the live recorded score.

Reproduce with local CSVs. Use the 18 autonomous and 18 piloted
`*_500hz_freq_sync.csv` tables from the
[TII flight dataset v3.0.0](https://github.com/tii-racing/drone-racing-dataset/releases/tag/v3.0.0)
in `$tii/autonomous` and `$tii/piloted`. Point `$nano` at
[NanoBench's dataset directory](https://github.com/syediu/nanobench/tree/934a1ab92c458cad99c9278a5cb63bf68af6e56c/datasets/dataset).
Of 107 files, 20 have identical bytes to an earlier file. The importer
records these duplicates, splits at timestamp gaps and calculates causal
velocity from past positions. It only uses segments long enough for both
history and forecast. All sources share the simulator's vertical Y axis.
Resampling holds the latest available value. Published measurements may
already include offline interpolation.

```sh
for seed in 183 37 91; do
  python -m scripts.forecast_transfer "$euroc" "$data/base-$seed" --seed "$seed"
  python -m scripts.forecast_transfer "$euroc" "$data/tii-$seed" --seed "$seed" --extra "$tii"
  python -m scripts.forecast_transfer "$euroc" "$data/all-$seed" --seed "$seed" --extra "$tii" --nanobench "$nano"
  python -m scripts.forecast_transfer "$euroc" "$data/turn-$seed" --seed "$seed" --extra "$tii" --nanobench "$nano" --maneuver
done
```

Each new directory contains `forecast.pt` and `metrics.json` with split
hashes, confusion matrices, per-flight results and change versus steady
counts. The live learner instead scores each recorded prediction before
updating, so its cumulative accuracy is a separate measurement.

To replay NanoBench as an independent source, use only checkpoints
trained without NanoBench. The command checks recording hashes against
the original run, removes duplicates and scores once per second without
updates. Use the companion metrics and checkpoint from the same local
training directory.

```sh
python -m scripts.forecast_transfer "$data/tii-183" "$data/nano-replay.json" \
  --replay --nanobench "$nano"
```

On 3,305 one-second targets across 87 distinct recordings, repeating the
current direction scored 49.41%. The EuRoC-only model averaged 60.81%
and the EuRoC plus TII model averaged 61.52%. The latter caught 76 of 372
climb attempts (124 distinct targets repeated three times). It improved
one seed, tied one and regressed on one. This is limited evidence of
transfer, with substantial uncertainty on vertical motion.

#### Additional route-free training

Each row uses the same 35 epochs, three seeds, five EuRoC training
flights and 36 TII recordings. The training pool includes 52,034 overlapping
windows. Use the preceding TII command with the listed flags and a new
output path per run. Replay each checkpoint on NanoBench separately.

| Training options | Development | EuRoC | EuRoC macro recall | Climbs caught / called | NanoBench |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior TII run | 65.17% | 56.40% | 45.37% | 2 / 7 | 61.52% |
| `--context` | 63.67% | 55.51% | 44.10% | 1 / 5 | 61.69% |
| `--balanced` | 64.00% | 56.32% | 46.02% | 2 / 8 | 60.47% |
| `--balanced --displacement` | 62.33% | 54.99% | 44.58% | 3 / 19 | 61.13% |

All scores use one second of lead time. The context trial adds 15 older
velocity samples spanning the previous four seconds and combines eight
heading transforms at inference. Padding with the earliest observation
keeps every cold start. Balancing uses inverse square roots of direction
frequencies from EuRoC training windows. Displacement integrates past
velocities over five time scales, estimates height relative to the running
extrema and resets at each recording gap. Only 15 distinct climbs occur
in the 448 EuRoC targets. The displacement trial gained one catch over
three repeats while increasing false climb calls from five to sixteen.
None of these trials improved mean accuracy on both recording sources.

### Speech and panorama transfer

The optional command encoder uses phrase supervision during training and
projects to the existing 896-dimensional command space. At inference the
temporal, spectrogram and new command encoders each see five versions of
the same utterance, including small pitch and speed changes. When one
branch votes unknown, both others must agree to override it. The 0.80
acceptance threshold still applies. This is an experimental change to
the simulator's validation path. It does not authenticate a speaker, turn
on a microphone or authorize hardware commands. The extra passes cost
compute and have not been benchmarked on an edge board.

The panorama matcher compares visible seams to a closed bank of 64
candidate faces. Each candidate occurs once. It normalizes scores across
both queries and candidates, so a prediction depends on the other queries
in that bank. This assumption does not hold for arbitrary single-image
retrieval. No row or candidate index enters the learned score. Exact ties
remain misses. In the six fixed evaluation cities, only 192 of the 384
clean upward images are distinct within their respective banks.

For the photo experiment, use Pillow and a folder of 128 distinct 2:1
outdoor urban panoramas from [Poly Haven](https://polyhaven.com/hdris/urban)
in tonemapped JPEG format. The source images are [CC0](https://polyhaven.com/license).
The local trial excluded sources missing coordinates and sources near
development or evaluation cities. The checkpoint records filenames and
hashes of the projected cubes. Omit `--extra` to reproduce the simulator-only
comparison. Development uses Miami. Evaluation uses all six original cities.

```sh
python -m scripts.command_transfer "$root" "$data/speech" --epochs 56
python -m scripts.seam_transfer "$root" "$data/seams" --epochs 40 --extra "$photos"
python -m scripts.evaluate_refinements "$root" "$frames" "$initial" "$audio/audio.pt" \
  "$data/transfer.json" --command "$data/speech/command.pt" --seam "$data/seams/seam.pt"
python -m scripts.live_world "$root" "$run" --core "$parent" --initial "$initial" \
  --frames "$frames" --motion "$stream/updates.jsonl" --refine "$audio/audio.pt" \
  --command "$data/speech/command.pt" --seam "$data/seams/seam.pt" --port 7485
```

Use a new run directory. Omit the patch flags when reloading a checkpoint
that contains the encoders. The two optional paths train alongside the
existing readouts. When transfer flags are present the paired evaluator
uses the earlier refined model as its control. Scores use the same examples
and cached Q8 core for both sides.

| Measurement | Refined control | Transfer | Control, other noise | Transfer, other noise |
| --- | ---: | ---: | ---: | ---: |
| Spoken command | 302/360 | 319/360 | 294/360 | 308/360 |
| Voice through parcel selection | 186/216 | 202/216 | 179/216 | 193/216 |
| Reject unknown speech | 212/220 | 213/220 | 215/220 | 211/220 |
| Masked panorama | 1,959/2,304 | 2,031/2,304 | 2,025/2,304 | 2,076/2,304 |

The second conditions change noise, speech order and panorama gain on
the same speakers and cities. The joint task falls below 90% on the second
pass, and unknown rejection loses four correct answers there. The panorama
score crosses 90% only under the second conditions. The original conditions
remain the gate. With the new matcher and no photos, the fixed score was
also 2,031/2,304. Adding the photos recovered two upward faces and lost
two side faces. These observations do not establish a photo training gain.

#### Continuing sensor training

Use `--initial` with the prior command or seam weights and a fresh output
directory. The seam checkpoint must match the training cities, development
city and photo hashes. Fine-tuning the seam matcher for 40 epochs with
paired edge permutations and a loss over complete banks gave 2,033/2,304
on the fixed probes and 2,076/2,304 with different noise. The fixed
counts were 1,485/1,536 side views, 183/384 upward and 365/384 downward.
The two extra matches warrant checking again on new cities.

For speech, `--initial` varies the simulated microphone response and
tempo. The optional `--remix` regenerates interference from −6 to 16 dB
SNR every four epochs before selecting frames from the training mixture.
The optional `--align` adds a contrastive loss across training speakers
with the same intent. Unknown clips never form positive pairs. Each run
starts from the same command checkpoint and keeps the 0.80 acceptance
threshold. The paired comparisons below use fixed Q8 core representations.
Each column counts correct decisions on the same 360 commands or 220
unknown clips.

| Additional training | Fixed commands | Other noise | Fixed unknown rejection | Other noise rejection |
| --- | ---: | ---: | ---: | ---: |
| None | 319 | 308 | 213 | 211 |
| Channel and tempo, 20 epochs | 315 | 308 | 214 | 212 |
| Channel and tempo with `--remix`, 24 epochs | 318 | 309 | 214 | 211 |
| Channel and tempo with `--align`, 20 epochs | 319 | 312 | 210 | 211 |

Cross-speaker alignment raised command accuracy on development voices
from 86.11% to 87.50% clean and from 90.83% to 93.33% with interference.
On the fixed test voices, accepted correct commands remained at 319/360.
Voice through parcel selection rose from 202 to 203 of 216 fixed cases
and from 193 to 196 under other noise. Three additional unknown clips
were accepted on the fixed test. These trials remain offline.

The separate browser dock check uses the ground vehicle. Run the lab
with `--no-live-weather --no-voice` and open `/?check=gate`. Fleet mode
hides the dock. A pass requires both visible and absent markers, a real
hit, positive color margin, a measured detection distance and deterministic
replay. This rendering check does not contribute to the 18 learning gates.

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

To audit coverage, append `--coverage "$data/coverage.json"` to the
replay command. It tracks one bit for each scalar that changed in FP32.
Repeated changes and reversals count once. The replay counts tied
parameters once and includes unused experts in the denominator.
The reported top-1 bounds add shared changes to the minimum and maximum
counts per layer. Actual paths may cover a narrower range.

In a verified 120-step replay, 423,222,728 of 1,009,661,184 core weights
changed at least once. Changes reached 97 of 101 experts and 25,353,961
of 36,648,192 shared weights. Across a path of 190,788,864 parameters,
between 32,978,445 and 142,350,901 could have changed during this window.
The median text update changed 232 scalars. The median voice and parcel
update changed 9,602,855. The audit cannot establish which weights changed
during earlier training. It excludes the 2,033,851 adapter parameters.

The first and every twentieth step include a full weight digest. The
replayer verifies those hashes and the changed scalar count for every step.
An optional `--export NEW_FILE` writes a separate FP32 checkpoint. Allow
roughly 4 GB of additional disk space for the current core. The original
model and browser package remain unchanged.

[Documentation](../README.md)
