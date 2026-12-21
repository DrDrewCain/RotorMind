# Panoramic vision and trip forecasts

The simulator pairs RotorMind's browser MoE with a small, locally trained 360°
camera encoder. The model predicts how much to add to a route's duration and
energy quote. Diagnostics shows the estimate for each active job and recent
mean absolute errors on matched trips. Dispatch and flight remain under the
route planner's control. Camera classification and collision checks are separate.

See [Flight evaluation](flight-evaluation.md) for the separate motion model and dispatch tests.

## Train on local scenes

Use the [simulator prerequisites](../getting-started.md), Python with PyTorch and NumPy,
Node 22 or later, Playwright and Chrome. The training set comes from the
simulator's local maps. The visual encoder starts with random weights.

Start the lab in one terminal from the repository root.

```sh
python -m scripts.world_lab --port 7476 --no-live-weather --no-panorama
```

Collect views and train in a second terminal.

```sh
out=$(mktemp -d)
node scripts/collect_views.cjs "$out/views"
python -m scripts.train_panorama "$out/views" --holdout Seattle --epochs 60 --seed 83
```

The collector checks the requested map, renders 64 poses per city and records
the isolated simulator window. Each RGB file holds 1,152 bytes per pose.
Training checks for duplicate observations across splits. It writes
`vision.bin`, `training.json` and `training.pt` under
`checkpoints/minimac-13-moe-jepa/`. These generated files stay local.
Use `--output` with a new directory to preserve an earlier experiment.
Only the 40,192-byte encoder export is needed by the browser.

For the larger experiment, use a fresh folder with 20 training cities and
one validation city. Keep Seattle, Vancouver and Munich out of that folder.

```sh
CITIES=Amsterdam,Bangkok,Barcelona,Beijing,Berlin,Boston,Cairo,Chicago,Dubai,Istanbul,London,Miami,Mumbai,Paris,Rome,Seoul,Shanghai,Singapore,Sydney,Tokyo,Toronto \
  node scripts/collect_views.cjs "$out/cities"
python -m scripts.train_panorama "$out/cities" --holdout Miami --epochs 42 \
  --seed 83 --yaw-augment --output "$out/rotated"
```

This saves a separate candidate in `$out/rotated`. The trainer turns each
training cube by 0°, 90°, 180° and 270°, keeping the poles aligned with the
horizon. It reports 1,280 original poses and 5,120 training examples. Miami's
64 poses keep their original orientation. Overlap checks include rotated views.

Restart the lab after training, omitting `--no-panorama`.

```sh
python -m scripts.world_lab --port 7476 --no-live-weather
```

Open [Seattle](http://127.0.0.1:7476/?place=Seattle&rate=4&model=on)
and choose **Diagnostics**. The local server advertises the model's SHA-256
digest in the page. The browser validates the weights once and runs the encoder
locally. Camera pixels stay in the tab during inference. Without the optional
export the fleet continues with the browser core alone.

## What learns

1. Six simultaneous 90° views cover the sphere in fixed world directions.
   Each 64 × 64 face becomes an 8 × 8 RGB grid. A perspective area weight
   reduces the contribution of tiles near cube corners.
2. A shared 192 → 48 → 16 network encodes each face. During training the
   predictor sees five embeddings and the missing direction. Its target comes
   from an exponential moving average of the encoder. Other locations facing
   the same direction supply negatives. An auxiliary reconstruction loss
   preserves appearance. Only the shared encoder is needed at inference.
3. On each eligible drone assignment, a control gets RotorMind's 896 hidden
   features. A second readout gets the same features plus 96 visual values.
   Both predict corrections to the same quote, with a floor of zero on final
   duration and energy. The first eligible delivery supplies a lesson.
   Subsequent deliveries score predictions before teaching either readout.
4. The browser learns the regression weights online. The MoE core and vision
   encoder stay fixed during flight. A new visual checkpoint invalidates both
   matched readouts together, preserving unrelated learning. Busy, late or
   failed captures and reassigned jobs cannot teach just one of the pair.

Both readouts limit extrapolation when an early feature has almost no
variance. With `n` past lessons in a regression window, each incoming
standardized feature is clipped to ±max(3, √(n−1)). That range contains all
observed training values. The limit applies to predictions and to the errors
used for weighting windows. The planner and ordinary MoE readouts are unchanged.

The drone comparison uses `route-v3`. Duration begins with a route-length
correction for overlapping climb and cruise. Energy starts at 1.09 times
the quote. A bounded residual and recent ratios update both estimates.
After three completed trips, a stable local pace gets more weight than a
variable one. Stopped and withdrawn jobs supply no ratios. Replay keeps
the older `median8` and `route-v2` rules so recorded histories can still
be checked. The [model card](../../MODEL_CARD.md) gives paired results.

## Match a missing camera face

Set `FULL_RGB=1` when running `scripts/collect_views.cjs` to save full-size
faces alongside the pooled RGB grids. Use 64 poses per city. Train the
[baseline matcher](flight-evaluation.md#camera-matching) on the encoder's
original training maps. Keep the holdout cities out of that training folder.
Place paired files for all maps in a separate directory for the detail run.

```sh
python -m scripts.match_detail "$out/paired" "$out/baseline/matcher.pt" "$out/detail" --encoder "$out/rotated"
```

The offline scorer checks each full-resolution face against its pooled
copy and rejects repeated panoramas. It compares neighboring edges and
the encoder prediction with 64 candidates. Selection uses the encoder's
validation map. `matches.json` reports each held-out city's ranks.

## Verify performance

Use a fresh directory per trial set. The collector records the simulator tab,
a screenshot and numeric events in the order sent to the learner. It fixes the
initial clock, simulates weather and varies demand independently of the map.
It waits for model inference between assignments, so the results measure
forecast quality. They do not establish real-time throughput.

```sh
CITIES=Seattle,Chicago,Tokyo SEEDS=83 PAIRS=16 node scripts/collect_panorama.cjs "$out/trials"
node scripts/evaluate_panorama.mjs "$out/trials" > "$out/report.json"
```

The pair goal is a minimum. Replay checks the browser's last 40 lessons
before pooling all paired trips and refuses mixed checkpoint digests or
extrapolation rules. Traces without an extrapolation field use the original
unbounded calculation.
Compare `hiddenResidual` and `visionResidual` to isolate the camera's effect.
The report also includes absolute predictions, raw offer facts, original
quotes and the planner adjusted by its prior mean error at assignment.

### Local pilot

After 60 epochs on 192 views from Chicago, Tokyo and Paris, the model ranked
the hidden face among 64 candidates in Seattle. Across 384 masked queries
from 64 unseen panoramas, top-one retrieval went from 1.82% to 4.95% and
top-five from 8.59% to 21.61%. Five random guesses have a 7.81% chance
when sampled without replacement. These are retrieval scores, not delivery
success rates.

| Mean absolute ETA error | Paired trips | Without vision | With vision |
| --- | ---: | ---: | ---: |
| Chicago | 16 | 30.89 s | 29.73 s |
| Seattle | 16 | 14.87 s | 15.37 s |
| Tokyo | 16 | 14.93 s | 13.97 s |
| Overall | 48 | 20.23 s | 19.69 s |

The adjusted planner averaged 22.67 seconds on the same trips. The camera
helped on 24 trips, hurt on 23 and tied once. The run captured 63 views,
skipped one busy request and had zero capture failures. One seed per city
and the regression in Seattle leave the benefit uncertain.

### Four-heading experiment

The 20-city model was selected by top-five retrieval on Miami (77.86%).
Each evaluation used 384 queries and 64 candidates per bearing. Munich was
held back until selection. Seattle and Vancouver were previous benchmarks.

| City | Eight cities, top one | Four headings, top one | Eight cities, top five | Four headings, top five |
| --- | ---: | ---: | ---: | ---: |
| Munich | 10.16% | 26.82% | 29.17% | 53.13% |
| Seattle | 17.19% | 35.94% | 48.44% | 70.31% |
| Vancouver | 16.41% | 38.80% | 48.44% | 70.05% |

For the flight comparison, replay used the same camera inputs, MiniMac
features and delivery order for every checkpoint. The 20 Munich deliveries
that motivated the extrapolation fix were excluded. On 20 new deliveries
per city (seed 139), mean absolute ETA error was 7.95 seconds without vision,
7.55 with the eight-city model and 7.66 with the four-heading model. All
three used the same bounded calculation. Vision with four headings improved
31 estimates, worsened 24 and tied five compared with the control. This small
sample does not establish which encoder forecasts best across other missions.

[Documentation](../README.md)
