# MiniMac-13 MoE-Jepa

The simulator pairs MiniMac's browser MoE with a small, locally trained 360°
camera encoder. The model predicts how much to add to a route's duration and
energy quote. Diagnostics shows the estimate for each active job and recent
mean absolute errors on matched trips. Dispatch and flight remain under the
route planner's control. Camera classification and collision checks are separate.

## Train on local scenes

Use the [simulator prerequisites](../README.md), Python with PyTorch and NumPy,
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
3. On each eligible drone assignment, a control gets MiniMac's 896 hidden
   features. A second readout gets the same features plus 96 visual values.
   Both predict corrections to the same quote, with a floor of zero on final
   duration and energy. The first eligible delivery supplies a lesson.
   Subsequent deliveries score predictions before teaching either readout.
4. The browser learns the regression weights online. The MoE core and vision
   encoder stay fixed during flight. A new visual checkpoint invalidates both
   matched readouts together, preserving unrelated learning. Busy, late or
   failed captures and reassigned jobs cannot teach just one of the pair.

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
before pooling all paired trips and refuses mixed checkpoint digests.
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
