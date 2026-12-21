# Check what the fleet learns

Start the [local lab](../getting-started.md) with a compatible Q8 package.
Open [New York in edge mode](http://127.0.0.1:7476/?place=New%20York&model=on&edge=1&weather=sim)
and let the automatic survey run. Keep the same browser profile, host and
port for the persistence check.

## Follow the counters

Open Diagnostics. For exact values the browser console exposes
`window.lab.model()`, `window.lab.live()` and `window.lab.vision()`.

| Signal | Meaning |
| --- | --- |
| Model state | Wait for `ready` before attributing forecasts to the MoE. |
| `offered` and `answered` | Jobs sent to the learner and predictions returned. An answer can arrive before the job finishes. |
| `lessons` and `saved` | Eligible updates applied and persisted. Wait for the save before reloading the same place. |
| Vision `frames` and `paired` | Views processed and outcomes scored by both predictors. Only paired outcomes support a direct comparison. |

The learner records a prediction before applying the outcome. A lesson
changes the small predictors stored in the browser. The Q8 files stay
unchanged. A lesson count alone says nothing about forecast quality.
Compare errors on the same completed trips, including a planner baseline.

## If a count stays at zero

- Verify that the place has pickup points and that the simulation is running.
  A survey or a parcel search by itself supplies no delivery outcome.
- Check the worker state and the `failed` and `unkept` fields. A blocked
  browser store can prevent a lesson from surviving reload.
- For paired camera results, check that the [visual checkpoint](../evaluation/panorama.md)
  is installed and that the host started with panorama support.

[Implementation](../../scripts/live_model.js) · [Earlier trip experiments](../research/reports/live-learning.md) · [Documentation](../README.md)
