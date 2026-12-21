# Replay recorded robot sensors

This check uses two UCI recordings. It tests small online predictors on
real sensor measurements independently of the simulated flight controller.

Prepare `scitos.zip`, `assembly.zip` and the initial sonar `readout.json`
in `data/robots-10/`. The [robot lab](../../ROBOT_LAB.md) includes the data
sources and readout extraction instructions. The [loader](../../scripts/robot_data.py)
checks archive digests before reading rows.

Run from the repository root with a fresh output directory.

```sh
out=$(mktemp -d)
python -m scripts.sensor_audit --data data/robots-10 --output "$out"
python -m scripts.sensor_audit --data data/robots-10 --verify "$out/sonar.json"
python -m scripts.sensor_audit --data data/robots-10 --verify "$out/wrench.json"
```

## Interpret the results

The loader reserves an initial chronological segment for warm-up and keeps
assembly episodes intact. Each subsequent prediction is scored before the
update. Inspect `summary.json` and compare the adaptive predictor against
both the frozen readout and holding the last measurement where applicable.

| Recording | Warm-up | Evaluation | What to measure |
| --- | ---: | ---: | --- |
| Wall-following sonar | 1,364 | 4,092 | Navigation class accuracy and next-reading error |
| Assembly force and torque | 930 | 2,835 | Next-reading error within episodes |

An episode boundary has no next-reading target. The denominator for forecast
error can therefore be smaller than the number of evaluation frames. A
successful replay verifies the logged predictions and updates. It does
not establish performance on a drone or demonstrate a hardware safety margin.

[Audit implementation](../../scripts/sensor_audit.py) · [Documentation](../README.md)
