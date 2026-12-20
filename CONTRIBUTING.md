# Contributing to RotorMind

Start from a feature branch. Keep each pull request focused on a change that
can be tested locally. Report reproducible bugs in
[Issues](https://github.com/DrDrewCain/RotorMind/issues). For a vulnerability,
follow the [private reporting policy](.github/SECURITY.md).

## Set up a checkout

Use Python 3.11 or later and Node 22 or later. Python 3.12 is the main test
environment. Run the commands below from the checkout.

```sh
git clone https://github.com/DrDrewCain/RotorMind.git
cd RotorMind
git switch -c feature/your-change
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
pre-commit validate-config
```

For simulator assets and optional model files, read
[Getting started](docs/getting-started.md). A source checkout is sufficient
for these focused tests after installing dependencies.

```sh
python -m pytest -q tests/unit/test_world_lab_guards.py tests/unit/test_task_adapter.py tests/unit/test_legacy_example.py
node --test tests/unit/spoken_command.test.mjs tests/unit/flight_forecast.test.mjs
python -m mypy --follow-imports=silent scripts/task_adapter.py scripts/world_lab.py
```

Use `pre-commit install` to enable local hooks. Run `git diff --check` and
the unit tests for the modules you change. Some suites need a local model,
Apple Silicon or generated scene assets. With the Q8 package available,
`MINIMAC_MODEL=1 node --test tests/unit/minimac_worker.test.mjs` checks
actual inference.

## Licensing

Review the [project license](LICENSE) before contributing. Only submit work
you have the right to share under those terms. Identify third-party files
and keep their licenses and attribution intact.

## Review checklist

- Explain what changed, how to reproduce it and what remains untested.
  For performance claims include the baseline, sample count, split,
  hardware and measurement boundary. Compare on identical inputs.
- Keep held-out examples out of training and checkpoint selection.
  Separate simulated telemetry, generated voices and real observations.
- Preserve the planner boundary and user confirmation for voice commands.
  Test cancelled requests and input failures as well as successful ones.
- Keep checkpoints, private data, recordings, local configs, dependencies
  and generated assets out of Git. Verify data sources and retain notices.
- Use an imperative commit subject under 72 characters. Open a review
  branch against `main`. Preserve individual commits on merge.
