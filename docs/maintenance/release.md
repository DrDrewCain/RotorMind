# RotorMind release checklist

RotorMind v1 is in development. Its Python package version is
`1.0.0.dev0`. A review branch does not publish a release or any model weights.

1. Review the release diff and [changelog](../../CHANGELOG.md). Confirm the
   package version in `pyproject.toml`. Keep the existing checkpoint format
   identifiers unless the loaders change with them.
2. Follow the [contributor checks](../../CONTRIBUTING.md) on a clean checkout.
   Build a wheel with `python -m pip wheel --no-deps .` and check that the
   model, speech and world modules are included.
3. Exercise the planner with no weights, then test the pinned Q8 export in
   regular and edge modes. Verify a muted microphone never starts capture.
4. Reproduce the [evaluation](../evaluation/flight-evaluation.md) and record denominators,
   limitations and any regressions in the [model card](../../MODEL_CARD.md).
5. Check the staged files for private recordings, secrets, checkpoints,
   build output and restricted data. Keep the code license and data notices.
6. Submit changes through a pull request in
   [RotorMind](https://github.com/DrDrewCain/RotorMind). Publish tags and
   separately licensed artifacts only after a release decision. Document
   required assets explicitly and verify links before announcing a release.

[Documentation](../README.md)
