# Fine-tune a task on your own machine

Use this workflow to give RotorMind a small, closed set of labels for a
workflow you define. The adapter learns a low-rank residual on the 896-value
MoE state. It scores the result against the states for the label names. Rank
8 trains 14,336 weights. The underlying checkpoint stays unchanged. The
adapter prints predictions only and has no connection to dispatch.

Use Python 3.11+, PyTorch, Node 22+ and the original, validated Q8 package
in `checkpoints/minimac-web/`. That package is a local prerequisite and
is excluded from Git. The [installation guide](../getting-started.md) covers
the source environment.

## Prepare examples

Provide a UTF-8 JSON object per line. Each row needs an `input`, `target`
and `split`. Inputs may be text up to 256 characters and 128 tokens, or a
finite nonzero vector of 896 numbers from the same model. Use descriptive
label names up to 120 characters. Include every label in each of `train`,
`validation` and `test`. Separate speakers, routes, sessions and phrase
families where possible. Repeated inputs across splits invalidate the score.

This miniature dataset exercises the workflow. It is too small to estimate
generalization. Run from the repository root.

```sh
work=$(mktemp -d)
cat > "$work/task.jsonl" <<'JSON'
{"input":"D1 recharge","target":"charge","split":"train"}
{"input":"D1 inspect","target":"inspect","split":"train"}
{"input":"D2 go to the charger","target":"charge","split":"validation"}
{"input":"D2 check the package","target":"inspect","split":"validation"}
{"input":"D3 battery low","target":"charge","split":"test"}
{"input":"D3 examine the parcel","target":"inspect","split":"test"}
JSON
python -m scripts.task_adapter train "$work/task.jsonl" "$work/adapter" --rank 8 --epochs 40
echo '{"input":"D4 needs power"}' > "$work/query.jsonl"
python -m scripts.task_adapter predict "$work/query.jsonl" "$work/adapter" --edge
```

`--model PATH` selects a directory containing the same verified package.
`--edge` reuses expert slots at the cost of additional reads. A different
core requires an updated trusted manifest and fresh training.

## Evaluate before using a prediction

The validation loss selects the epoch. `task.json` records the initial
and selected test accuracy, confusion matrix in label order, rank, core
digest and weight digest. `task.pt` contains the local adapter. Use a new
output folder per training run and only load trusted files. A score is a
relative softmax value among the supplied labels. Include an unknown class
and validate a rejection threshold before using outputs in another system.

In a local smoke test, three labels and the same phrase templates with new
drone identifiers yielded 10/24 before fitting and 24/24 afterward. The
split had 60 training and 12 validation rows. A different command vocabulary
or speaker requires its own test.

For changes to the underlying experts, see the
[training and growth experiments](../../README.md#training-and-growth).

[Documentation](../README.md)
