# RotorMind v1 architecture

## Inference in the simulator

The planner computes feasible routes and dispatches each job. The local Q8
worker encodes facts known at assignment. Each transformer layer sends
each token to one expert. Edge mode reuses the largest layer's seven slots.
An 896-value final state describes the assignment. The browser's optional
[panorama input](evaluation/panorama.md) contributes six 16-value views.

Matched regressions compare route estimates with and without the visual
input. Each eligible outcome is scored before it can teach the next trip.
The [motion readout](evaluation/flight-evaluation.md) also predicts displacement and
motion class from current telemetry. None of these predictors sends flight
commands to physical devices.

The [optional audio encoder](guides/edge-voice.md) compares a short recording with
command states in the shared representation. The user confirms the resulting
draft. A [task adapter](guides/fine-tuning.md) can learn a separate classification
task from local examples without changing the underlying checkpoint.

## Follow one delivery

1. The [order streams](reference/city-demand.md) generate a request.
   The planner prices eligible vehicles using the [route](reference/drone-paths.md)
   and [battery](reference/energy-model.md) models.
2. The worker receives the information available when the trip was offered.
   The planner can continue while the prediction is pending.
3. On completion the [live learner](guides/live-learning.md) compares the saved
   forecast with elapsed time and energy used. An eligible outcome can then
   update the browser readouts.
4. For a repeatable comparison, check the [evaluation protocol](evaluation/flight-evaluation.md).
   A completed delivery measures the controller. Forecast error measures the predictor.

## Which parameters change?

| Operation | Updated state |
| --- | --- |
| Running a city with the browser model | Local readouts for eligible trips |
| Fine-tuning a classification task | A separate task adapter |
| Training a motion, visual or audio component | The corresponding component checkpoint |
| [Sparse training](../README.md#routed-experts-that-must-earn-their-parameters) | Model weights and, for accepted growth trials, expert count |

The original dense network and continual-learning modules have a separate
[historical architecture](archive/text/architecture.md). See the
[model card](../MODEL_CARD.md) for the current checkpoint.

[Documentation](README.md)
