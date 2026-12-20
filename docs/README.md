# RotorMind v1 documentation

[Run the simulator](getting-started.md) · [How the pieces connect](architecture.md) · [Model card and results](../MODEL_CARD.md)

RotorMind is a local research simulator. The fleet can survey and deliver
with the planner alone. Add the model files to measure predictions, learn
from completed trips or try voice commands. Physical flight is unvalidated.

## Choose a task

| I want to… | Start here |
| --- | --- |
| Send a mission or change cities | [Flight controls](../README.md#the-simulator) · [Map layers](../CITIES.md) |
| Use or disable the microphone | [Voice commands and device switch](guides/edge-voice.md) |
| See what changes after a delivery | [Live learning and storage](guides/live-learning.md) |
| Train on my own labels | [Task adapters](guides/fine-tuning.md) |
| Understand parameter growth | [Routed experts and acceptance tests](../README.md#routed-experts-that-must-earn-their-parameters) |
| Reproduce a measurement | [Flight forecasts](evaluation/flight-evaluation.md) · [Panoramic vision](evaluation/panorama.md) · [Sensor replay](evaluation/sensor-replay.md) |

## Simulation reference

- [Order frequency by city](reference/city-demand.md) covers population estimates and express and standard demand.
- [Flight paths](reference/drone-paths.md) covers route costs, obstacles and clearance.
- [Battery and weather](reference/energy-model.md) records flight limits, charging, wind and calibration assumptions.
- [Blender assets](../assets/MODELS.md) explains how to build the local scene library.

## Development and research

[Contributing](../CONTRIBUTING.md) · [Security checks](maintenance/security.md) · [Release checklist](maintenance/release.md) · [License](../LICENSE)

Use the [research index](research/README.md) for experiment reports and
proposals. The [text model archive](archive/text/README.md) preserves the
earlier Python training work. For current scores and limitations, use the
[model card](../MODEL_CARD.md).
