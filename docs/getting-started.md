# Run RotorMind v1 locally

The lab runs from a source checkout. Python 3.12 is recommended. Use a browser
with WebGL and Node 22+ for the JavaScript tests and offline model tools.

```sh
git clone https://github.com/DrDrewCain/RotorMind.git
cd RotorMind
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For just the simulator host, Python and NumPy suffice. The full installation
adds PyTorch and the training modules. The Python wheel contains the `src`
packages. Simulator scripts and map assets run from the checkout.

## Prepare the scene

1. Place Three.js 0.169.0 at `data/robots-10/three.module.min.js`.
   The host verifies its digest. Use `--three PATH` for an alternate location.
2. Build the local scene assets using the [Blender guide](../assets/MODELS.md).
3. Start the lab with simulated weather.

```sh
python -m scripts.world_lab --port 7476 --no-live-weather
```

Open [Flight](http://127.0.0.1:7476/?place=New%20York&weather=sim).
Type a task such as “Find the red parcel”. The planner can run without
learned checkpoints. Flight Record and Diagnostics show the simulator state.
Stop the local process with Ctrl+C.

## Add local models

- The browser expects `checkpoints/minimac-web/manifest.json` and the
  matching verified shards. If you already have the original sparse
  checkpoint and tokenizer, see `scripts/export_minimac_web.py` for the
  pinned exporter. Git includes neither the checkpoint nor its export.
- With that package present, open
  [edge mode](http://127.0.0.1:7476/?model=on&edge=1&weather=sim).
  This streams experts from the local host. `?model=off` runs only the planner.
- Optional `vision.bin`, `flight.bin` and `audio.bin` live in
  `checkpoints/minimac-13-moe-jepa/`. Restart after replacing weights.
  Follow [camera](evaluation/panorama.md), [flight](evaluation/flight-evaluation.md) and
  [audio](guides/edge-voice.md) instructions to train each component.
- Voice starts off. The per-tab switch is in Diagnostics when a compatible
  audio checkpoint, model and browser are available. Use `--no-voice` to
  disable the feature for the entire host.

For self-hosted tuning see [task adapters](guides/fine-tuning.md). For the original
dense text training pipeline see [training and growth](../README.md#training-and-growth).

## Troubleshooting

| Symptom | Check |
| --- | --- |
| The host stops before opening the page | Read the missing-file or checksum error. Verify the exact Three.js build and the Blender manifest. |
| The fleet is flying but no predictions appear | Check the local Q8 manifest and shards, then open Diagnostics with the model enabled. |
| The microphone control is missing | Check the audio weights and host flags, then review [voice controls](guides/edge-voice.md). |
| Lessons stay at zero | Check [delivery outcomes and browser storage](guides/live-learning.md). |

[Documentation](README.md)
