"""Package a jointly trained ToroMind checkpoint, core and voice, for the browser."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor

from scripts.export_minimac_web import floats, quantize
from scripts.moe_package import FORMAT, LAYERS, capacity, verify_package

ROOT = Path(__file__).resolve().parents[1]
SHARED = ("dot.wasm", "bpe.json")
COMMANDS = ("No command", "Stop", "Resume", "Fly home", "Survey",
            *(f"Find the {colour} parcel" for colour in ("red", "blue", "green", "yellow", "purple", "orange")),
            "Go to the parcel", "Deliver it", "Why did you do that", "What are you doing")
KIND_GAIN = 10
WIDTH = 896
SOUND_LAYERS = ((128, 128), (128, 192), (192, 256), (256, 384))
VOICE_SIZE = (sum(outs * ins * 5 + 3 * outs for ins, outs in SOUND_LAYERS) + (384 + 1 + 2 + 7) * WIDTH
              + len(COMMANDS) * (WIDTH + 1))
Weights = dict[str, Tensor]


def pack_core(core: Weights, counts: list[int], checkpoint: str, shared: Path, output: Path) -> str:
    state = dict(core)
    parameters = sum(value.numel() for value in state.values())
    if parameters != capacity(counts)["total"]:
        raise ValueError("Unexpected model size")
    files: dict[str, str] = {}

    def save(name: str, data: bytes) -> None:
        (output / name).write_bytes(data)
        files[name] = hashlib.sha256(data).hexdigest()

    def take(key: str) -> Tensor:
        return state.pop(key).float()

    known = json.loads((shared / "manifest.json").read_bytes())["files"]
    for name in SHARED:
        data = (shared / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != known[name]:
            raise ValueError(f"{name} differs from its manifest")
        save(name, data)
    save("vocab.bin", floats(take("norm.weight")) + quantize(take("token_embedding.weight")))
    for i in range(LAYERS):
        at = f"layers.{i}."
        plain = b"".join(floats(take(f"{at}{key}.weight")) for key in ("attention_norm", "ffn_norm", "feed_forward.router"))
        save(f"layer-{i}.bin", plain + b"".join(quantize(take(f"{at}attention.{key}_proj.weight")) for key in "qkvo"))
        for j in range(counts[i]):
            save(f"expert-{i}-{j}.bin", b"".join(quantize(take(f"{at}feed_forward.experts.{j}.w{k}.weight")) for k in (1, 3, 2)))
    if state:
        raise ValueError(f"Unused parameters {list(state)}")
    manifest = json.dumps(dict(format=FORMAT, parameters=parameters, checkpoint=checkpoint, experts=counts, files=files),
                          separators=(",", ":")).encode()
    (output / "manifest.json").write_bytes(manifest)
    pin = hashlib.sha256(manifest).hexdigest()
    verify_package(manifest, pin)
    return pin


def perceive(senses: Weights, name: str, x: Tensor) -> Tensor:
    hidden = torch.nn.functional.gelu(x @ senses[f"inp.{name}.0.weight"].T + senses[f"inp.{name}.0.bias"])
    out = hidden @ senses[f"inp.{name}.2.weight"].T + senses[f"inp.{name}.2.bias"]
    normal = torch.nn.functional.layer_norm(out, out.shape[-1:], senses[f"inp.{name}.3.weight"], senses[f"inp.{name}.3.bias"])
    return (normal + senses[f"kind.{name}"] * KIND_GAIN) * senses["scale"]


def voice_weights(senses: Weights, tags: Tensor) -> bytes:
    if tags.shape != (6, 16) or not bool(((tags >= 0) & (tags <= 1)).all()):
        raise ValueError("Expected six tags of sixteen readings from 0 to 1")
    s = {key: value.float() for key, value in senses.items() if value.is_floating_point()}
    parts: list[Tensor] = []
    for i in range(4):
        parts += [s[f"inp.speech.net.{3 * i + k}.{kind}"] for k in (0, 1) for kind in ("weight", "bias")]
    parts += [s["inp.speech.out.0.weight"], s["inp.speech.out.0.bias"], s["inp.speech.out.1.weight"] * s["scale"],
              (s["inp.speech.out.1.bias"] + s["kind.speech"] * KIND_GAIN) * s["scale"],
              perceive(s, "marker", 2 * tags.float() - 1), s["ask.speech"]]
    gain = s["even.weight"] / (s["even.running_var"] + 1e-5).sqrt()
    read = s["out.speech.weight"]
    parts += [read * gain, s["out.speech.bias"] + read @ (s["even.bias"] - s["even.running_mean"] * gain)]
    if sum(part.numel() for part in parts) != VOICE_SIZE:
        raise ValueError("Unexpected voice size")
    return b"".join(floats(part) for part in parts)


def pack_voice(weights: bytes, pin: str, level: float) -> bytes:
    header = json.dumps(dict(format="core-voice-v1", manifest=pin, commands=COMMANDS, threshold=level), separators=(",", ":"))
    text = header.ljust((len(header) + 3) // 4 * 4).encode("ascii")
    return len(text).to_bytes(4, "little") + text + weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tags", type=Path, required=True, help="JSON list of six parcel tags, sixteen readings from 0 to 1 each, as the voice was taught beside")
    parser.add_argument("--level", type=float, required=True, help="How sure the voice must be before it answers, from 0 to 1")
    parser.add_argument("--shared", type=Path, default=ROOT / "checkpoints/minimac-web")
    args = parser.parse_args()
    if not 0 < args.level < 1:
        parser.error("The level lies between 0 and 1")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Export into a new folder to preserve the previous model")
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = voice_weights(saved["senses"], torch.tensor(json.loads(args.tags.read_text())))
    args.output.mkdir(exist_ok=True, parents=True)
    pin = pack_core(saved["core"], list(saved["config"]["expert_counts"]), digest, args.shared, args.output)
    (args.output / "voice.bin").write_bytes(pack_voice(weights, pin, args.level))
    print("Manifest", pin)


if __name__ == "__main__":
    main()
