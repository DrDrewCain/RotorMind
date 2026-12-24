import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from scripts import export_one_model
from scripts.export_one_model import COMMANDS, pack_voice, voice_weights

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 896
MANIFEST = "06ca99e4da0c4bda9308257d19ddfb2f299240a8f3373df3948575e06e5f5357"


class Sound(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for ins, outs in ((128, 128), (128, 192), (192, 256), (256, 384)):
            layers += [nn.Conv1d(ins, outs, 5, 2, 2), nn.GroupNorm(8, outs), nn.GELU()]
        self.net = nn.Sequential(*layers)
        self.out = nn.Sequential(nn.Linear(384, WIDTH), nn.LayerNorm(WIDTH))

    def forward(self, power: torch.Tensor) -> torch.Tensor:
        share = power / power.amax((1, 2), keepdim=True).clamp_min(1e-10)
        level = (1 + share.clamp_min(1e-6).log10() / 6).clamp(0, 1)
        joined = torch.cat([level, level - level.mean(1, keepdim=True)], -1) * 2
        tokens: torch.Tensor = self.out(self.net(joined.transpose(1, 2)).transpose(1, 2))
        return tokens


def senses(sound: Sound, marker: nn.Sequential, even: nn.BatchNorm1d, read: nn.Linear) -> dict[str, torch.Tensor]:
    parts = {"inp.speech.": sound, "inp.marker.": marker, "even.": even, "out.speech.": read}
    found = {head + key: value for head, part in parts.items() for key, value in part.state_dict().items()}
    return {**found, "kind.speech": torch.randn(WIDTH) * .02, "kind.marker": torch.randn(WIDTH) * .02,
            "scale": torch.tensor(.03), "ask.speech": torch.randn(1, WIDTH) * .02}


def test_the_page_hears_what_the_trained_network_hears(tmp_path: Path) -> None:
    torch.manual_seed(3)
    sound, even, read = Sound().eval(), nn.BatchNorm1d(WIDTH), nn.Linear(WIDTH, 15)
    marker = nn.Sequential(nn.Linear(16, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH))
    with torch.no_grad():
        even(torch.randn(64, WIDTH) * 2 + 1)
        read.weight.mul_(20)
    even.eval()
    weights, tags, power = senses(sound, marker, even, read), torch.rand(6, 16), torch.rand(1, 128, 64) ** 4
    with torch.no_grad():
        tokens = torch.cat([(sound(power)[0] + weights["kind.speech"] * 10) * .03,
                            (marker(2 * tags - 1) + weights["kind.marker"] * 10) * .03, weights["ask.speech"]])
        odds = read(even((tokens[:8].mean(0) + tokens[-1])[None])).softmax(-1)[0]
    (tmp_path / "voice.bin").write_bytes(pack_voice(voice_weights(weights, tags), MANIFEST, .01))
    (tmp_path / "frames.json").write_text(json.dumps(power[0].tolist()))
    program = """
    import {readFileSync} from 'node:fs';
    import {coreVoice} from './scripts/core_voice.js';
    const file=readFileSync(process.argv[1]+'/voice.bin');
    const voice=coreVoice(file.buffer.slice(file.byteOffset,file.byteOffset+file.byteLength));
    const tokens=voice.tokens(JSON.parse(readFileSync(process.argv[1]+'/frames.json')).map(row=>Float32Array.from(row)));
    console.log(JSON.stringify({tokens:tokens.map(row=>[...row]),heard:voice.command(tokens)}));
    """
    ran = subprocess.run(["node", "--input-type=module", "-e", program, str(tmp_path)], cwd=ROOT, capture_output=True, text=True, check=True)
    page = json.loads(ran.stdout)
    assert torch.allclose(torch.tensor(page["tokens"]), tokens, atol=2e-5)
    assert page["heard"]["probability"] == pytest.approx(odds.max().item(), abs=1e-3)
    best = int(odds.argmax())
    assert page["heard"]["command"] == (COMMANDS[best] if best else None)


def test_tags_outside_their_range_are_refused() -> None:
    with pytest.raises(ValueError, match="six tags"):
        voice_weights({}, torch.full((6, 16), 2.))


def taught() -> dict[str, torch.Tensor]:
    marker = nn.Sequential(nn.Linear(16, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.LayerNorm(WIDTH))
    return senses(Sound(), marker, nn.BatchNorm1d(WIDTH), nn.Linear(WIDTH, 15))


def test_a_voice_of_another_size_is_refused_while_packing() -> None:
    with pytest.raises(ValueError, match="voice size"):
        voice_weights({**taught(), "ask.speech": torch.zeros(2, WIDTH)}, torch.zeros(6, 16))


@pytest.mark.parametrize(("tags", "missing"), [([[2.] * 16] * 6, ""), ([[.5] * 16] * 6, "even.weight")])
def test_nothing_is_written_when_the_voice_cannot_be_packed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tags: list[list[float]], missing: str) -> None:
    weights = {key: value for key, value in taught().items() if key != missing}
    torch.save({"core": {}, "config": {"expert_counts": [1]}, "senses": weights}, tmp_path / "model.pt")
    (tmp_path / "tags.json").write_text(json.dumps(tags))
    packed: list[str] = []

    def pack(*_: object) -> str:
        packed.append(MANIFEST)
        return MANIFEST

    monkeypatch.setattr(export_one_model, "pack_core", pack)
    monkeypatch.setattr(sys, "argv", ["export", str(tmp_path / "model.pt"), str(tmp_path / "out"), "--tags", str(tmp_path / "tags.json"), "--level", ".9"])
    with pytest.raises((ValueError, KeyError)):
        export_one_model.main()
    assert not packed
    assert not (tmp_path / "out").exists()
