import json
import subprocess
from pathlib import Path

import torch

from scripts.train_audio_input import mixed
from src.speech.command_encoder import AudioInput, export, prototypes, sample_frames, spectrum


def test_speech_maps_to_same_moe_space_and_mask_is_bounded() -> None:
    torch.manual_seed(77)
    wave = torch.randn(16000) * 0.01
    mixture, noise = mixed(wave, 5.0, torch.Generator().manual_seed(51))
    assert torch.allclose(mixture, wave + noise)
    assert abs(float(20 * torch.log10(wave.norm() / noise.norm())) - 5) < 0.01
    power = spectrum(mixture)
    net = AudioInput().eval()
    z, gain = net(power[sample_frames(power)][None])
    assert z.shape == (1, 896) and abs(float(z.detach().norm()) - 1) < 1e-5
    assert gain.shape == (1, 128, 64) and ((gain > 0) & (gain < 1)).all()
    keys = prototypes(torch.randn(11, 896))
    assert torch.allclose(keys.norm(dim=-1), torch.ones(11))


def test_browser_matches_export_including_fft_and_shared_keys(tmp_path: Path) -> None:
    torch.manual_seed(78)
    root = Path(__file__).parents[2]
    identity = json.loads(
        subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                """
        import {manifestHash} from './scripts/minimac_web.js';
        import {INTENTS} from './scripts/audio_intents.js';
        console.log(JSON.stringify({manifestHash,intents:INTENTS}));
    """,
            ],
            cwd=root,
        )
    )
    net = AudioInput().eval()
    wave = torch.randn(13544).clamp(-3, 3) * 0.12
    power = spectrum(wave)
    z, _ = net(power[sample_frames(power)][None])
    states = torch.randn(11, 896)
    (tmp_path / "keys").write_bytes(states.numpy().tobytes())
    (tmp_path / "wave").write_bytes(wave.numpy().tobytes())
    export(net, identity, tmp_path / "input.bin")
    actual = json.loads(
        subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                """
        import {audioInput} from './scripts/audio_encoder.js';
        import {readFileSync} from 'node:fs';
        import assert from 'node:assert/strict';
        const load=file=>Uint8Array.from(readFileSync(process.argv[1]+'/'+file)).buffer;
        const keys=new Float32Array(load("keys"));
        const states=Array.from({length:11},(_,i)=>keys.slice(896*i,896*(i+1)));
        const bytes=load("input.bin");
        const encode=audioInput(bytes,states);
        assert.equal(encode(new Float32Array(16000)),null);
        assert.equal(encode(new Float32Array(80001)),null);
        assert.equal(encode(new Float32Array(16000).fill(NaN)),null);
        assert.throws(()=>audioInput(bytes.slice(0,-4),states));
        assert.throws(()=>audioInput(bytes,states.slice(1)));
        const result=encode(new Float32Array(load("wave")));
        console.log(JSON.stringify({latent:Array.from(result.latent),p:result.probability}));
    """,
                tmp_path,
            ],
            cwd=root,
        )
    )
    assert torch.allclose(torch.tensor(actual["latent"]), z[0], atol=1e-5)
    assert (
        abs(actual["p"] - float((20 * z.detach() @ prototypes(states).T).softmax(-1).max())) < 1e-5
    )
