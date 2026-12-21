"""Local simulator and sensor streams. Keep targets separate from model inputs."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np
import torch
from torch import Tensor

from src.continual.camera_readout import features as camera_features, pixels, reference
from src.continual.robot_vision import FRAME_BYTES
from src.speech.audio import from_pcm
from src.speech.command_encoder import sample_frames, spectrum
from .flight_orders import facts
from .seam_transfer import seam_features
from .panorama_plane import plane_scores
from .match_detail import read_pair, rim_features
from .panorama_match import backbone, features, edges
from .world_intent import vectorize
from .train_audio_input import mixed
from .train_camera import validate_split
from .world_inputs import TRAIN, REGRESSION, CHALLENGE

Batch = dict[str, Tensor]
SNR = (-5, 0, 5, 10, 15)


def worlds(first: int, n: int) -> tuple[Tensor, Batch, int]:
    payload = json.loads(
        subprocess.check_output(
            ["node", str(Path(__file__).with_name("world_feed.mjs")), str(first), str(n)],
            timeout=90,
            start_new_session=True,
        )
    )
    trials = payload["worlds"]
    if [item["seed"] for item in trials] != list(range(first, first + n)):
        raise ValueError("Incomplete or repeated simulator seeds")
    good = [r for r in trials if r["eligible"] and 0 <= r["selected"] < len(r["bids"])]
    if not good:
        raise ValueError("No eligible trips")
    quotes = [r["quote"] for r in good]
    bids = torch.zeros(len(good), 4, 4)
    mask = torch.zeros(len(good), 4, dtype=torch.bool)
    for i, r in enumerate(good):
        k = len(r["bids"])
        bids[i, :k] = torch.tensor(r["bids"])
        mask[i, :k] = True
    return (
        torch.tensor(payload["cells"]).float().view(6, 6, 6, 3),
        dict(
            bids=bids,
            feasible=mask,
            choice=torch.tensor([r["selected"] for r in good]),
            facts=torch.tensor([facts(*q) for q in quotes]),
            quote=torch.tensor(quotes)[:, :2],
            outcome=torch.tensor([r["result"] for r in good]),
        ),
        n - len(good),
    )


def markers(templates: Tensor, n: int, gen: torch.Generator) -> Batch:
    """Generate RGB marker crops with position jitter, exposure shifts and corrupted checks."""
    # The six display slots are anonymous. Only the scoring path uses the permutation.
    slots = torch.rand(n, 6, generator=gen).argsort(1)
    clean = templates[slots.flatten()].clone()
    bad = clean.clone()
    k = torch.randint(16, (6 * n,), generator=gen)
    row = torch.arange(6 * n)
    bad[row, 1 + k // 4, 1 + k % 4] = 260 - bad[row, 1 + k // 4, 1 + k % 4]
    targets = torch.cat((clean, bad))
    rgb = targets.repeat_interleave(5, 1).repeat_interleave(5, 2)
    # Centre measurement with up to a pixel of localization error.
    offset = torch.randint(-1, 2, (len(rgb), 2), generator=gen)
    y = torch.arange(6)[None, :] * 5 + 2 + offset[:, 0:1]
    x = torch.arange(6)[None, :] * 5 + 2 + offset[:, 1:2]
    samples = rgb[torch.arange(len(rgb))[:, None, None], y[:, :, None], x[:, None, :]]
    noise = torch.rand(samples.shape, generator=gen) * 2 - 1
    exposure = 0.75 + 0.5 * torch.rand(len(rgb), 1, 1, 1, generator=gen)
    pixels = (samples * exposure + noise * torch.rand(len(rgb), 1, 1, 1, generator=gen) * 66).clamp(0, 255)
    # Both halves of the tag must be complementary, including on the negative examples.
    cells = pixels[:, 1:5, 1:5].mean(-1).flatten(1) / 255
    bits = cells > 0.5
    ok = (bits[:, :8] != bits[:, 8:]).all(1)
    return dict(marker=cells[: 6 * n], slots=slots, integrity=ok)


def multiscale(rgb: Tensor, face: int) -> Tensor:
    """Compare bordering pixels at three scales, independently for every query."""
    query, bank = edges(rgb.float(), face)
    costs = []
    for width in (2, 4, 8):
        a, b = (t.reshape(64, 4, -1, width, 3).mean(3) for t in (query, bank))
        costs.append(((a[:, None] - b[None]) / 6).square().log1p().mean((2, 3, 4)))
    return torch.stack(costs).mean(0)


class Inputs:
    refine = False
    seam = False
    plane = True
    capture_audio = False
    lexicon: Tensor | None = None

    def __init__(self, root: Path, frames: Path):
        self.root, self.frames = root, frames
        self.text = torch.load(root / "world-language.pt", map_location="cpu", weights_only=True)
        manifest = sha256((root / "core/manifest.json").read_bytes()).hexdigest()
        self.core = json.loads((root / "core/manifest.json").read_bytes())
        self.identity = json.loads((root / "states.json").read_bytes())
        info = json.loads((root / "audio1/scores.json").read_bytes())
        if (
            self.text["manifest"] != manifest
            or self.identity["manifestHash"] != manifest
            or info["manifest"] != manifest
            or info["intents"] != self.identity["intents"]
            or self.text["corpus"] != sha256(json.dumps((TRAIN, REGRESSION, CHALLENGE)).encode()).hexdigest()
        ):
            raise ValueError("Mismatched text, audio or core identity")
        rows = json.loads((root / "commands/index.json").read_bytes())
        speakers: dict[str, str] = {}
        self.audio: dict[str, list] = defaultdict(list)
        for r in rows:
            if speakers.setdefault(r["speaker"], r["split"]) != r["split"]:
                raise ValueError("Speaker in two splits")
            self.audio[r["split"]].append(r)
        if len({r["sha256"] for r in rows}) != len(rows):
            raise ValueError("Duplicate audio")
        cases = json.loads((frames / "manifest.json").read_bytes())
        validate_split(cases)
        self.images: dict[str, list[int]] = defaultdict(list)
        for r in cases:
            self.images[r["split"]].append(r["id"])
        matches = json.loads((root / "detail/matches.json").read_bytes())
        self.train_cities = matches["training"]
        self.test_cities = sorted(matches["cities"])
        if set(self.train_cities) & set(self.test_cities) or matches["validation"] in self.test_cities:
            raise ValueError("Overlapping cities")
        self.encoder, self.predictor = backbone(root / "encoder")
        self.maps: dict[str, Tensor] = {}

    def language(self, split: int) -> Batch:
        take = self.text["split"] == split
        batch = dict(
            text=self.text["states"][take], intent=self.text["target"][take], word_index=torch.where(take)[0]
        )
        if self.refine:
            if self.lexicon is None:
                self.lexicon = vectorize(
                    [s for groups in (TRAIN, REGRESSION, CHALLENGE) for group in groups for s in group]
                )
            batch["lexicon"] = self.lexicon[take]
        return batch

    def camera(self, ids: list[int], rng: np.random.Generator, *, augment: bool = False) -> Batch:
        inputs, targets = [], []
        if augment and not set(ids).issubset(self.images["train"]):
            raise ValueError("Only training images can receive material augmentation")
        for index in ids:
            data = (self.frames / f"{index:04}.bin").read_bytes()
            rgb, z = pixels(data[:FRAME_BYTES])
            if augment:
                # Synthetic material variation is applied before sensor noise, only on training frames.
                if rng.random() < 0.65:
                    mask = reference(data[FRAME_BYTES:]).reshape(z.shape) == 3
                    rgb[mask] = rng.uniform(0.18, 0.85, 3) * rgb[mask].mean(1, keepdims=True) * 1.6
                rgb = np.clip(
                    rgb * rng.uniform(0.24, 1.15)
                    + rng.normal(0, 0.03, rgb.shape)
                    + rng.normal(0, 0.035, (*z.shape, 1)),
                    0,
                    1,
                ).astype(np.float32)
                z[rng.random(z.shape) < 0.12] = 0
                if rng.random() < 0.18:
                    z.fill(0.0)
            else:
                rgb = np.clip(rgb * rng.uniform(0.45, 1.15) + rng.normal(0, 0.03, rgb.shape), 0, 1).astype(
                    np.float32
                )
                z[rng.random(z.shape) < 0.08] = 0
            inputs.append(camera_features(rgb, z))
            targets.append(reference(data[FRAME_BYTES:]))
        return dict(
            camera=torch.from_numpy(np.concatenate(inputs)),
            objects=torch.from_numpy(np.concatenate(targets)).long(),
        )

    def speech(self, rows: list, gen: torch.Generator, start: int = 0) -> Batch:
        inputs, targets, signals = [], [], []
        for i, row in enumerate(rows):
            key = row["sha256"]
            if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
                raise ValueError("Bad speech key")
            raw = (self.root / "commands" / (key + ".pcm")).read_bytes()
            if sha256(raw).hexdigest() != key:
                raise ValueError("Changed speech clip")
            signal, _ = mixed(torch.from_numpy(from_pcm(raw)), SNR[(start + i) % len(SNR)], gen)
            if self.capture_audio:
                signals.append(signal)
            power = spectrum(signal)
            inputs.append(power[sample_frames(power)])
            targets.append(row["label"])
        batch = dict(speech=torch.stack(inputs), command=torch.tensor(targets))
        if self.capture_audio:
            batch["wave"] = torch.nn.utils.rnn.pad_sequence(signals, batch_first=True)
            batch["samples"] = torch.tensor([len(x) for x in signals])
        return batch

    @torch.no_grad()
    def panorama(self, city: str, gen: torch.Generator, gain: float, sigma: float) -> Tensor:
        if city not in self.train_cities + self.test_cities or Path(city).name != city:
            raise ValueError("Unexpected city")
        if city not in self.maps:
            self.maps[city] = read_pair(self.root / "views" / (city + ".rgb"))
        raw = self.maps[city]
        rgb = (raw.float() * gain + torch.randn(raw.shape, generator=gen) * sigma).round().clamp(0, 255).byte()
        tiles = rgb.reshape(64, 6, 8, 8, 8, 8, 3).sum((3, 5))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "views.rgb"
            path.write_bytes(((tiles + 32) // 64).byte().numpy().tobytes())
            low = features(self.encoder, self.predictor, path)
        detail = torch.stack([rim_features(rgb, k) for k in range(6)])
        if self.refine:
            cost = torch.stack([multiscale(rgb, k) for k in range(6)])
            parts = [low, detail, cost[..., None]]
            if self.seam:
                parts.append(torch.stack([seam_features(rgb, k) for k in range(6)]))
                if self.plane:
                    parts.append(plane_scores(rgb)[..., None])
            return torch.cat(parts, -1)
        return torch.cat([low, detail], -1)

    def training(self, step: int, seed: int) -> tuple[Batch, dict]:
        # A unique simulation, a new noise field and sampled training-only sensor inputs per step.
        rng = random.Random(seed)
        gen = torch.Generator().manual_seed(seed)
        templates, batch, skipped = worlds(seed, 8)
        batch.update(self.camera(rng.sample(self.images["train"], 4), np.random.default_rng(seed), augment=True))
        batch.update(self.speech(rng.sample(self.audio["train"], 32), gen))
        batch.update(markers(templates, 8, gen))
        text = self.language(0)
        take = torch.randperm(len(text["intent"]), generator=gen)[:12]
        batch.update({key: value[take] for key, value in text.items()})
        city = self.train_cities[step % len(self.train_cities)]
        batch["panorama"] = self.panorama(city, gen, rng.uniform(0.65, 1.25), rng.uniform(2, 9))
        return batch, dict(city=city, seed=seed, excluded=skipped)


def remember(batch: Batch) -> Batch:
    """Carry a single observation forward. Only feedback can read memory_slots."""
    return {"memory": batch["marker"], "memory_slots": batch["slots"]}


def validation(src: Inputs) -> tuple[list[Batch], int]:
    """Fixed probes for repeated monitoring. Never pass these to the optimizer."""
    gen = torch.Generator().manual_seed(71)
    templates, fleet, excluded = worlds(82000000, 64)
    batches = [src.language(2), fleet]
    rng = random.Random(71)
    noise = np.random.default_rng(71)
    for split in ("maze", "yard"):
        batches.append(src.camera(rng.sample(src.images[split], 24), noise))
    clips = src.audio["test"].copy()
    rng.shuffle(clips)
    prior = remember(markers(templates, 8, gen))
    for i in range(0, len(clips), 64):
        b = src.speech(clips[i : i + 64], gen, i)
        b.update(markers(templates, 8, gen))
        b.update(prior)
        batches.append(b)
        prior = remember(b)
    for city in src.test_cities:
        batches.append(dict(panorama=src.panorama(city, gen, 0.85, 9.0)))
    return batches, excluded
