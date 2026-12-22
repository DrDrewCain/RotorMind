"""Online simulator readouts with a shared MoE command space and local feedback."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.speech.command_encoder import AudioInput, TEMPERATURE, THRESHOLD, prototypes
from .match_detail import classifier
from .world_core import CoreTrainer
from .seam_transfer import balanced_logits
from .panorama_plane import refine_scores
from .command_transfer import CommandEncoder, fuse, variants
from .world_audio import AcousticEncoder, combine_audio
from .world_batches import Batch, Inputs

GOAL = 0.90
DOMAINS = ("camera", "marker", "panorama", "speech", "language", "assignment", "time", "energy", "action")
Counts = dict[str, tuple[int, int]]


def fingerprint(model: nn.Module) -> str:
    return state_digest(model.state_dict())


def state_digest(state: dict[str, Tensor]) -> str:
    h = sha256()
    for name, value in state.items():
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


class Spatial(nn.Sequential):
    """Residual context from 24x40 sampled RGB-D frames."""

    def __init__(self) -> None:
        output = nn.Conv2d(16, 5, 1)
        super().__init__(
            nn.Conv2d(9, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=4, dilation=4),
            nn.SiLU(),
            output,
        )
        nn.init.zeros_(output.weight)
        assert output.bias is not None
        nn.init.zeros_(output.bias)

    def forward(self, x: Tensor) -> Tensor:
        rgb = x[:, :3]
        chroma = rgb / rgb.sum(1, keepdim=True).clamp_min(0.15)
        frames = torch.cat([chroma, x[:, :6]], 1).view(-1, 24, 40, 9).permute(0, 3, 1, 2)
        correction: Tensor = super().forward(frames)
        return correction.permute(0, 2, 3, 1).reshape(-1, 5)


class Camera(nn.Module):
    spatial: Spatial | None

    basis: Tensor
    projection: Tensor
    bias: Tensor
    offset: Tensor

    def __init__(self, path: Path):
        super().__init__()
        self.spatial = None
        with np.load(path, allow_pickle=False) as weights:
            self.register_buffer("projection", torch.tensor(weights["projection"]).float())
            self.register_buffer("bias", torch.tensor(weights["bias"]).float())
            self.register_buffer("basis", torch.tensor(weights["input"]).float())
            self.register_buffer("offset", torch.tensor(weights["offset"]).float())
            self.head = nn.Parameter(torch.tensor(weights["head"]).float())
            self.prior = nn.Parameter(torch.tensor(weights["prior"]).float())
            self.scale = float(weights["width"])
            self.energy = float(weights["norm_sq"])
            self.eps = float(weights["eps"])

    def forward(self, x: Tensor) -> Tensor:
        z = F.relu(x @ self.basis + self.bias) @ self.projection + self.offset
        logits = (z @ self.head + self.prior) / torch.sqrt(
            (z.square().sum(1, keepdim=True) + self.energy) / self.scale + self.eps
        )
        if self.spatial is None:
            return logits
        correction: Tensor = self.spatial(x)
        return logits + correction


class Semantic(nn.Module):
    """Route each present input into the same 896-dimensional command space."""

    centre: Tensor

    def __init__(self, inputs: Inputs):
        super().__init__()
        self.words: nn.Linear | None = None
        self.acoustic: AcousticEncoder | None = None
        self.command: CommandEncoder | None = None
        self.sound = AudioInput()
        self.sound.load_state_dict(
            torch.load(inputs.root / "audio1/input.pt", map_location="cpu", weights_only=True)
        )
        self.keys = nn.Parameter(prototypes(torch.tensor(inputs.identity["states"])))
        # The train set defines the centre and charging prototype. No test feature fits these.
        text = inputs.language(0)
        self.register_buffer("centre", text["text"].mean(0))
        self.charge = nn.Parameter(
            F.normalize(text["text"][text["intent"] == 0].mean(0) - self.centre, dim=0)
        )
        down = nn.Linear(896, 32, bias=False)
        up = nn.Linear(32, 896, bias=False)
        nn.init.zeros_(up.weight)
        self.language = nn.Sequential(down, up)
        self.visual = nn.Linear(16, 6)
        self.log_temperature = nn.Parameter(torch.tensor(2.0))

    def forward(
        self, b: Batch, *, audio_prior: Tensor | None = None, supervise_audio: bool = False
    ) -> dict[str, Tensor]:
        result = {}
        keys = F.normalize(self.keys + b["key_shift"] if "key_shift" in b else self.keys, dim=1)
        if "text" in b:
            x = F.normalize(b["text"] - self.centre, dim=1)
            labels = torch.stack((F.normalize(self.charge, dim=0), keys[4], keys[3]))
            result["language"] = 16 * F.normalize(x + self.language(x), dim=1) @ labels.T
            if self.words is not None:
                # Bound the embedding contribution so a single very confident
                # training phrase cannot dominate the lexical evidence.
                result["language"] = 2 * torch.tanh(result["language"] / 6) + 8 * self.words(b["lexicon"])
        if "marker" in b:
            result["marker"] = self.visual(2 * b["marker"] - 1)
        if audio_prior is not None and ("speech" not in b or self.command is None or self.acoustic is None):
            raise ValueError("Audio transfer requires all three speech paths")
        if "speech" in b:
            proposal = None
            if self.command is not None and self.acoustic is not None:
                signals = variants(b["speech"]).flatten(0, 1)

                def average(z: Tensor) -> Tensor:
                    return z.reshape(-1, len(b["speech"]), z.shape[-1]).mean(0)

                primary = average(self.sound(signals)[0])
                detail = average(self.acoustic(signals)[0])
                command = average(self.command(signals))
                if audio_prior is not None:
                    if audio_prior.shape != primary.shape or not audio_prior.isfinite().all():
                        raise ValueError("Invalid acoustic evidence")
                    primary = primary + audio_prior
                query = fuse(primary, detail, command, keys)
                if supervise_audio:
                    # Train on the acoustic proposal. A hard rejection substitutes
                    # keys[0] and cuts off all gradient to the audio encoders.
                    proposal = F.normalize(primary + detail + command, dim=1)
                    result["speech_proposal"] = TEMPERATURE * proposal @ keys.T
            else:
                query, _ = self.sound(b["speech"])
                if self.acoustic is not None:
                    detail, _ = self.acoustic(b["speech"])
                    query = combine_audio(query, detail, keys)
            result["speech"] = TEMPERATURE * query @ keys.T
            if "memory" in b:
                # Store the visual embeddings by observation slot, with no parcel IDs.
                memory = (self.visual(2 * b["memory"] - 1).softmax(1) @ keys[5:]).view(-1, 6, 896)
                banks = memory[torch.arange(len(query)) % len(memory)]
                bank_keys = F.normalize(banks, dim=2)
                scale = self.log_temperature.clamp(1, 4).exp()
                result["action"] = scale * torch.einsum("bd,bkd->bk", query, bank_keys)
                if proposal is not None:
                    result["action_proposal"] = scale * torch.einsum("bd,bkd->bk", proposal, bank_keys)
        return result


class WorldAdapter(nn.Module):
    multiscale = False

    def __init__(self, inputs: Inputs):
        super().__init__()
        self.camera = Camera(Path(__file__).resolve().parents[1] / "checkpoints/camera-11/camera.npz")
        self.semantic = Semantic(inputs)
        self.seam: nn.Sequential | None = None
        self.panorama = classifier(35)
        self.panorama.load_state_dict(
            torch.load(inputs.root / "detail/detail.pt", map_location="cpu", weights_only=True)
        )
        info = json.loads((inputs.root / "motion8/training.json").read_bytes())["orders"]
        self.assignment = nn.Parameter(torch.tensor(info["rank"]))
        self.calibration = nn.Parameter(torch.tensor(info["calibration"]))

    def forward(
        self, b: Batch, *, audio_prior: Tensor | None = None, supervise_audio: bool = False
    ) -> dict[str, Tensor]:
        out: dict[str, Tensor] = self.semantic(b, audio_prior=audio_prior, supervise_audio=supervise_audio)
        if "camera" in b:
            out["camera"] = self.camera(b["camera"])
        if "panorama" in b:
            views = b["panorama"]
            logits = self.panorama(views[..., :35]).squeeze(-1)
            if self.multiscale:
                logits = logits - 50 * views[..., 35]
            if self.seam is not None:
                if views.size(-1) not in (116, 117):
                    raise ValueError("Incomplete panorama features")
                extra = self.seam(views[..., 36:116]).squeeze(-1)
                logits = balanced_logits(logits + extra)
                if views.size(-1) == 117:
                    logits = refine_scores(logits, views[..., 116])
            out["panorama"] = logits.reshape(-1, 64)
        if "bids" in b:
            out["assignment"] = (-8 * (b["bids"] @ self.assignment)).masked_fill(~b["feasible"], -1e6)
            out["estimates"] = b["quote"] * (1 + (b["facts"] @ self.calibration.T).clamp(-0.4, 0.4))
        return out


def feedback(out: dict[str, Tensor], b: Batch) -> tuple[Counts, dict[str, Tensor]]:
    counts: Counts = {}
    losses = {}

    def record(key: str, mask: Tensor) -> None:
        if mask.numel():
            counts[key] = (int(mask.sum()), mask.numel())

    def classify(key: str, target: Tensor) -> None:
        logits = out[key]
        record(key, logits.argmax(1) == target)
        losses[key] = F.cross_entropy(logits, target)

    if "camera" in out:
        target = b["objects"]
        classify("camera", target)
        pred = out["camera"].argmax(1)
        for index, name in enumerate(("background", "floor", "wall", "crate", "dock")):
            record("recall_" + name, pred[target == index] == index)
    if "marker" in out:
        classify("marker", b["slots"].flatten())
        n = b["slots"].numel()
        record("reject_corrupt", ~b["integrity"][n:])
    if "language" in out:
        classify("language", b["intent"])
    if "panorama" in out:
        bank = out["panorama"]
        target = torch.arange(len(bank)) % 64
        correct = bank.gather(1, target[:, None])
        # Count ties as misses, including indistinguishable sky.
        unique = (bank >= correct).sum(1) == 1
        record("panorama", unique)
        if len(bank) % 384 == 0:
            faces = unique.reshape(-1, 6, 64)
            record("panorama_sides", faces[:, :4])
            record("panorama_up", faces[:, 4])
            record("panorama_down", faces[:, 5])
        losses["panorama"] = F.cross_entropy(bank, target)
    if "speech" in out:
        prob, predicted = out["speech"].softmax(1).max(1)
        target = b["command"]
        accepted = torch.where(prob >= THRESHOLD, predicted, 0)
        active = target != 0
        record("speech", accepted[active] == target[active])
        record("reject_unknown", accepted[~active] == 0)
        record("speech_top1", predicted[active] == target[active])
        losses["speech"] = F.cross_entropy(out.get("speech_proposal", out["speech"]), target)
        if "action" in out:
            request = target >= 5
            if request.any():
                slots = b["memory_slots"][torch.arange(len(target)) % len(b["memory_slots"])]
                answer = (slots[request] == (target[request] - 5)[:, None]).long().argmax(1)
                scores = out["action"][request]
                # An ignored request is still a miss. Only valid parcel commands are eligible.
                spoken = accepted[request] == target[request]
                record("action", (scores.argmax(1) == answer) & spoken)
                record("action_heard", spoken)
                record("action_slot", (scores.argmax(1) == answer)[spoken])
                supervised = out.get("action_proposal", out["action"])[request]
                losses["action"] = F.cross_entropy(supervised, answer)
    if "assignment" in out:
        classify("assignment", b["choice"])
        ratio = out["estimates"] / b["outcome"] - 1
        for index, name in enumerate(("time", "energy")):
            record(name, ratio[:, index].abs() <= 0.1)
            losses[name] = F.smooth_l1_loss(ratio[:, index], torch.zeros_like(ratio[:, index]), beta=0.06)
    return counts, losses


class DriftLimit:
    """Project a trainable group onto an L2 ball around its initial weights."""

    def __init__(self, params: list[nn.Parameter], radius: float):
        if not params or not np.isfinite(radius) or radius <= 0:
            raise ValueError("Invalid drift limit")
        self.radius = radius
        self.pairs = [(p, p.detach().clone()) for p in params]

    @torch.no_grad()
    def project(self) -> None:
        distance = sum(float((p - a).square().sum()) for p, a in self.pairs) ** 0.5
        if distance > self.radius:
            for p, a in self.pairs:
                p.copy_(a + (p - a) * (self.radius / distance))


class Online:
    def __init__(self, model: WorldAdapter, spatial: Spatial | None = None):
        # Keep dropout and batch statistics fixed during online inference AND learning.
        self.core: CoreTrainer | None = None
        self.original = deepcopy(model).eval().requires_grad_(False)
        model.camera.spatial = spatial
        self.model = model.eval()
        self.limits: list[DriftLimit] = []
        if spatial:
            self.limit_drift(list(model.camera.parameters()), 0.025)
        self.revision = 0
        self.reset_optimizer()

    def limit_drift(self, params: list[nn.Parameter], radius: float) -> None:
        self.limits.append(DriftLimit(params, radius))

    def reset_optimizer(self) -> None:
        model = self.model.eval()
        sem = model.semantic
        self.optim = torch.optim.AdamW(
            [
                dict(params=model.camera.parameters(), lr=0.00003),
                dict(params=model.panorama.parameters(), lr=0.0005),
                dict(params=sem.visual.parameters(), lr=0.025),
                dict(params=sem.sound.parameters(), lr=0.00012 if sem.command is None else 1e-6),
                dict(params=sem.language.parameters(), lr=0.005),
                dict(params=[sem.keys], lr=0.0004 if sem.command is None else 5e-6),
                dict(params=[sem.charge, sem.log_temperature], lr=0.0004),
                dict(params=[model.assignment], lr=0.0001),
                dict(params=[model.calibration], lr=0.000003),
            ],
            weight_decay=0.0001,
        )
        if sem.words is not None:
            self.optim.add_param_group(dict(params=sem.words.parameters(), lr=0.0001))
        if sem.acoustic is not None:
            self.optim.add_param_group(
                dict(params=sem.acoustic.parameters(), lr=0.00001 if sem.command is None else 1e-6)
            )
        if sem.command is not None:
            self.optim.add_param_group(dict(params=sem.command.parameters(), lr=1e-6))
        if (seam := getattr(model, "seam", None)) is not None:
            self.optim.add_param_group(dict(params=seam.parameters(), lr=1e-5))
        self.digest = fingerprint(model)

    @torch.no_grad()
    def compare(self, b: Batch, *, audio_prior: Tensor | None = None) -> tuple[Counts, Counts]:
        candidate = self.core.prepare(b, False) if self.core else b
        out = self.model(candidate, audio_prior=audio_prior)
        return feedback(out, b)[0], feedback(self.original(b), b)[0]

    def update(self, b: Batch, *, audio_prior: Tensor | None = None) -> dict:
        with torch.no_grad():
            frozen, _ = feedback(self.original(b), b)
        candidate = self.core.prepare(b, True) if self.core else b
        out = self.model(candidate, audio_prior=audio_prior, supervise_audio=True)
        current, losses = feedback(out, b)
        loss = torch.stack(list(losses.values())).sum()
        if not loss.isfinite():
            raise ValueError("Invalid feedback")
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        for group in self.optim.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
        params = dict(self.model.named_parameters())
        snapshot = {name: p.detach().clone() for name, p in params.items()}
        if self.core:
            self.core.step()
        self.optim.step()
        changes: dict[str, float] = {}
        with torch.no_grad():
            for limit in self.limits:
                limit.project()
            for name, p in params.items():
                prefix = name.split(".")
                key = prefix[1] if prefix[0] == "semantic" else prefix[0]
                changes[key] = changes.get(key, 0.0) + float((snapshot[name] - p).square().sum())
        if not np.isfinite(list(changes.values())).all():
            raise ValueError("Invalid candidate")
        previous = self.digest
        self.digest = fingerprint(self.model)
        self.revision += 1
        return dict(
            step=self.revision,
            before=previous,
            after=self.digest,
            counts=current,
            original=frozen,
            changes={k: v**0.5 for k, v in changes.items()},
            loss={k: v.item() for k, v in losses.items()},
        )
