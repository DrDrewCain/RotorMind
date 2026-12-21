"""CPU training for the full routed core. Keep the parent immutable and journal sparse steps."""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import json
from itertools import islice
from pathlib import Path
import time

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.model.llm import ContinualLLM
from src.model.sparse import capacity
from src.speech.command_encoder import prototypes
from src.tokenization.bpe_tokenizer import BPETokenizer
from .language_runtime import load_base
from .world_batches import Batch, Inputs
from .world_inputs import TRAIN, REGRESSION, CHALLENGE

RATE = 0.0005


def file_hash(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def weights_hash(net: nn.Module) -> str:
    """Hash unique tensors without copying the full model."""
    h = sha256()
    for name, p in net.named_parameters():
        h.update(name.encode())
        h.update(p.detach().numpy().data.cast("B"))
    return h.hexdigest()


def last(net: ContinualLLM, rows: list[list[int]]) -> Tensor:
    # Right padding cannot affect the earlier selected state under a causal mask.
    if not rows or any(not ids or len(ids) > net.config.max_seq_len for ids in rows):
        raise ValueError("Invalid core input")
    ids = nn.utils.rnn.pad_sequence([torch.tensor(row, dtype=torch.long) for row in rows], batch_first=True)
    _, _, states = net(ids, output_hidden_states=True)
    if states is None:
        raise ValueError("Missing core states")
    hidden: Tensor = states[-1]
    return hidden[torch.arange(len(rows)), torch.tensor([len(row) - 1 for row in rows])]


def routed_bounds(groups: dict[str, dict[str, int]]) -> dict[str, int]:
    """Envelope over all top-1 paths, including combinations the router may never choose."""
    layers: dict[str, list[int]] = {}
    for key, row in groups.items():
        if key != "shared":
            layers.setdefault(key.rsplit(".", 1)[0], []).append(row["everChanged"])
    shared = groups.get("shared", {}).get("everChanged", 0)
    return dict(
        minChanged=shared + sum(map(min, layers.values())),
        maxChanged=shared + sum(map(max, layers.values())),
    )


class WeightCoverage:
    """Optional replay-only union of actual FP32 changes. One bit per scalar."""

    def __init__(self) -> None:
        self.bits: dict[str, np.ndarray] = {}

    def observe(self, name: str, changed: Tensor) -> None:
        packed = np.packbits(changed.numpy(), axis=None)
        if name in self.bits:
            self.bits[name] |= packed
        else:
            self.bits[name] = packed

    def summary(self, net: nn.Module) -> dict:
        groups: dict[str, dict[str, int]] = {}
        popcount = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
        for name, p in net.named_parameters():
            prefix, marker, subpath = name.partition(".experts.")
            key = prefix + marker + subpath.split(".")[0] if marker else "shared"
            row = groups.setdefault(key, dict(total=0, everChanged=0))
            row["total"] += p.numel()
            if name in self.bits:
                row["everChanged"] += int(popcount[self.bits[name]].sum())
        total = sum(row["total"] for row in groups.values())
        changed = sum(row["everChanged"] for row in groups.values())
        experts = [row for key, row in groups.items() if key != "shared"]
        return dict(
            total=total,
            everChanged=changed,
            neverChanged=total - changed,
            expertsTotal=len(experts),
            expertsChanged=sum(r["everChanged"] > 0 for r in experts),
            topOneBounds=routed_bounds(groups),
            groups=groups,
        )


@torch.no_grad()
def apply_step(net: nn.Module, coverage: WeightCoverage | None = None) -> dict:
    # Stateless SGD. Absent experts have no gradient, momentum or decay.
    selected = [(name, p) for name, p in net.named_parameters() if p.grad is not None]
    norm = nn.utils.clip_grad_norm_([p for _, p in selected], 1.0, error_if_nonfinite=True, foreach=False)
    if not selected:
        raise ValueError("No gradient reached the core")
    experts = set()
    changed = covered = 0
    for name, p in selected:
        if p.grad is None:
            continue
        covered += p.numel()
        before = p.detach().clone()
        p.add_(p.grad, alpha=-RATE)
        delta = p != before
        difference = int(delta.sum(dtype=torch.int32).item())
        if coverage is not None and difference:
            coverage.observe(name, delta)
        if difference and ".experts." in name:
            experts.add(name.rsplit(".", 2)[0])
        changed += difference
        p.grad = None
    return dict(
        gradientNorm=float(norm),
        gradientParams=covered,
        changed=changed,
        experts=len(experts),
        expertIds=sorted(experts),
    )


def restore(
    directory: Path, journal: Path, steps: int | None = None, *, coverage: WeightCoverage | None = None
) -> ContinualLLM:
    """Reconstruct the core with exactly the recorded output gradients, without sensor replay."""
    path = directory / "model.pt"
    with journal.open() as stream:
        header = json.loads(next(stream))
        if (
            header["parent"] != file_hash(path)
            or header["rate"] != RATE
            or header["torch"] != torch.__version__
            or header["threads"] != torch.get_num_threads()
        ):
            raise ValueError("Different core parent or replay runtime")
        net = load_base(path, BPETokenizer.load(str(directory / "tokenizer"))).train()
        revision = 0
        for line in stream:
            if steps is not None and revision >= steps:
                break
            row = json.loads(line)
            if row["step"] != revision + 1:
                raise ValueError("Gap in core journal")
            raw = base64.b64decode(row["gradient"], validate=True)
            grad = torch.frombuffer(bytearray(raw), dtype=torch.float32).view(1, net.config.d_model)
            last(net, [row["tokens"]]).backward(grad)
            stats = apply_step(net, coverage)
            if stats["changed"] != row["changed"] or (row.get("sha256") and weights_hash(net) != row["sha256"]):
                raise ValueError("Core replay diverged")
            revision += 1
        if steps is not None and revision != steps:
            raise ValueError("Incomplete core journal")
    return net


class CoreTrainer:
    """Refresh all semantic features. Differentiate one unpadded prompt per batch."""

    def __init__(
        self,
        directory: Path,
        src: Inputs,
        folder: Path,
        previous: Path | None = None,
        steps: int = 0,
        expected: str = "",
    ):
        path = directory / "model.pt"
        parent = file_hash(path)
        if parent != src.core["checkpoint"]:
            raise ValueError("Full precision parent differs from the local MoE manifest")
        tokenizer = BPETokenizer.load(str(directory / "tokenizer"))
        self.journal = folder / "core.jsonl"
        if steps:
            if not previous:
                raise ValueError("Missing core journal")
            with previous.open() as old, self.journal.open("x") as new:
                new.writelines(islice(old, steps + 1))
            self.net = restore(directory, self.journal, steps)
            if expected and expected != weights_hash(self.net):
                raise ValueError("Core and adapter checkpoint disagree")
        else:
            self.net = load_base(path, tokenizer).train()
        self.net.requires_grad_(True)
        self.size = capacity(self.net)
        if (
            tuple(src.core["experts"]) != self.net.config.expert_counts
            or self.size["total"] != src.core["parameters"]
            or self.net.config.dropout
            or self.net.config.attention_dropout
        ):
            raise ValueError("Incompatible routing or dropout")
        if not steps:
            with self.journal.open("x") as stream:
                stream.write(
                    json.dumps(
                        dict(parent=parent, rate=RATE, threads=torch.get_num_threads(), torch=torch.__version__)
                    )
                    + "\n"
                )
        self.words = [
            tokenizer.encode(s) for split in (TRAIN, REGRESSION, CHALLENGE) for group in split for s in group
        ]
        self.commands = [tokenizer.encode(x) for x in src.identity["intents"]]
        self.anchor = prototypes(torch.tensor(src.identity["states"]))
        self.revision = steps
        self.seen: set[str] = set()
        self.initial = weights_hash(self.net)
        self.verified = self.initial
        self.verified_step = steps
        self.stats: dict = {}
        self.tokens: list[int] = []
        self.cached: Tensor | None = None
        self.state: Tensor | None = None
        self.source = ""

    def prepare(self, b: Batch, training: bool) -> Batch:
        if "text" not in b and "speech" not in b:
            return b
        words = [self.words[i] for i in b["word_index"].tolist()] if "text" in b else []
        if training:
            if not words or "speech" not in b:
                raise ValueError("Expected the joint training batch")
            rows = self.commands + words
            # Rotate over command anchors and a sampled text instruction. No targets select the route.
            chosen = (self.revision // 2) % len(self.commands) if self.revision % 2 else len(self.commands)
            self.source = "voice and parcel" if self.revision % 2 else "text intent"
            with torch.no_grad():
                other = last(self.net, rows[:chosen] + rows[chosen + 1 :])
            self.tokens = rows[chosen]
            self.state = last(self.net, [self.tokens])
            self.state.retain_grad()
            vectors = torch.cat((other[:chosen], self.state, other[chosen:]))
            commands, text = vectors.split([len(self.commands), len(words)])
        else:
            with torch.no_grad():
                if self.cached is None:
                    self.cached = last(self.net, self.commands)
                commands = self.cached
                text = last(self.net, words) if words else commands[:0]
        result = dict(b, key_shift=prototypes(commands) - self.anchor)
        if words:
            result["text"] = F.normalize(text, dim=1)
        return result

    def verify(self) -> str:
        if self.verified_step != self.revision:
            self.verified = weights_hash(self.net)
            self.verified_step = self.revision
        return self.verified

    def step(self) -> None:
        if self.state is None or self.state.grad is None:
            raise ValueError("Detached core")
        grad = base64.b64encode(self.state.grad.detach().numpy().tobytes()).decode()
        metrics = apply_step(self.net)
        self.state = None
        self.cached = None
        self.revision += 1
        self.seen.update(metrics.pop("expertIds"))
        if self.revision == 1 or self.revision % 20 == 0:
            self.verify()
        self.stats = dict(
            **metrics,
            step=self.revision,
            at=time.time(),
            seen=len(self.seen),
            source=self.source,
            initial=self.initial,
            verified=self.verified,
            verifiedStep=self.verified_step,
        )
        with self.journal.open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        step=self.revision,
                        tokens=self.tokens,
                        gradient=grad,
                        changed=metrics["changed"],
                        sha256=self.verified if self.verified_step == self.revision else None,
                    )
                )
                + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--coverage", type=Path, help="Record distinct FP32 changes through the requested step")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Specify at least one recorded step")
    torch.set_num_threads(2)
    audit = WeightCoverage() if args.coverage else None
    model = restore(args.parent, args.journal, args.steps, coverage=audit)
    digest = weights_hash(model)
    print(digest)
    if audit is not None:
        with args.coverage.open("x") as stream:
            json.dump(dict(steps=args.steps, sha256=digest, **audit.summary(model)), stream, indent=2)
    if args.export:
        with args.export.open("xb") as output:
            torch.save(dict(config=vars(model.config), model_state_dict=model.state_dict()), output)
