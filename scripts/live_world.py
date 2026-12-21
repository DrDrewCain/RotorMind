"""Local-only continuous multimodal experiment with a read-only observatory."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import secrets
import threading
import time
import traceback
from typing import Iterable, TypedDict

import torch

from .seam_transfer import matcher, load_seam
from .command_transfer import CommandEncoder, load_command
from .live_sensors import LocalHandler
from .live_transfer import AcousticPrior, bound_updates
from .recorded_eval import TEST
from .world_adapter import (
    feedback,
    Counts,
    DOMAINS,
    GOAL,
    Online,
    WorldAdapter,
    Spatial,
    fingerprint,
    state_digest,
)
from .world_batches import Inputs, remember, validation
from .world_core import CoreTrainer
from .world_audio import AcousticEncoder, load_patch
from .world_intent import WIDTH, fit as fit_intent
from .world_spatial import load as load_spatial

GUARDS = (
    "recall_background",
    "recall_floor",
    "recall_crate",
    "recall_wall",
    "recall_dock",
    "reject_unknown",
    "reject_corrupt",
)
MOTION = ("recorded", "simulation")
# Scoring starts at t=2 after the history window and the first delayed label.
REPLAY_LENGTHS = {"MH_05_difficult": 110, "V2_01_easy": 111, "V2_02_medium": 114, "V2_03_difficult": 113}
REPLAY_TOTAL = sum(REPLAY_LENGTHS.values())
BRANCH = {
    "action": "log_temperature",
    "speech": "sound",
    "marker": "visual",
    "energy": "calibration",
    "time": "calibration",
}
WINDOW = 60
INTERVAL = 20


def combine(rows: Iterable[Counts]) -> Counts:
    result: Counts = {}
    for row in rows:
        for name, (a, b) in row.items():
            c, d = result.get(name, (0, 0))
            result[name] = (a + c, b + d)
    return result


def ratio(count: tuple[int, int]) -> float | None:
    return count[0] / count[1] if count[1] else None


def gate(values: Counts) -> dict:
    required = DOMAINS + MOTION + GUARDS
    blocked = []
    for key in required:
        a, b = values.get(key, (0, 0))
        if (
            b <= 0
            or a > b
            or a / b < GOAL
            or (key == "recorded" and b < REPLAY_TOTAL)
            or (key == "simulation" and b < 120)
        ):
            blocked.append(key)
    return dict(
        required=len(required), passed=len(required) - len(blocked), blocked=blocked, ready=not blocked
    )


class FlightStats(TypedDict):
    score: list[int]
    base: list[int]
    helped: int
    hurt: int
    updates: int
    delta: float


class Motion:
    """Incrementally consume complete events from the independent motion learner."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.recorded: Counter[str] = Counter()
        self.digest = ""
        self.modified = 0.0
        self.last = 0
        self.rows: dict[str, FlightStats] = {
            k: FlightStats(score=[0, 0], base=[0, 0], helped=0, hurt=0, updates=0, delta=0.0) for k in MOTION
        }
        self.directions: dict[str, dict[str, list[int]]] = {k: {} for k in MOTION}
        self.windows: dict[str, deque[int]] = {k: deque(maxlen=120) for k in MOTION}
        self.original: dict[str, deque[int]] = {k: deque(maxlen=120) for k in MOTION}
        self.cumulative: dict[str, deque[float]] = {k: deque(maxlen=100) for k in MOTION}
        self.history: dict[str, deque[float]] = {k: deque(maxlen=100) for k in MOTION}

    def read(self) -> dict:
        if not self.path.exists() and not self.offset:
            return {}
        if self.path.stat().st_size < self.offset:
            raise ValueError("Truncated motion log")
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while line := stream.readline(8192):
                if not line.endswith(b"\n"):
                    if len(line) >= 8192:
                        raise ValueError("Oversized motion event")
                    break
                event = json.loads(line)
                if event["update"] != self.last + 1 or (self.last and event["before"] != self.digest):
                    raise ValueError("Discontinuous motion log")
                name = event["source"]
                if name in TEST:
                    tick = event.get("t")
                    count = self.recorded[name]
                    if type(tick) is not int or tick != 2 + count or count >= REPLAY_LENGTHS[name]:
                        raise ValueError("Invalid recorded replay clock")
                    key = "recorded"
                elif re.fullmatch(r"(camp|canyon|valley|coast|fields|spider)-[0-9]+", name):
                    key = "simulation"
                else:
                    raise ValueError("Unrecognized motion source")
                ok = int(event["predicted"] == event["actual"])
                base = int(event["baseline"] == event["actual"])
                entry = self.directions[key].setdefault(event["actual"], [0, 0])
                entry[0] += ok
                entry[1] += 1
                r = self.rows[key]
                r["score"][0] += ok
                r["score"][1] += 1
                r["base"][0] += base
                r["base"][1] += 1
                r["helped"] += int(ok > base)
                r["hurt"] += int(ok < base)
                r["updates"] += int(event["after"] != event["before"])
                r["delta"] = event["delta"]
                self.windows[key].append(ok)
                self.original[key].append(base)
                self.cumulative[key].append(r["score"][0] / r["score"][1])
                self.history[key].append(sum(self.windows[key]) / len(self.windows[key]))
                self.last = event["update"]
                self.digest = event["after"]
                if key == "recorded":
                    self.recorded[name] += 1
                self.offset = stream.tell()
                self.modified = self.path.stat().st_mtime
        return {
            k: dict(
                **r,
                expected=REPLAY_TOTAL if k == "recorded" else None,
                directions={name: list(count) for name, count in self.directions[k].items()},
                window=[sum(self.windows[k]), len(self.windows[k])],
                history=list(self.history[k]),
                originalWindow=[sum(self.original[k]), len(self.original[k])],
                cumulative=list(self.cumulative[k]),
            )
            for k, r in self.rows.items()
            if r["score"][1]
        }


def capacity(core: dict, model: torch.nn.Module) -> dict:
    """Count parameter slots exactly once. RotorMind Q8 uses top-one SwiGLU routing."""
    experts = core["experts"]
    if (
        core["format"] != "minimac-13-q8-v1"
        or len(experts) != 16
        or any(type(n) != int or n < 1 for n in experts)
    ):
        raise ValueError("Unsupported core routing layout")
    by_branch: Counter[str] = Counter()
    for name, weight in model.named_parameters():
        if weight.requires_grad:
            group = name.removeprefix("semantic.").split(".")[0]
            by_branch[group] += weight.numel()
    active = core["parameters"] - (sum(experts) - len(experts)) * 3 * 896 * 3584
    if active <= 0:
        raise ValueError("Inconsistent parameter count")
    return dict(
        core=core["parameters"],
        experts=sum(experts),
        perToken=active,
        coreTrainable=0,
        adapters=sum(by_branch.values()),
        trainable=sum(by_branch.values()),
        branches=dict(by_branch),
    )


def restore_sensors(model: WorldAdapter, state: dict[str, torch.Tensor]) -> None:
    # Existing digests include module registration order. Older saves use both
    # words-first and acoustic-first ordering, even for identical tensors.
    names = dict.fromkeys(k.split(".")[1] for k in state if k.startswith("semantic."))
    for name in names:
        if name == "acoustic":
            model.semantic.acoustic = AcousticEncoder()
        elif name == "words":
            model.semantic.words = torch.nn.Linear(WIDTH, 3, bias=False)
        elif name == "command":
            model.semantic.command = CommandEncoder()
    if any(k.startswith("seam.") for k in state):
        model.seam = matcher()


def initialize(
    inputs: Inputs,
    initial: Path | None,
    spatial: Path | None,
    refine: Path | None = None,
    command: Path | None = None,
    seam: Path | None = None,
    *,
    with_prior: bool = False,
) -> tuple[Online, dict]:
    model = WorldAdapter(inputs)
    context = load_spatial(model.camera, spatial) if spatial else None
    source = {}
    state = None
    if initial:
        record = torch.load(initial, map_location="cpu", weights_only=True)
        if (
            record["manifest"] != inputs.text["manifest"]
            or record["corpus"] != inputs.text["corpus"]
            or record["digest"] != state_digest(record["model"])
        ):
            raise ValueError("Different core, corpus or damaged candidate")
        if record.get("acousticPrior") and not with_prior:
            raise ValueError("This checkpoint requires its acoustic prior")
        state = record["model"]
        if context is None and any(k.startswith("camera.spatial.") for k in state):
            context = Spatial()
            context.load_state_dict(
                {
                    k.removeprefix("camera.spatial."): v
                    for k, v in state.items()
                    if k.startswith("camera.spatial.")
                }
            )
        source = dict(
            step=record["step"],
            digest=record["digest"],
            start=record["start"],
            coreStep=record.get("coreStep", 0),
            coreHash=record.get("coreHash", ""),
        )
        if record.get("acousticPrior"):
            source["acousticPrior"] = record["acousticPrior"]
    online = Online(model, context)
    if state is not None:
        # A qualifying new camera was measured with its own unmodified base.
        if spatial is not None:
            state = {
                **{k: v for k, v in state.items() if not k.startswith("camera.")},
                **{"camera." + k: v for k, v in model.camera.state_dict().items()},
            }
        if "semantic.words.weight" in state:
            if refine is not None:
                raise ValueError("Refinements already attached to this checkpoint")
            inputs.refine = True
        restore_sensors(model, state)
        model.load_state_dict(state)
        online.digest = fingerprint(model)
        if context is not None:
            online.limits.clear()
            online.limit_drift(list(model.camera.parameters()), 0.025)
    if refine is not None:
        model.semantic.acoustic = load_patch(refine, inputs.text["manifest"])
        model.semantic.words = fit_intent()
        inputs.refine = True
    if command is not None:
        if model.semantic.command is not None or not inputs.refine:
            raise ValueError("A command patch requires an acoustic refinement and may only be applied once")
        model.semantic.command = load_command(command, inputs.text["manifest"])
    if seam is not None:
        if model.seam is not None or not inputs.refine:
            raise ValueError("A seam patch requires multiscale refinement and may only be applied once")
        model.seam = load_seam(seam, inputs.train_cities, inputs.test_cities)
    inputs.seam = model.seam is not None
    if inputs.refine:
        model.multiscale = True
        online.reset_optimizer()
    return online, source


class Monitor:
    def __init__(self) -> None:
        self.started = time.time()
        self.data: dict = {"phase": "Preparing inputs", "started": self.started}
        self.recent: deque[dict] = deque(maxlen=WINDOW)
        self.seen: Counts = {}
        self.steps: Counter[str] = Counter()
        self.charts: deque[dict] = deque(maxlen=100)
        self.checks: deque[dict] = deque(maxlen=80)
        self.excluded = 0
        self.capacity: dict = {}
        self.source: dict = {}
        self.acoustic_prior: dict | None = None

    def validating(self, step: int) -> None:
        """Keep the last completed snapshot intact until validation and saving finish."""
        pending = dict(self.data, phase="Validating", pendingStep=step)
        if "gate" in pending:
            pending["gate"] = dict(pending["gate"], ready=False)
        self.data = pending

    def observe(self, event: dict) -> None:
        self.recent.append(event)
        self.seen = combine([self.seen, event["counts"]])
        self.excluded += event["excluded"]
        self.steps.update(k for k, v in event["changes"].items() if v > 0)
        self.charts.append({k: ratio(v) for k, v in self.window("counts").items()})

    def window(self, field: str) -> Counts:
        return combine(e[field] for e in self.recent)

    def snapshot(
        self, online: Online, score: Counts, base: Counts, motion: Motion, excluded: int, params: int
    ) -> dict:
        flights = motion.read()
        evidence = {**score, **{k: tuple(r["score"]) for k, r in flights.items()}}
        if time.time() - motion.modified > 15:
            evidence.pop("simulation", None)
        latest = self.recent[-1] if self.recent else {}
        return dict(
            phase="Learning",
            started=self.started,
            at=time.time(),
            step=online.revision,
            digest=online.digest,
            params=params,
            coreUpdate=online.core.stats if online.core else None,
            capacity=self.capacity,
            parent=self.source,
            goal=GOAL,
            gate=gate(evidence),
            domains=DOMAINS,
            guards=GUARDS,
            validation=score,
            baseline=base,
            checked=self.checks[-1]["step"],
            checkedDigest=self.checks[-1]["digest"],
            acousticPrior=self.acoustic_prior,
            checks=list(self.checks),
            motion=flights,
            motionStep=motion.last,
            motionAt=motion.modified if flights else None,
            window=self.window("counts"),
            control=self.window("original"),
            size=len(self.recent),
            totals=self.seen,
            excluded=self.excluded,
            excludedValidation=excluded,
            updates={k: self.steps[BRANCH.get(k, k)] for k in DOMAINS},
            deltas={k: latest.get("changes", {}).get(BRANCH.get(k, k)) for k in DOMAINS},
            history=list(self.charts),
            latest=latest,
        )


def write_snapshot(folder: Path, data: dict) -> None:
    tmp = folder / "state.tmp"
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(folder / "state.json")


def run(args: argparse.Namespace, monitor: Monitor, stop: threading.Event) -> None:
    torch.manual_seed(834)
    torch.set_num_threads(2)
    inputs = Inputs(args.root, args.frames)
    online, monitor.source = initialize(
        inputs,
        args.initial,
        args.spatial,
        args.refine,
        args.command,
        args.seam,
        with_prior=args.audio_transfer is not None,
    )
    prior_audio = None
    if args.audio_transfer is not None:
        from .command_transfer import check_split

        check_split([r for rows in inputs.audio.values() for r in rows])
        previous = monitor.source.get("acousticPrior")
        prior_audio = AcousticPrior(
            args.audio_transfer,
            args.audio_encoder,
            args.audio_device,
            previous["source"] if previous else monitor.source,
        )
        if previous and previous != prior_audio.identity:
            raise ValueError("Acoustic prior differs from the saved checkpoint")
        monitor.acoustic_prior = prior_audio.identity
        inputs.capture_audio = True
        bound_updates(online)
    monitor.capacity = capacity(inputs.core, online.model)
    prior_steps = monitor.source.get("coreStep", 0)
    if prior_steps and not args.core:
        raise ValueError("The saved adapter requires its trained core")
    if args.core:
        monitor.data = dict(monitor.data, phase="Verifying core weights")
        online.core = CoreTrainer(
            args.core,
            inputs,
            args.output,
            args.initial.with_name("core.jsonl") if prior_steps else None,
            prior_steps,
            monitor.source.get("coreHash", ""),
        )
        count = sum(p.numel() for p in online.core.net.parameters() if p.requires_grad)
        monitor.capacity["coreTrainable"] = count
        monitor.capacity["trainable"] += count
    params = monitor.capacity["trainable"]
    motion = Motion(args.motion)
    start = 100_000_000 + secrets.randbelow(1_000_000_000)
    if monitor.source:
        start = max(start, monitor.source["start"] + 8 * (monitor.source["step"] + INTERVAL))
    monitor.data = dict(monitor.data, phase="Measuring baseline")
    probes, excluded = validation(inputs)
    # Cache only immutable waveform features. Re-evaluate the trainable heads and MoE on every check.
    fixed_audio = [prior_audio.features(b) if prior_audio else None for b in probes]
    with torch.no_grad():
        base = combine(feedback(online.original(b), b)[0] for b in probes)
    score = base
    prior: dict[str, torch.Tensor] = {}
    with (args.output / "updates.jsonl").open("x", buffering=1) as events:
        while True:
            step = online.revision
            end = stop.is_set() or (args.steps and step >= args.steps)
            if step % INTERVAL == 0 or end:
                monitor.validating(step)
                score = combine(
                    online.compare(b, audio_prior=z)[0] for b, z in zip(probes, fixed_audio, strict=True)
                )
                monitor.checks.append(dict(step=step, score=score, digest=online.digest))
                temp = args.output / "candidate.tmp"
                torch.save(
                    dict(
                        model=online.model.state_dict(),
                        coreStep=online.core.revision if online.core else 0,
                        coreHash=online.core.verify() if online.core else "",
                        parent=monitor.source,
                        acousticPrior=monitor.acoustic_prior,
                        capacity=monitor.capacity,
                        optim=online.optim.state_dict(),
                        manifest=inputs.text["manifest"],
                        corpus=inputs.text["corpus"],
                        start=start,
                        step=step,
                        digest=online.digest,
                    ),
                    temp,
                )
                temp.replace(args.output / "candidate.pt")
                events.write(json.dumps(dict(validation=score, step=step, digest=online.digest)) + "\n")
            data = monitor.snapshot(online, score, base, motion, excluded, params)
            if end:
                data["phase"] = "Stopped"
                data["gate"]["ready"] = False
            monitor.data = data
            write_snapshot(args.output, data)
            if end:
                return
            batch, meta = inputs.training(step, start + step * 8)
            batch.update(prior)
            prior = remember(batch)
            evidence = prior_audio.features(batch) if prior_audio else None
            event = dict(**online.update(batch, audio_prior=evidence), **meta, at=time.time())
            if online.core:
                event["core"] = online.core.stats
            events.write(json.dumps(event, allow_nan=False) + "\n")
            monitor.observe(event)
            stop.wait(args.pause)


def serve(args: argparse.Namespace) -> None:
    monitor = Monitor()
    stop = threading.Event()

    class Handler(LocalHandler):
        def do_GET(self) -> None:
            if not self.allowed():
                self.send_error(403)
            elif self.path == "/":
                self.send(Path(__file__).with_suffix(".html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/state.json":
                self.send(json.dumps(monitor.data, allow_nan=False).encode(), "application/json")
            else:
                self.send_error(404)

    def train() -> None:
        try:
            run(args, monitor, stop)
        except Exception as error:
            traceback.print_exc()
            monitor.data = dict(monitor.data, phase="Failed", error=type(error).__name__)
            if "gate" in monitor.data:
                monitor.data["gate"]["ready"] = False
            write_snapshot(args.output, monitor.data)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as httpd:
        args.output.mkdir(mode=0o700, exist_ok=False)
        worker = threading.Thread(target=train)
        worker.start()
        print(f"http://127.0.0.1:{httpd.server_port}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("Stopping. Waiting for the trainer to finish its final snapshot.", flush=True)
        finally:
            stop.set()
            worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--initial", type=Path, help="Warm start from an isolated local checkpoint")
    parser.add_argument(
        "--refine", type=Path, help="Attach a local audio patch, vocabulary and multiscale panorama scoring"
    )
    parser.add_argument("--spatial", type=Path, help="Attach a qualified camera context module")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--adapters-only", action="store_true", help="Explicitly choose cached features with a frozen core"
    )
    mode.add_argument("--core", type=Path, help="Train the full FP32 parent from its model.pt and tokenizer")
    parser.add_argument("--port", type=int, default=7482)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--pause", type=float, default=0.4)
    parser.add_argument("--command", type=Path, help="Optional command encoder checkpoint")
    parser.add_argument("--seam", type=Path, help="Optional closed-bank cubemap matcher checkpoint")
    parser.add_argument("--audio-transfer", type=Path, help="Verified voice_experiment output directory")
    parser.add_argument("--audio-encoder", type=Path, help="Local base.en weights for shadow evaluation")
    parser.add_argument("--audio-device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if (args.audio_transfer is None) != (args.audio_encoder is None):
        parser.error("--audio-transfer and --audio-encoder must be supplied together")
    if args.steps < 0 or not math.isfinite(args.pause) or not 0 <= args.pause <= 60:
        parser.error("Expected nonnegative steps and a delay between 0 and 60 seconds")
    serve(args)
