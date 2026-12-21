"""Stream route-free telemetry into an isolated copy of the flight experts.

python -m scripts.live_motion MODEL NEW_RUN --recordings EUROC --simulate
Or pipe one JSON object per second with --stdin. Each object contains source,
t (integer seconds), values [x,y,z,vx,vy,vz,vx150msAgo,vy150msAgo,vz150msAgo]
in metres, Y up. The observer cannot command a vehicle or change the base.
"""

import argparse
from collections import deque
from copy import deepcopy
import csv
from hashlib import sha256
from http.server import ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Iterator

import torch
from torch import nn
from torch.nn import functional as F

from .live_sensors import LocalHandler
from .recorded_eval import TEST, load_predictor
from .train_flight import ACTIONS, directions, examples, local_actions, local_frame

PAGE = Path(__file__).with_suffix(".html")


def binary(model: nn.Module) -> bytes:
    return b"".join(p.detach().numpy().astype("<f4").tobytes() for p in model.parameters())


def validate(row: dict) -> tuple[str, int, torch.Tensor]:
    if not isinstance(row, dict):
        raise ValueError("Invalid row")
    source, stamp, values = row.get("source"), row.get("t"), row.get("values")
    if (
        not isinstance(source, str)
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", source)
        or type(stamp) is not int
        or not 0 <= stamp < 2**53
        or not isinstance(values, list)
        or len(values) != 9
        or not all(type(x) in (float, int) and -1e6 <= x <= 1e6 for x in values)
        or max(map(abs, values[3:])) > 100
    ):
        raise ValueError("Invalid telemetry")
    return source, stamp, torch.tensor(values, dtype=torch.float32)


class Learner:
    """Score the previous forecast before updating only its routed output layer."""

    def __init__(self, base: nn.ModuleList):
        self.base = base.requires_grad_(False).eval()
        self.model = deepcopy(self.base)
        for net in self.model:
            if not isinstance(net, nn.Sequential):
                raise TypeError("Expected sequential experts")
            net[-1].requires_grad_(True)
        self.initial = sha256(binary(self.base)).hexdigest()
        self.digest = self.initial
        self.previous: torch.Tensor | None = None
        self.pending: dict | None = None
        self.last: dict[str, int] = {}
        self.source = ""
        self.rows = self.scored = self.updated = self.rejected = self.gaps = 0
        self.hits = self.frozen = 0
        self.events: deque[dict] = deque(maxlen=120)

    @torch.no_grad()
    def predict(self, old: torch.Tensor, now: torch.Tensor) -> dict:
        # Only two observations exist. The third placeholder is ignored by the feature path.
        track = torch.zeros(3, 13)
        track[:, 0] = torch.arange(3)
        track[:2, 1:4] = torch.stack((old[:3], now[:3]))
        track[:2, 5:8] = torch.stack((old[3:6], now[3:6]))
        sensors = torch.zeros(3, 33)
        sensors[1, :3] = now[6:]
        x, v, _, _ = examples(track, 1.0, sensors, motion_only=True)
        x, axes, signs = local_frame(x, v)
        actions = local_actions(axes, signs)[0]
        index = int(directions(v).item() != 0)
        logits = self.model[index](x)[0]
        frozen = self.base[index](x)[0]
        return dict(
            x=x,
            axes=axes[0],
            signs=signs[0],
            actions=actions,
            index=index,
            velocity=v[0],
            action=int(actions[logits[:7].argmax()]),
            frozen=int(actions[frozen[:7].argmax()]),
            reference=v[0].scatter_add(0, axes[0], frozen[7:] * signs[0]),
            displacement=v[0].scatter_add(0, axes[0], logits[7:] * signs[0]),
        )

    def resolve(self, pending: dict, movement: torch.Tensor, velocity: torch.Tensor) -> dict:
        label = int(directions(velocity[None]).item())
        self.scored += 1
        self.hits += int(pending["action"] == label)
        self.frozen += int(pending["frozen"] == label)
        net = self.model[pending["index"]]
        origin = self.base[pending["index"]][-1]
        params = list(net[-1].parameters())
        outputs = net(pending["x"])
        target = (movement - pending["velocity"])[pending["axes"]] * pending["signs"]
        local = (pending["actions"] == label).long().argmax().view(1)
        loss = F.cross_entropy(outputs[:, :7], local) + F.smooth_l1_loss(outputs[0, 7:], target, beta=0.2)
        gradients = torch.autograd.grad(loss, params)
        size = sum(g.square().sum().item() for g in gradients) ** 0.5
        if not math.isfinite(size):
            raise ValueError("Non-finite gradient")
        before = self.digest
        with torch.no_grad():
            # Clip each step and project the readout back into a fixed radius of the base.
            anchors = list(origin.parameters())
            step = 0.002 / max(1.0, size)
            offsets = [p - step * g - a for p, g, a in zip(params, gradients, anchors, strict=True)]
            shrink = min(1.0, 0.08 / max(1e-12, math.sqrt(sum(z.square().sum().item() for z in offsets))))
            updated = [a + shrink * z for a, z in zip(anchors, offsets, strict=True)]
            delta = math.sqrt(sum((p - u).square().sum().item() for p, u in zip(params, updated, strict=True)))
            for param, new in zip(params, updated, strict=True):
                param.copy_(new)
        self.digest = sha256(binary(self.model)).hexdigest()
        self.updated += int(self.digest != before)
        return dict(
            predicted=ACTIONS[pending["action"]],
            actual=ACTIONS[label],
            baseline=ACTIONS[pending["frozen"]],
            expert=("stationary", "moving")[pending["index"]],
            loss=loss.item(),
            delta=delta,
            frozenMetres=(movement - pending["reference"]).norm().item(),
            metres=(movement - pending["displacement"]).norm().item(),
            before=before,
            after=self.digest,
            accuracy=self.hits / self.scored,
            control=self.frozen / self.scored,
        )

    def ingest(self, row: dict) -> dict | None:
        try:
            source, stamp, now = validate(row)
        except ValueError:
            self.rejected += 1
            return None
        last = self.last.get(source, -1)
        if stamp <= last:
            self.rejected += 1
            return None
        if self.source != source or stamp != last + 1:
            self.previous = self.pending = None
            self.gaps += int(last >= 0)
        self.source = source
        self.last[source] = stamp
        self.rows += 1
        event = None
        if self.previous is not None:
            if self.pending is not None:
                event = dict(
                    source=source, t=stamp, **self.resolve(self.pending, now[:3] - self.previous[:3], now[3:6])
                )
                event["update"] = self.updated
                self.events.append(event)
            self.pending = self.predict(self.previous, now)
        self.previous = now
        return event

    def state(self) -> dict:
        return dict(
            source=self.source,
            t=self.last.get(self.source, 0),
            rows=self.rows,
            scored=self.scored,
            updated=self.updated,
            rejected=self.rejected,
            gaps=self.gaps,
            initial=self.initial,
            digest=self.digest,
            events=list(self.events),
            hits=self.hits,
            frozen=self.frozen,
            next=ACTIONS[self.pending["action"]] if self.pending else None,
        )


def replay(folder: Path, meta: dict) -> Iterator[dict]:
    known = {**meta["train"], **meta["validation"]}
    for name in TEST:
        raw = (folder / (name + ".csv")).read_bytes()
        if name in known or sha256(raw).hexdigest() in known.values():
            raise ValueError("Training or selection flight in replay")
        records = csv.reader(io.StringIO(raw.decode("ascii")))
        if not next(records)[8].strip().startswith("v_RS_R_x"):
            raise ValueError("Expected EuRoC")
        recent: deque[list[float]] = deque(maxlen=31)
        last = None
        for i, r in enumerate(records):
            stamp = int(r[0])
            if last is not None and abs(stamp - last - 5_000_000) > 50_000:
                raise ValueError("Missing sample")
            last = stamp
            recent.append([float(r[8]), float(r[10]), -float(r[9])])
            if i % 200 == 0:
                yield dict(
                    source=name,
                    t=i // 200,
                    values=[float(r[1]), float(r[3]), -float(r[2]), *recent[-1], *recent[0]],
                )


def feed(args: argparse.Namespace, meta: dict) -> Iterator[tuple[str, dict]]:
    if args.recordings:
        for row in replay(args.recordings, meta):
            yield "EuRoC replay", row
    if args.stdin:
        while line := sys.stdin.readline(4097):
            if len(line) > 4096:
                while line and not line.endswith("\n"):
                    line = sys.stdin.readline(4097)
                yield "Local stream", {}
                continue
            try:
                yield "Local stream", json.loads(line)
            except (ValueError, RecursionError):
                yield "Local stream", {}
    while args.simulate:
        proc = subprocess.run(
            ["node", str(PAGE.with_name("motion_feed.mjs"))],
            check=True,
            timeout=60,
            capture_output=True,
            text=True,
        )
        if not proc.stdout.strip():
            raise ValueError("No simulated samples")
        for line in proc.stdout.splitlines():
            yield "Simulation", json.loads(line)


def serve(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    nets, meta = load_predictor(args.model)
    if meta["frame"] != "motion-only-v1":
        raise ValueError("Use a motion-only checkpoint")
    learner = Learner(nets)
    state = dict(learner.state(), status="Waiting", mode="Local")
    args.output.mkdir(parents=True, exist_ok=False)

    def consume() -> None:
        nonlocal state
        try:
            with (args.output / "updates.jsonl").open("x") as log:
                due = time.monotonic()
                for mode, item in feed(args, meta):
                    if mode != "Local stream":
                        time.sleep(max(0, due - time.monotonic()))
                        due = time.monotonic() + 1
                    event = learner.ingest(item)
                    if event:
                        tmp = args.output / "candidate.tmp"
                        tmp.write_bytes(binary(learner.model))
                        tmp.replace(args.output / "candidate.bin")
                        log.write(json.dumps(event, allow_nan=False) + "\n")
                        log.flush()
                    state = dict(learner.state(), status="Receiving", mode=mode, time=time.time())
            state = {**state, "status": "Complete"}
        except Exception:
            state = {**state, "status": "Stopped"}
            raise

    class Observer(LocalHandler):
        def do_GET(self) -> None:
            if not self.allowed():
                self.send_error(403)
            elif self.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/state.json":
                self.send(json.dumps(state, allow_nan=False).encode(), "application/json")
            else:
                self.send_error(404)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Observer) as server:
        print(f"RotorMind learning monitor at http://127.0.0.1:{server.server_port}/", flush=True)
        threading.Thread(target=consume, daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=7481)
    parser.add_argument("--recordings", type=Path)
    stream = parser.add_mutually_exclusive_group()
    stream.add_argument("--stdin", action="store_true")
    stream.add_argument("--simulate", action="store_true")
    options = parser.parse_args()
    if not (options.stdin or options.simulate or options.recordings):
        parser.error("Select a stream source")
    serve(options)
