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
from . import flight_history, flight_jepa, online_direction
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

    def __init__(
        self,
        base: nn.ModuleList,
        history: flight_history.Temporal | None = None,
        *,
        shadow: flight_jepa.MotionJEPA | None = None,
        adaptive_shadow: bool = False,
    ):
        if adaptive_shadow and shadow is None:
            raise ValueError("Adaptive comparison requires a JEPA checkpoint")
        self.router = online_direction.Router() if adaptive_shadow else None
        self.router_next: str | None = None
        self.shadow = shadow
        self.shadow_next: str | None = None
        self.history = history
        self.origin = torch.zeros(3)
        self.recent: deque[torch.Tensor] = deque(maxlen=flight_history.HISTORY)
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
    def predict(self, old: torch.Tensor, now: torch.Tensor, stream: str = "local") -> dict:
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
        correction = torch.zeros(7)
        if self.history is not None:
            head, gains = self.history.model, self.history.gains
            if stream not in gains:
                raise ValueError("Temporal model requires a known recording or simulation feed")
            if gains[stream]:
                readings = torch.stack(list(self.recent))
                hist = flight_history.windows(readings)[-1:]
                feats = flight_history.features(hist, axes, signs, frozen[None, :7])
                correction = gains[stream] * head(feats)[0]
            correction[3:5] += self.history.vertical[stream]
        return dict(
            correction=correction,
            x=x,
            axes=axes[0],
            signs=signs[0],
            actions=actions,
            index=index,
            velocity=v[0],
            action=int(actions[(logits[:7] + correction).argmax()]),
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
        loss = F.cross_entropy(outputs[:, :7] + pending["correction"], local) + F.smooth_l1_loss(
            outputs[0, 7:], target, beta=0.2
        )
        gradients = torch.autograd.grad(loss, params)
        size = sum(g.square().sum().item() for g in gradients) ** 0.5
        if not math.isfinite(size):
            raise ValueError("Non-finite gradient")
        before = self.digest
        with torch.no_grad():
            # Clip each step and project the readout back into a fixed radius of the base.
            anchors = list(origin.parameters())
            step = (0.00025 if self.history else 0.002) / max(1.0, size)
            offsets = [p - step * g - a for p, g, a in zip(params, gradients, anchors, strict=True)]
            radius = 0.01 if self.history else 0.08
            shrink = min(1.0, radius / max(1e-12, math.sqrt(sum(z.square().sum().item() for z in offsets))))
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

    def ingest(self, row: dict, stream: str = "local") -> dict | None:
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
            if self.history and source in self.history.sources:
                raise ValueError("Refusing a motion training or selection flight")
            self.origin = now[:3].clone()
            self.recent.clear()
            self.previous = self.pending = None
            self.shadow_next = None
            if self.router is not None:
                self.router = online_direction.Router()
                self.router_next = None
            self.gaps += int(last >= 0)
        self.source = source
        self.last[source] = stamp
        self.rows += 1
        self.recent.append(torch.cat((now[:3] - self.origin, now[3:])))
        event = None
        if self.previous is not None:
            if self.pending is not None:
                event = dict(
                    source=source, t=stamp, **self.resolve(self.pending, now[:3] - self.previous[:3], now[3:6])
                )
                if self.shadow_next is not None:
                    event["shadowJEPA"] = self.shadow_next
                if self.router is not None and self.router_next is not None:
                    event["shadowRouter"] = self.router_next
                    self.router.resolve(ACTIONS.index(event["actual"]))
                    event["routerWeights"] = self.router.weights.tolist()
                    self.router_next = None
                event["update"] = self.updated
                self.events.append(event)
            self.pending = self.predict(self.previous, now, stream)
            self.shadow_next = None
            if self.shadow is not None and stream == "recorded":
                with torch.no_grad():
                    if self.router is not None:
                        votes = online_direction.hypotheses(self.previous, now, self.shadow)
                        self.shadow_next = ACTIONS[int(votes[0].argmax())]
                        self.router_next = ACTIONS[self.router.issue(votes)]
                    else:
                        x = flight_jepa.observation(self.previous, now)
                        self.shadow_next = ACTIONS[int(self.shadow(x[None]).argmax())]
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
            shadowNext=self.shadow_next,
            routerNext=self.router_next,
        )


def replay(folder: Path, meta: dict, excluded: frozenset[str] = frozenset()) -> Iterator[dict]:
    known = {**meta["train"], **meta["validation"]}
    for name in TEST:
        raw = (folder / (name + ".csv")).read_bytes()
        digest = sha256(raw).hexdigest()
        if name in known or digest in known.values() or digest in excluded:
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


def feed(
    args: argparse.Namespace, meta: dict, excluded: frozenset[str] = frozenset()
) -> Iterator[tuple[str, dict]]:
    if args.recordings:
        for row in replay(args.recordings, meta, excluded):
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
    shadow_path = getattr(args, "shadow_jepa", None)
    shadow = flight_jepa.load_shadow(shadow_path, args.recordings) if shadow_path else None
    learner = Learner(
        nets, flight_history.load(args.history, meta) if args.history else None,
        shadow=shadow, adaptive_shadow=getattr(args, "shadow_router", False),
    )
    state = dict(learner.state(), status="Waiting", mode="Local")
    args.output.mkdir(parents=True, exist_ok=False)

    def consume() -> None:
        nonlocal state
        try:
            with (args.output / "updates.jsonl").open("x") as log:
                due = time.monotonic()
                for mode, item in feed(args, meta, learner.history.recordings if learner.history else frozenset()):
                    if mode != "Local stream" and not (mode == "EuRoC replay" and args.fast_replay):
                        time.sleep(max(0, due - time.monotonic()))
                        due = time.monotonic() + 1
                    profile = {"EuRoC replay": "recorded", "Simulation": "simulated"}.get(mode, "local")
                    event = learner.ingest(item, profile)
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
    parser.add_argument(
        "--shadow-jepa",
        type=Path,
        help="Compare a JEPA checkpoint on recorded rows without modifying predictions or training",
    )
    parser.add_argument(
        "--shadow-router", action="store_true",
        help="Also score a causal mixture alongside --shadow-jepa, without changing live actions",
    )
    parser.add_argument("--history", type=Path, help="Use a validated temporal direction correction")
    parser.add_argument(
        "--fast-replay", action="store_true", help="Score stored recordings without sleeping between observations"
    )
    stream = parser.add_mutually_exclusive_group()
    stream.add_argument("--stdin", action="store_true")
    stream.add_argument("--simulate", action="store_true")
    options = parser.parse_args()
    if not (options.stdin or options.simulate or options.recordings):
        parser.error("Select a stream source")
    if options.shadow_router and not options.shadow_jepa:
        parser.error("--shadow-router requires --shadow-jepa")
    if options.shadow_jepa and not options.recordings:
        parser.error("Shadow comparison requires --recordings")
    if options.history and options.stdin:
        parser.error("A temporal checkpoint requires --recordings or --simulate")
    serve(options)
