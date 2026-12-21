"""Offline evaluation on EuRoC reference trajectories and Mini Speech Commands."""

import argparse
import csv
import io
import json
import wave
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from src.speech.audio import from_pcm
from src.speech.command_encoder import AudioInput, TEMPERATURE, THRESHOLD, prototypes, sample_frames, spectrum
from .train_flight import ACTIONS, evaluate, examples, expert

SPEECH_SHA = "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0"
WORDS = ("stop", "up", "down", "left", "right", "go", "yes", "no")
EUROC = (
    "MH_01_easy",
    "MH_02_easy",
    "MH_03_medium",
    "MH_04_difficult",
    "MH_05_difficult",
    "V1_01_easy",
    "V1_02_medium",
    "V1_03_difficult",
    "V2_01_easy",
    "V2_02_medium",
    "V2_03_difficult",
)


def trajectory(
    raw: bytes, stride: int = 200, *, inertial: bool = False, yaw: float = 0.0
) -> tuple[torch.Tensor, ...]:
    rows = csv.reader(io.StringIO(raw.decode("ascii")))
    header = next(rows)
    expected = [
        "#timestamp",
        "p_RS_R_x",
        "p_RS_R_y",
        "p_RS_R_z",
        "q_RS_w",
        "q_RS_x",
        "q_RS_y",
        "q_RS_z",
        "v_RS_R_x",
        "v_RS_R_y",
        "v_RS_R_z",
    ]
    if len(header) != 17 or [v.strip().partition(" ")[0] for v in header[:11]] != expected:
        raise ValueError("Expected EuRoC position and velocity columns")
    # Z up in the recorded frame. Map to the simulator's right-handed Y up.
    stamps, values, rotations = [], [], []
    for row in rows:
        if len(row) != 17:
            raise ValueError("Invalid reference row")
        stamps.append(int(row[0]))
        if inertial:
            rotations.append([float(q) for q in row[4:8]])
        values.append([float(row[k]) * sign for k, sign in ((1, 1), (3, 1), (2, -1), (8, 1), (10, 1), (9, -1))])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite telemetry")
    ts = np.array(stamps, dtype=np.int64)
    if len(ts) < 601 - stride or np.any(np.abs(np.diff(ts) - 5_000_000) > 50_000):
        raise ValueError("Missing or irregular 200 Hz reference samples")
    readings = torch.tensor(values, dtype=torch.float32)
    attitude = rotation_matrix(torch.tensor(rotations)) if inertial else None
    if yaw:
        # Rotate the entire training recording before deriving labels, including attitude.
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        z_up = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        y_up = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        readings = (readings.reshape(-1, 3) @ y_up.T).reshape(-1, 6)
        if attitude is not None:
            attitude = z_up @ attitude
    if stride < 1 or stride > 200 or 200 % stride:
        raise ValueError("Offset stride must divide one second")
    # Training may include offset windows, always separated by one second within a track.
    parts = [torch.arange(offset, len(ts), 200) for offset in range(0, 200, stride)]
    return tuple(
        torch.cat(group)
        for group in zip(*(_window(readings, indices, attitude) for indices in parts), strict=True)
    )


def rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    """Rotate from sensor into world coordinates using the logged w,x,y,z quaternion."""
    if not q.isfinite().all() or (q.norm(dim=1) - 1).abs().max() > 0.001:
        raise ValueError("Expected unit quaternions")
    w, x, y, z = torch.nn.functional.normalize(q, dim=1).unbind(1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        1,
    ).reshape(-1, 3, 3)


def _window(
    readings: torch.Tensor, indices: torch.Tensor, attitude: torch.Tensor | None
) -> tuple[torch.Tensor, ...]:
    track = torch.zeros(len(indices), 13)
    track[:, 0] = torch.arange(len(indices))
    track[:, 1:4] = readings[indices, :3] - readings[0, :3]
    track[:, 5:8] = readings[indices, 3:]
    sensors = torch.zeros(len(indices), 33)
    sensors[:, :3] = readings[(indices - 30).clamp_min(0), 3:]
    batch = examples(track, 1.0, sensors, motion_only=True)
    if attitude is None:
        return batch
    # Reuse the unused goal and instrument channels for observed changes in motion.
    # These vector slots rotate together with velocity in local_frame.
    x, velocity, _, _ = batch
    now = indices[1:-1]
    x[:, :9] *= 5
    x[:, 31:35] *= 5
    x[:, 9:12] = (velocity - readings[now - 80, 3:]) / 0.4
    x[:, 12:15] = (velocity - readings[now - 10, 3:]) / 0.05
    for start, lag in ((15, 30), (46, 90)):
        # Relative rotation of the vertical cancels the fixed sensor mounting offset.
        delta = attitude[now] @ attitude[now - lag].transpose(1, 2)
        x[:, start : start + 3] = 9.81 * torch.stack((delta[:, 0, 2], delta[:, 2, 2] - 1, -delta[:, 1, 2]), 1)
    return batch


TRAIN = EUROC[:3] + EUROC[5:7]
VALIDATION = (EUROC[3], EUROC[7])
TEST = (EUROC[4], *EUROC[8:])


def load_predictor(model: Path) -> tuple[nn.ModuleList, dict]:
    metadata = json.loads((model / "training.json").read_bytes())
    weights = (model / "flight.bin").read_bytes()
    nets = nn.ModuleList([expert(), expert()])
    nets.load_state_dict(torch.load(model / "flight.pt", map_location="cpu", weights_only=True))
    if (
        metadata["frame"] not in ("inertial-v1", "motion-only-v1", "intent-v3")
        or sha256(weights).hexdigest() != metadata["sha256"]
        or metadata["actions"] != ACTIONS
        or b"".join(p.detach().numpy().astype("<f4").tobytes() for p in nets.parameters()) != weights
    ):
        raise ValueError("Selected and exported flight weights differ")
    if not all(p.isfinite().all() for p in nets.parameters()):
        raise ValueError("Invalid flight weights")
    return nets, metadata


def flights(folder: Path, model: Path, names: tuple[str, ...] = EUROC, *, stride: int = 200) -> dict:
    nets, metadata = load_predictor(model)
    scores, batches = {}, []
    known = {**metadata["train"], **metadata["validation"]}
    for name in names:
        raw = (folder / (name + ".csv")).read_bytes()
        if name in known or sha256(raw).hexdigest() in known.values():
            raise ValueError("Flight used by training or checkpoint selection")
        batch = trajectory(raw, stride, inertial=metadata["frame"] == "inertial-v1")
        scores[name] = dict(sha256=sha256(raw).hexdigest(), forecast=evaluate(nets, batch))
        batches.append(batch)
    combined = tuple(torch.cat(group) for group in zip(*batches, strict=True))
    inputs = "kinematics and attitude" if metadata["frame"] == "inertial-v1" else "kinematics only"
    return dict(
        reference="EuRoC",
        inputs=inputs,
        trained=metadata["frame"],
        checkpoint=metadata["sha256"],
        actions=ACTIONS,
        flights=scores,
        combined=evaluate(nets, combined),
    )


@torch.no_grad()
def speech(archive: Path, model: Path, states_file: Path, index: Path) -> dict:
    with archive.open("rb") as handle:
        if sha256(handle.read()).hexdigest() != SPEECH_SHA:
            raise ValueError("Unrecognized speech archive")
    known = {row["sha256"] for row in json.loads(index.read_bytes())}
    identity = json.loads(states_file.read_bytes())
    meta = json.loads((model / "scores.json").read_bytes())
    if (
        identity["manifestHash"] != meta["manifest"]
        or identity["intents"] != meta["intents"]
        or meta["threshold"] != THRESHOLD
    ):
        raise ValueError("Mismatched audio classifier")
    states = prototypes(torch.tensor(identity["states"]))
    net = AudioInput()
    net.load_state_dict(torch.load(model / "input.pt", map_location="cpu", weights_only=True))
    net.eval()
    stop = identity["intents"].index("Stop")
    counts: dict[str, dict] = {}
    with ZipFile(archive) as files:
        for word in WORDS:
            batch = []
            for entry in files.infolist():
                if not entry.filename.startswith(
                    "mini_speech_commands/" + word + "/"
                ) or not entry.filename.endswith(".wav"):
                    continue
                if entry.file_size > 33000:
                    raise ValueError("Invalid WAV size")
                with wave.open(io.BytesIO(files.read(entry))) as wav:
                    if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                        raise ValueError("Unexpected encoding")
                    raw = wav.readframes(wav.getnframes())
                if sha256(raw).hexdigest() in known:
                    raise ValueError("Repeated PCM from existing dataset")
                power = spectrum(torch.from_numpy(from_pcm(raw)))
                batch.append(power[sample_frames(power)])
            if len(batch) != 1000:
                raise ValueError("Incomplete speech set")
            values = torch.cat([net(chunk)[0] for chunk in torch.stack(batch).split(64)])
            prob, raw_ids = (TEMPERATURE * values @ states.T).softmax(-1).max(-1)
            accepted = torch.where(prob >= THRESHOLD, raw_ids, 0)
            counts[word] = dict(
                total=len(batch),
                raw_stop=int((raw_ids == stop).sum()),
                accepted_stop=int((accepted == stop).sum()),
                rejected=int((accepted == 0).sum()),
                by_intent=torch.bincount(accepted, minlength=len(states)).tolist(),
            )
    hits = counts["stop"]["accepted_stop"]
    false_accepts = sum(1000 - row["rejected"] for key, row in counts.items() if key != "stop")
    return dict(
        source_sha256=SPEECH_SHA,
        threshold=THRESHOLD,
        labels=identity["intents"],
        words=counts,
        correct_stop=hits,
        stop_recall=hits / 1000,
        false_accepts=false_accepts,
        false_accept_rate=false_accepts / 7000,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["speech", "flight"])
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--test-only", action="store_true", help="Score the four reserved flight sequences")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.source == "flight":
        result = flights(args.data, args.model, TEST if args.test_only else EUROC)
    else:
        if not args.index or not args.states:
            parser.error("Speech needs --index and --states")
        result = speech(args.data, args.model, args.states, args.index)
    with args.output.open("x") as dest:
        json.dump(result, dest, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
