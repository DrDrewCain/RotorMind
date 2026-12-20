"""Validate and score the 100,000-case stress evaluation without pooling unlike tasks."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Iterator

from .flight_orders import facts

SUITES = {
    **{f"fleet{i}": ("fleet", 6000 * i, 6000) for i in range(4)},
    "labels": ("labels", 24000, 10000),
    "audio": ("audio", 34000, 23200),
    "vision": ("vision", 57200, 23040),
    "sensor": ("sensor", 80240, 17760),
    "task": ("task", 98000, 2000),
}
THRESHOLD = 0.90


def cases(path: Path, mode: str, offset: int, size: int, digest: str) -> Iterator[dict]:
    count = 0
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            json.dumps(row, allow_nan=False)
            key = row["seed"] - 1_000_000 if mode in ("fleet", "labels") else row["case"]
            if (
                type(key) is not int
                or key != offset + count
                or row["mode"] != mode
                or count >= size
                or isinstance(row.get("error"), str)
                or (mode == "fleet" and row["digest"] != digest)
            ):
                raise ValueError(f"Invalid or repeated case in {path.name} at {count}")
            count += 1
            yield row
    if count != size:
        raise ValueError(f"Incomplete {path.name}")


def rate(hits: int, n: int) -> dict:
    if not 0 <= hits <= n:
        raise ValueError("Invalid numerator")
    return dict(correct=hits, total=n, rate=hits / n if n else None, passed=n > 0 and hits / n >= THRESHOLD)


def dot(values: list, weights: list) -> float:
    return math.fsum(a * b for a, b in zip(values, weights, strict=True))


def order_scores(row: dict, model: dict, counts: Counter, errors: Counter) -> None:
    decisions = {d["id"]: d for d in row["decisions"]}
    for order in row["orders"]:
        options = order["options"]
        d = decisions.get(order["id"])
        if not options or not d or abs(order["at"] - d["at"]) > 0.001:
            counts["deferred_or_unavailable"] += 1
            continue
        if len(options) > 1:
            counts["multiple"] += 1
            best = min(
                options, key=lambda o: dot([o[k] for k in ("seconds", "energy", "wind", "load")], model["rank"])
            )
            counts["dispatch"] += best["id"] == d["vehicle"]
            counts["nearest"] += min(options, key=lambda o: o["distance"])["id"] == d["vehicle"]
        q = d["quote"]
        if not q or not d["outcome"]:
            continue
        pickup, drop = q["legs"]
        x = facts(
            q["seconds"],
            q["energy"],
            pickup["length"],
            drop["length"],
            round(pickup["climb"] + drop["climb"]),
            d["payload"],
            round(d["wind"]) if row["weather"] else 0.0,
        )
        counts["delivered_with_quote"] += 1
        both = True
        for name, actual, coeff in zip(("seconds", "energy"), d["outcome"], model["calibration"], strict=True):
            estimate = q[name] * (1 + max(-0.4, min(0.4, dot(x, coeff))))
            error = abs(estimate - actual)
            errors[name] += error
            hits = error <= 0.1 * actual
            counts[name] += hits
            both &= hits
        counts["both"] += both


def score(folder: Path, training: Path, archive: Path | None = None) -> dict:
    meta = json.loads(training.read_bytes())
    if (
        meta["frame"] != "intent-v3"
        or sha256(training.with_name("flight.bin").read_bytes()).hexdigest() != meta["sha256"]
    ):
        raise ValueError("Expected the same guided checkpoint")
    totals: Counter = Counter()
    hits: Counter = Counter()
    sums: Counter = Counter()
    orders: Counter = Counter()
    counts: Counter = Counter()
    audit: Counter = Counter()
    sources: dict[str, set] = defaultdict(set)
    files = {}
    for group in ("all", "moving", "changed", "starting", "stopping", "turning"):
        totals[f"flight.{group}"] = totals[f"within_metre.{group}"] = 0

    def add(key: str, hit: int, n: int = 1) -> None:
        if not 0 <= hit <= n:
            raise ValueError("Invalid case count")
        hits[key] += int(hit)
        totals[key] += n

    for name, (mode, offset, size) in SUITES.items():
        path = folder / (name + ".jsonl")
        files[path.name] = sha256(path.read_bytes()).hexdigest()
        for r in cases(path, mode, offset, size, meta["sha256"]):
            counts[mode] += 1
            if mode == "fleet":
                if r["scores"]["all"][0] != 44 or r["audit"]["ticks"] != 2700:
                    raise ValueError("Truncated simulation")
                for k, (n, correct, near) in r["scores"].items():
                    add("flight." + k, correct, n)
                    add("within_metre." + k, near, n)
                n, correct, _ = r["scores"]["all"]
                add("environment." + r["kind"], correct, n)
                add("weather." + str(r["weather"]), correct, n)
                audit.update({k: v for k, v in r["audit"].items() if k != "largestMissMetres"})
                order_scores(r, meta["orders"], orders, sums)
            elif mode == "labels":
                valid = r["observed"] is None if r["invalid"] else r["observed"] == r["id"]
                add("label.reject_corrupt" if r["invalid"] else "label.valid", valid)
            elif mode == "audio":
                sources[mode].add(r["clip"])
                target = r["expected"]
                if target:
                    add("speech.top1", r["raw"] == target)
                    add("speech.accept_correct", r["predicted"] == target)
                    add(f"speech.snr{r['snr']}", r["predicted"] == target)
                else:
                    add("speech.reject_unknown", r["predicted"] == 0)
            elif mode == "vision":
                if not 1 <= r["rank"] <= 64:
                    raise ValueError("Invalid retrieval rank")
                sources[mode].add((r["city"], r["pose"], r["face"]))
                add("retrieval.top1", r["rank"] == 1)
                add("retrieval.top5", r["rank"] <= 5)
                add("retrieval." + r["city"], r["rank"] == 1)
            elif mode == "sensor":
                source = r["source"]
                sources[source].add(r["start"])
                counts[source] += 1
                if source == "sonar":
                    add("sonar.action", r["correct"], r["frames"])
                    counts["sonar_frozen_hits"] += r["frozen"]
                # modality_cases already divides each window by its transition count.
                for key in ("error", "frozen_error", "hold_error"):
                    sums[source + "." + key] += r[key]
            else:
                sources[mode].add(r["input"])
                add("task.novel" if r["paraphrase"] else "task.familiar", r["predicted"] == r["label"])
    if len(sources["task"]) != counts["task"] or counts["sonar"] != 8880 or counts["wrench"] != 8880:
        raise ValueError("Invalid task or replay coverage")
    add("dispatch.agreement", orders["dispatch"], orders["multiple"])
    for k in ("completed", "onTarget", "withinDeadline"):
        add("controller." + k, audit[k], audit["orders"])
    for k in ("seconds", "energy", "both"):
        add("within_10pct." + k, orders[k], orders["delivered_with_quote"])
    scores = {key: rate(hits[key], n) for key, n in totals.items()}
    failures = [k for k, v in scores.items() if not v["passed"]]
    errors = {
        k: val / (counts[k.split(".")[0]] if "." in k else orders["delivered_with_quote"])
        for k, val in sums.items()
    }
    if archive:
        with gzip.open(archive, "xb", compresslevel=5) as out:
            for key, digest in files.items():
                raw = (folder / key).read_bytes()
                if sha256(raw).hexdigest() != digest:
                    raise ValueError("Source changed during scoring")
                out.write(raw)
    return dict(
        cases=sum(counts[k] for k in ("fleet", "labels", "audio", "vision", "sensor", "task")),
        counts=counts,
        distinct_inputs={k: len(v) for k, v in sources.items()},
        fleet_audit=audit,
        orders=orders,
        accuracy=scores,
        mean_absolute_error=errors,
        files=files,
        guided_flight=meta["sha256"],
        threshold=THRESHOLD,
        failed=failures,
        passed=not failures,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    result = score(args.folder, args.training, args.archive)
    with args.output.open("x") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
    if args.require_pass and not result["passed"]:
        raise SystemExit(1)
