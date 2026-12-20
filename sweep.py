"""Choose a vLLM concurrency by the lowest observed throughput on a fixed test suite."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

SOURCE = "https://huggingface.co/datasets/Scherm-AI/onprem-llm-benchmark/resolve/4e1af6465e0ad46bc2469c1aa0afdb3d80adbd9e/data/raw/full_raw_serving.csv"
DIGEST = "347a80581085eb9b4e9d36d70f3f8911e97174b267525c69d50d5631e62f197e"
LIMITS = [(1000, 50), (500, 25), (2000, 100)]
MODES = ("full", "fail_fast", "descending", "once", "adaptive")


def choose(settings, repeats, measure, limits=LIMITS[0], mode="adaptive"):
    """measure(concurrency, zero_based_repeat) returns (complete, tokens/s, TTFT, TPOT)."""
    if mode not in MODES or repeats < 1 or any(c < 1 for c in settings):
        raise ValueError("Invalid plan")
    if len(limits) != 2 or not all(math.isfinite(x) and x > 0 for x in limits):
        raise ValueError("Invalid latency threshold")
    remaining = {c: (math.inf, -c) for c in settings}
    index = defaultdict(int)
    winner = (0, 0)
    while remaining:
        if mode == "adaptive":
            c = max(remaining, key=remaining.get)
        else:
            c = max(remaining)
        ok, speed, first, per = measure(c, index[c])
        index[c] += 1
        valid = (ok and all(math.isfinite(x) and x >= 0 for x in (speed, first, per))
                 and speed > 0 and first <= limits[0] and per <= limits[1])
        ceiling = min(remaining[c], (speed, -c)) if valid else (0, 0)
        remaining[c] = ceiling
        if index[c] == repeats or mode == "once":
            winner = max(winner, ceiling)
            del remaining[c]
            if mode == "adaptive" and winner >= max(remaining.values(), default=(0, 0)):
                break
        elif (not valid and mode != "full") or (mode == "descending" and ceiling <= winner):
            del remaining[c]
    return -winner[1] or None


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Input does not match the pinned CSV")
    data = defaultdict(lambda: defaultdict(list))
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["metric_family"] == "serving_per_rep":
                data[row["source_file"]][int(row["concurrency"])].append(row)
    for group in data.values():
        n = int(next(iter(group.values()))[0]["n_reps"])
        for rows in group.values():
            rows.sort(key=lambda r: int(r["rep_index"]))
            if [int(r["rep_index"]) for r in rows] != list(range(1, n+1)):
                raise ValueError("Incomplete repeat series")
    return data


def replay(group, limits, reverse, mode):
    trace = []
    seconds = 0.0
    missing = 0

    def read(c, i):
        nonlocal seconds, missing
        r = group[c][-i-1 if reverse else i]
        rate = float(r["output_throughput"])
        first, per = float(r["p99_ttft_ms"]), float(r["p99_tpot_ms"])
        ok = int(r["completed"]) == max(16, 8*c)
        if rate > 0:
            seconds += int(r["total_output_tokens"]) / rate
        else:
            missing += 1
        trace.append(c)
        return ok, rate, first, per

    result = choose(group.keys(), len(next(iter(group.values()))), read, limits, mode)
    return dict(choice=result, runs=len(trace), seconds=seconds, untimed=missing)


def matrix(groups, limits, reverse):
    for name, group in sorted(groups.items()):
        r = next(iter(group.values()))[0]
        yield dict(file=name, gpu=r["gpu_name"], model=r["model"], length=int(r["output_len"]),
                   tp=int(r["tensor_parallel"]), repeats=int(r["n_reps"]),
                   **{m: replay(group, limits, reverse, m) for m in MODES})


def totals(rows):
    return {m: dict(runs=sum(r[m]["runs"] for r in rows),
                    seconds=round(sum(r[m]["seconds"] for r in rows), 3),
                    untimed=sum(r[m]["untimed"] for r in rows),
                    mismatches=sum(r[m]["choice"] != r["full"]["choice"] for r in rows))
            for m in MODES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    data = load(args.data)
    cases = []
    for limits in LIMITS:
        for reverse in (False, True):
            rows = list(matrix(data, limits, reverse))
            t = totals(rows)
            if any(t[m]["mismatches"] for m in ("adaptive", "descending", "fail_fast")):
                raise RuntimeError("Decision mismatch")
            print(limits, "reverse" if reverse else "forward", len(rows), "sweeps")
            for key in MODES:
                print(key, t[key])
            cases.append(dict(limits=limits, reverse=reverse, totals=t, rows=rows))
    if args.report:
        args.report.write_text(json.dumps(cases, separators=(",", ":")))


if __name__ == "__main__":
    main()
