"""Print a plan by default. --run uses a local vLLM server that you already started."""
import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import sys

if sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from sweep import choose


def plan(settings, repeats, seed):
    if not settings or len(set(settings)) != len(settings):
        raise ValueError("Specify distinct concurrency levels")
    if not 1 <= repeats <= 100 or not all(1 <= x <= 4096 for x in settings):
        raise ValueError("Invalid repeats or concurrency")
    if seed < 0 or seed + (1 + repeats) * len(settings) > 2**31:
        raise ValueError("Invalid seed range")
    return {c: [seed + i * (repeats+1) + k for k in range(repeats+1)]
            for i, c in enumerate(sorted(settings, reverse=True))}


def read_result(row, c):
    if row["completed"] != max(16, c * 8) or row.get("failed", 0):
        return False, 0, 0, 0
    values = [float(row[k]) for k in ("output_throughput", "p99_ttft_ms", "p99_tpot_ms")]
    if values[0] <= 0 or not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("Invalid benchmark metrics")
    return True, *values


def command(model, c, seed, output, folder):
    return ["vllm", "bench", "serve", "--model", model,
            "--base-url", "http://127.0.0.1:8000", "--dataset-name", "random",
            "--random-input-len", "512", "--random-output-len", str(output),
            "--num-prompts", str(max(16, c * 8)), "--max-concurrency", str(c),
            "--seed", str(seed), "--temperature", "0", "--ignore-eos",
            "--percentile-metrics", "ttft,tpot", "--metric-percentiles", "99",
            "--save-result", "--result-dir", str(folder), "--result-filename", "result.json"]


def probe(model, c, seed, output):
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(command(model, c, seed, output, folder), check=True, timeout=1800)
        return read_result(json.loads((Path(folder) / "result.json").read_text()), c)


def execute(args):
    if min(args.first_ms, args.token_ms) <= 0:
        raise ValueError("Positive latency thresholds required")
    seeds = plan(args.levels, args.repeats, args.seed)
    if not args.run:
        return dict(mode="plan", seeds=seeds, first_seed_is_warmup=True,
                    example=command(args.model, max(seeds), args.seed, args.output, "."))
    records = []

    def measure(c, i):
        if i == 0 and not probe(args.model, c, seeds[c][0], args.output)[0]:
            raise RuntimeError("Warmup failed")
        seed = seeds[c][i+1]
        observation = probe(args.model, c, seed, args.output)
        records.append(dict(concurrency=c, seed=seed, metrics=observation))
        return observation

    winner = choose(args.levels, args.repeats, measure,
                    (args.first_ms, args.token_ms), args.policy)
    return dict(mode=args.policy, model=args.model, concurrency=winner, trials=records)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--levels", nargs="+", type=int, default=[1, 4, 8, 16, 32, 64])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--first-ms", type=int, default=1000)
    p.add_argument("--token-ms", type=int, default=50)
    p.add_argument("--output", type=int, choices=(128, 256), default=256)
    p.add_argument("--policy", choices=("full", "descending", "fail_fast"), default="descending")
    p.add_argument("--run", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(execute(parse()), indent=2))
