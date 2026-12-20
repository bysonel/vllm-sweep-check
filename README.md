# vLLM Sweep Check

Which concurrency setting wins if every repeat must pass and the slowest repeat determines the score? Open [Sweep-Check.html](Sweep-Check.html) in a browser. It works offline. Try RTX 4090 and exclude the first recorded trial. The one-trial shortcut changes five decisions out of ten even after that exclusion.

## Reproduce the comparison

Use Python 3.11 or newer. The replay uses the standard library. The commands below fetch the pinned public dataset and run both the scheduler and an independent SQLite check.

```sh
curl -fsSL https://huggingface.co/datasets/Scherm-AI/onprem-llm-benchmark/resolve/4e1af6465e0ad46bc2469c1aa0afdb3d80adbd9e/data/raw/full_raw_serving.csv -o runs.csv
python3 sweep.py runs.csv
python3 audit.py runs.csv
python3 -m unittest discover -s . -p test_sweep.py
```

With a full checkout of that dataset, add `--raw /path/to/checkout` to the audit command. The audit checks completed requests, token totals, throughput and both latency metrics against all 93 original JSON files.

The default limits are 1,000 ms for p99 time to first token and 50 ms for p99 time per output token. A trial must also complete all requested prompts. The candidate with the highest minimum output tokens per second wins. Ties favor the smaller concurrency. An empty result means no candidate qualified. This rule suits a fixed acceptance suite. A single outlier can disqualify an otherwise useful setting.

For a fixed trace, adding a trial can only lower a candidate's minimum or leave it unchanged. Once the candidate cannot beat a fully tested winner, its remaining trials cannot change the decision. The descending policy scans larger concurrency levels first. The adaptive policy visits the candidate with the highest remaining upper bound. Both used 1,614 trials in the default replay. Stopping only on latency or completion failures used 3,193.

The replay estimates measurement time from output tokens divided by output tokens per second. All 105 zero-completion trials count as failures in the full sweep. Their durations are unknown. Both early stopping policies encounter 21 such failures. Each source file gets one decision. Some files share hardware and model settings. A live server may respond differently when the order changes.

## Prepare a Nosana trial

```sh
python3 bench.py --model Qwen/Qwen2.5-7B-Instruct-AWQ
python3 job.py --output 128 > forward.json
python3 job.py --reverse --output 128 > reverse.json
```

These commands print plans and never submit a job. The default plan uses distinct seeds for warmups and repeats. Each policy reuses the same planned seeds for comparison. The generated job starts a local vLLM server, waits for readiness and runs three policies in sequence. The image digest pins vLLM 0.17.1. The JSON contains the two Python source files as plain text. The job prints one SWEEP_RESULT record per policy. Logs and model downloads require a suitable host environment. Check the host time limit and storage before scheduling.

The job definition passed local validation with @nosana/types 3.2.4. The container command ran against a stand-in for the vLLM executable in an isolated Linux test. To repeat that test, run `python3 -m unittest test_job` in a disposable container with port 8000 free. No Nosana GPU job has run. Actual server startup, host compatibility, output collection and billing remain unverified.

## Data and prior work

The replay uses transformed measurements from [Scherm-AI, On-prem LLM benchmark](https://huggingface.co/datasets/Scherm-AI/onprem-llm-benchmark/tree/4e1af6465e0ad46bc2469c1aa0afdb3d80adbd9e), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo aggregates and reorders records, applies thresholds and compares stopping rules. The [published runner](https://huggingface.co/datasets/Scherm-AI/onprem-llm-benchmark/blob/4e1af6465e0ad46bc2469c1aa0afdb3d80adbd9e/scripts/runners/run_serving.py) uses the same seed for warmup and the first measured trial. [vLLM issue 52884](https://github.com/vllm-project/vllm/issues/52884) discusses prefix reuse. The replay cannot isolate a cache effect.
