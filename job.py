"""Print a self-contained Nosana job. This command does not submit it."""
import argparse
import json
from pathlib import Path

IMAGE = "docker.io/vllm/vllm-openai@sha256:0dc46f74eb0e630675d83101dc66c6441c4475cceedcf9235ee42b87c3affd23"
MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
REVISION = "b25037543e9394b818fdfca67ab2a00ecc7dd641"

RUN = """
import json, os, subprocess, sys, tempfile, time, urllib.request
with tempfile.TemporaryDirectory() as temp:
    os.chdir(temp)
    for name, src in sources.items():
        with open(name, 'w') as file:
            file.write(src)
    sys.path.insert(0, temp)
    import bench
    server = subprocess.Popen(['vllm', 'serve', model, '--revision', revision,
        '--host', '127.0.0.1', '--port', '8000', '--max-model-len', '2048',
        '--no-enable-prefix-caching'])
    try:
        stop = time.monotonic()+900
        while time.monotonic() < stop:
            if server.poll() is not None:
                raise RuntimeError('Server exited during startup')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3) as health:
                    if health.status == 200:
                        break
            except OSError:
                time.sleep(3)
        else:
            raise TimeoutError('Server readiness timed out')
        for policy in policies:
            args = bench.parse(['--run','--model',model,'--policy',policy,'--output',str(length)])
            start = time.monotonic()
            result = bench.execute(args)
            result.update(seconds=time.monotonic()-start, output=length, revision=revision)
            print('SWEEP_RESULT', json.dumps(result), flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
"""


def build(reverse=False, length=256, policy=None):
    sources = {name:Path(__file__).with_name(name).read_text() for name in ("bench.py","sweep.py")}
    policies = ["full","fail_fast","descending"]
    if policy:
        policies = [policy]
    if reverse:
        policies.reverse()
    setup = f"sources={sources!r}\nmodel={MODEL!r}\nrevision={REVISION!r}\npolicies={policies!r}\nlength={length!r}\n"
    return {"version":"0.1","type":"container","ops":[{
        "id":"sweep", "type":"container/run",
        "args":{"image":IMAGE,"gpu":True,"shm_size":"8g",
                "entrypoint":["python3"],"cmd":["-c",setup+RUN]}}]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--output", type=int, choices=(128,256),default=256)
    p.add_argument("--policy", choices=("full","fail_fast","descending"))
    args = p.parse_args()
    print(json.dumps(build(args.reverse,args.output,args.policy)))
