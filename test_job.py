"""Test the container command with a fake server and known measurements."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from job import build

FAKE = """
import sys, json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer

if sys.argv[1] == 'serve':
    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == '/health' else 404)
            self.end_headers()
    HTTPServer(('127.0.0.1',8000),Health).serve_forever()
else:
    def get(key):
        return sys.argv[sys.argv.index(key)+1]
    assert sys.argv[1:3] == ['bench','serve']
    c=int(get('--max-concurrency'))
    payload = dict(completed=int(get('--num-prompts')),output_throughput=c*2,
                   p99_ttft_ms=1200 if c>16 else 100, p99_tpot_ms=8)
    (Path(get('--result-dir'))/get('--result-filename')).write_text(json.dumps(payload))
"""


class Job(unittest.TestCase):
    def test_isolated_localhost(self):
        with tempfile.TemporaryDirectory() as temp:
            exe = Path(temp)/"vllm"
            exe.write_text("#!" + sys.executable + "\n" + FAKE)
            exe.chmod(0o700)
            spec = build(True,128)["ops"][0]["args"]
            result = subprocess.run([sys.executable]+spec["cmd"],cwd=temp,
                                    env={"PATH":temp+":"+os.defpath},text=True,
                                    stdout=subprocess.PIPE, check=True, timeout=45)
            rows = [json.loads(s.split(" ",1)[1]) for s in result.stdout.splitlines() if s.startswith("SWEEP_RESULT ")]
            self.assertEqual([r["mode"] for r in rows],["descending","fail_fast","full"])
            self.assertEqual([r["concurrency"] for r in rows],[16,16,16])
            self.assertEqual([len(r["trials"]) for r in rows],[10,22,30])
            self.assertTrue(all(r["output"]==128 for r in rows))
