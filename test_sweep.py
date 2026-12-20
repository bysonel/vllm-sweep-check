import itertools
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import bench
import sweep


class Tests(unittest.TestCase):
    def test_exhaustive(self):
        for values in itertools.product((0, 1, 2), repeat=6):
            seq = [values[:3], values[3:]]
            floors = list(map(min, seq))
            best = floors.index(max(floors)) + 1 if max(floors) else None
            for mode in ("full", "descending", "adaptive", "fail_fast"):
                def measure(c, i):
                    rate = seq[c-1][i]
                    return bool(rate), rate, 10, 1
                self.assertEqual(sweep.choose([1, 2], 3, measure, mode=mode), best)

    def test_limits(self):
        ok = (True, 100, 1000, 50)
        for row in [(False, 100, 1000, 50), (True,100,1001,50),
                    (True,100,1000,51), (True,float("nan"),1000,50)]:
            self.assertIsNone(sweep.choose([1], 2, lambda c,i: row if i else ok))
        self.assertEqual(sweep.choose([1], 2, lambda c,i: ok), 1)

    def test_plan(self):
        plan = bench.plan([1,8,16], 5, 1234)
        self.assertEqual(len(set(itertools.chain(*plan.values()))), 18)
        for bad in (([1,1],2,7),([1],-1,20),([1],2,2**31-1)):
            with self.assertRaises(ValueError):
                bench.plan(*bad)
        self.assertFalse(bench.parse(["--model","example"]).run)

    def test_incomplete(self):
        self.assertFalse(bench.read_result(dict(completed=15),1)[0])
        with self.assertRaises(KeyError):
            bench.read_result(dict(completed=16),1)
        with self.assertRaises(ValueError):
            bench.read_result(dict(completed=16,output_throughput=2,p99_ttft_ms=-1,p99_tpot_ms=2),1)

    def test_adapter(self):
        observed = set()
        def cli(cmd, **kwargs):
            def option(key):
                return cmd[cmd.index(key)+1]
            self.assertEqual(cmd[:3], ["vllm","bench","serve"])
            self.assertNotIn(option("--seed"), observed)
            observed.add(option("--seed"))
            c = int(option("--max-concurrency"))
            output = Path(option("--result-dir")) / option("--result-filename")
            output.write_text(json.dumps(dict(completed=int(option("--num-prompts")),
                output_throughput=c * 10, p99_ttft_ms=50, p99_tpot_ms=5)))
        with patch.object(bench.subprocess,"run",side_effect=cli):
            out = bench.execute(bench.parse(["--model","fixture","--run","--levels","1","4","8"]))
        self.assertEqual(out["concurrency"],8)
        self.assertEqual(len(observed),10)
        self.assertEqual(len(out["trials"]),7)

    def test_digest(self):
        with self.assertRaises(ValueError):
            sweep.load(Path(__file__))
