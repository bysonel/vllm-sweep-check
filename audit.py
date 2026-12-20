"""Independent review with SQLite. Supply --raw to cross-check each original JSON file."""
import argparse
import json
import sqlite3
from pathlib import Path
import sys

if sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from sweep import load, matrix, totals, LIMITS

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("csv", type=Path)
p.add_argument("--raw", type=Path)
p.add_argument("--export", type=Path)
args = p.parse_args()
groups = load(args.csv)
db = sqlite3.connect(":memory:")
db.execute("create table runs (file, c, rep, done, speed, ttft, tpot, tokens)")
keys = ["completed", "output_throughput", "p99_ttft_ms", "p99_tpot_ms", "total_output_tokens"]
for name, group in groups.items():
    if args.raw:
        points = json.loads((args.raw / name).read_text())["points"]
        source = {(point["concurrency"], i): row for point in points for i,row in enumerate(point["reps"],1)}
        assert len(source) == sum(map(len, group.values()))
    for c, rows in group.items():
        for i, row in enumerate(rows,1):
            values = [float(row[k]) for k in keys]
            if args.raw:
                assert values == [source[c,i][k] for k in keys]
            db.execute("insert into runs values (?,?,?,?,?,?,?,?)", [name,c,i]+values)

assert db.execute("select count(*), count(distinct file), sum(done=0) from runs").fetchone() == (5610,93,105)
print("93 source files, 5610 runs, 105 with no completions. Raw JSON checks:", bool(args.raw))
cases = []
for skip in (False,True):
    view = {name:{c:rows[int(skip):] for c,rows in group.items()} for name,group in groups.items()}
    for first,per in LIMITS:
        best = dict(db.execute("""
            with valid as (
                select file, c, min(speed) as floor from runs where rep > ?
                group by file,c having max(ttft) <= ? and max(tpot) <= ?
                and min(done) = max(16,8*c) and max(done) = max(16,8*c) and min(speed)>0
            ), ranked as (
                select file,c,row_number() over(partition by file order by floor desc,c asc) as place from valid
            ) select file,c from ranked where place=1
            """,(int(skip),first,per)))
        for reverse in (False,True):
            rows = list(matrix(view,(first,per),reverse))
            for r in rows:
                for policy in ("full","fail_fast","descending","adaptive"):
                    assert r[policy]["choice"] == best.get(r["file"])
            t = totals(rows)
            diff = 100*(1-t["descending"]["seconds"]/t["fail_fast"]["seconds"])
            print(first,per,"omit first",skip,"reverse",reverse,"saved %.2f%%"%diff,
                  "one-pass disagreements",t["once"]["mismatches"])
            cases.append(dict(first=first,per=per,skip=skip,reverse=reverse,rows=rows))

main = cases[0]["rows"]
assert totals(main)["once"]["mismatches"] == 88
for batch in (main, [r for r in main if "4090" in r["gpu"]]):
    t = totals(batch)
    assert t["descending"]["seconds"] < t["fail_fast"]["seconds"] * (0.9 if batch is main else 1)
    assert t["descending"]["runs"] < t["fail_fast"]["runs"] * 0.9
    print(len(batch),t["fail_fast"],t["descending"])
if args.export:
    args.export.write_text(json.dumps(cases,separators=(",",":")))
