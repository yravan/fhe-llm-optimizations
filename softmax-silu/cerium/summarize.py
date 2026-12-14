"""Variant directory -> result.json: block seconds, bootstraps, peak memory, per-stage wall seconds, GPU.
  python summarize.py <variant_dir> [<machine_dir>]   (machine_dir: timed_run.sh output with machine.json)
"""
import csv
import json
import re
import sys
from pathlib import Path

V = Path(sys.argv[1])
machine_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else V / "machine"
result = {"variant": V.name, "spec": {}}
for line in (V / "variant.env").read_text().splitlines():
    if "=" in line and not line.lstrip().startswith("#"):
        key, value = line.split("=", 1)
        result["spec"][key.strip()] = value.split("#")[0].strip().strip('"')

stages = {}
for line in (V / "stage-times.tsv").read_text().split("\n"):
    if line.strip():
        step, seconds = line.split()
        stages[step] = int(seconds)  # a re-run step keeps its latest time
result["stage_seconds"] = stages

log = (V / "runner.log").read_text(errors="replace") if (V / "runner.log").exists() else ""
times_ms = [int(x) for x in re.findall(r"Average Execution Time = (\d+) milliseconds", log)]
result["block_seconds"] = times_ms[-1] / 1000 if times_ms else None
result["block_seconds_all"] = [t / 1000 for t in times_ms]

def bootstraps(function, memo={}):
    """Bootstrap calls made by one call of <function>, following its call records (.function_name: f(...))."""
    if function.startswith("bootstrap_"):
        return 1
    if function not in memo:
        ll = V / "outputs" / function / "partition_0" / "ll.functions"
        callees = re.findall(r"\.function_name: (\w+)", ll.read_text()) if ll.exists() else []
        memo[function] = sum(bootstraps(callee) for callee in callees)
    return memo[function]


if (V / "outputs" / "llama_1gpu_1blocks").exists():
    result["bootstraps"] = bootstraps("llama_1gpu_1blocks")

if (V / "device-memory.csv").exists():
    used = [int(row[1]) for row in csv.reader(open(V / "device-memory.csv")) if len(row) > 1 and row[1].strip().isdigit()]
    result["peak_gpu_mib_sampled"] = max(used) if used else None
if (V / "runner.time").exists():
    rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", (V / "runner.time").read_text())
    result["peak_host_rss_gib"] = round(int(rss.group(1)) / 2**20, 1) if rss else None
if (V / "gpus.txt").exists():
    result["gpu"] = (V / "gpus.txt").read_text().strip()
if (machine_dir / "machine.json").exists():
    result["machine"] = json.loads((machine_dir / "machine.json").read_text())
if (V / "sizes.txt").exists():
    result["sizes"] = (V / "sizes.txt").read_text().strip().splitlines()

(V / "result.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
