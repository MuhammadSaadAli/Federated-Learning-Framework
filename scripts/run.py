"""Starts every node as its own process on localhost, then plots the results.

Usage: python scripts/run.py [config/config.json]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

config_path = sys.argv[1] if len(sys.argv) > 1 else "config/config.json"
cfg = json.loads(Path(config_path).read_text())

# Star has one extra node (the server, id 0)
count = cfg["num_clients"] + (1 if cfg["topology"] == "star" else 0)

# Remove old logs so they do not end up in the new plot
for old in Path(cfg["output_dir"]).glob("node_*.csv"):
    old.unlink()

procs = [subprocess.Popen(["./build/fl_sim", config_path, str(i)]) for i in range(count)]
try:
    # If one node crashes, stop the others instead of hanging
    while any(p.poll() is None for p in procs):
        if any(p.poll() not in (None, 0) for p in procs):
            sys.exit("A node failed, see the error above")
        time.sleep(1)
    if any(p.returncode != 0 for p in procs):
        sys.exit("A node failed, see the error above")
finally:
    for p in procs:
        if p.poll() is None:
            p.kill()

subprocess.run([sys.executable, "scripts/plot_results.py", cfg["output_dir"]], check=True)
