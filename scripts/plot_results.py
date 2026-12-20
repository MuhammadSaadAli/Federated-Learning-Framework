"""Plots test accuracy and loss from results/node_*.csv."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to file, works without a display
import matplotlib.pyplot as plt

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
files = sorted(out.glob("node_*.csv"), key=lambda f: int(f.stem.split("_")[1]))
if not files:
    sys.exit(f"No results in {out}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
panels = [("round", "accuracy", "Test accuracy per round"),
          ("round", "loss", "Test loss per round"),
          ("seconds", "accuracy", "Test accuracy over time")]
for f in files:
    rows = list(csv.DictReader(f.open()))
    for ax, (x, y, title) in zip(axes, panels):
        ax.plot([float(r[x]) for r in rows], [float(r[y]) for r in rows],
                marker="o", label=f.stem)
        ax.set(xlabel=x, ylabel=y, title=title)
        ax.grid(alpha=0.3)
axes[0].legend()
fig.tight_layout()
fig.savefig(out / "results.png", dpi=150)
print("Saved", out / "results.png")
