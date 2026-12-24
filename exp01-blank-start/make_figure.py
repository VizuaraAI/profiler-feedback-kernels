"""The review's one figure: verified speed-up against dollars per task, from summary.json. Turn 4 of each line is the loop's value
at that turn, and the re-timed values are in summary.json. Bands are the range over the 4B seeds.

    python3 make_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
s = json.loads((HERE / "summary.json").read_text())
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
LINES = [("4B/F0", "#2a78d6", "o", "4B, F0"), ("4B/F2_raw", "#eb6834", "s", "4B, F2 raw"), ("4B/F2_processed", "#1baf7a", "^", "4B, F2 processed"),
         ("Sonnet/F0", "#2a78d6", "o", "Sonnet 5.5, F0"), ("Sonnet/F2_processed", "#1baf7a", "^", "Sonnet 5.5, F2 processed")]
fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for key, color, marker, label in LINES:
    seeds = list(s["table"][key]["by_seed"].values())
    n = len(seeds[0]["turns"])
    xs = [sum(x["turns"][t]["cum_usd_per_task"] for x in seeds) / len(seeds) for t in range(n)]
    ys = [sum(x["turns"][t]["G_loop"] for x in seeds) / len(seeds) for t in range(n)]
    lo = [min(x["turns"][t]["G_loop"] for x in seeds) for t in range(n)]
    hi = [max(x["turns"][t]["G_loop"] for x in seeds) for t in range(n)]
    dash = "-" if key.startswith("Sonnet") else "--"
    ax.plot(xs, ys, dash, color=color, marker=marker, markersize=8, linewidth=2, label=label, markeredgecolor=SURFACE, markeredgewidth=1)
    if len(seeds) > 1:
        ax.fill_between(xs, lo, hi, color=color, alpha=0.15, linewidth=0)
ax.set_xscale("log")
ax.set_xlabel("Cumulative dollars per task at list rates (log scale)", color=MUTED)
ax.set_ylabel("Geometric mean of best verified speed-up", color=MUTED)
ax.set_title("Neither model moved with feedback on these ten tasks", color=INK, loc="left", fontsize=13)
ax.grid(True, color="#e6e5e0", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#c9c8c2")
ax.tick_params(colors=MUTED)
ax.set_ylim(0.9, 2.0)
ax.annotate("Sonnet 5.5, loop values; re-timed 1.76 and 1.75", xy=(0.02, 1.86), color=INK, fontsize=10)
ax.annotate("All three 4B lines at 1.00: 3 verified kernels in 360", xy=(0.0046, 1.06), color=INK, fontsize=10)
ax.legend(frameon=False, fontsize=9, loc="center right", labelcolor=MUTED)
fig.tight_layout()
fig.savefig(HERE / "figure_speedup_vs_cost.png", dpi=160, facecolor=SURFACE)
print("written")
