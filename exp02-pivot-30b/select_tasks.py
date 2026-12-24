"""Apply the rule's task selection to results/screen.json and the controls in results/probe_controls_screen.json if present, and write
selected_tasks.json. Uses reference times only. No model output exists when this runs.

    python3 select_tasks.py screen         the top of the ranking with no control filter, as selected_tasks_screen.json (the list the probe checks)
    python3 select_tasks.py final          drop tasks whose wrapper fails C1 or C3 in results/probe_a.json, then write selected_tasks.json
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PEAK = 3.35e12
FAMILIES = [("activations", 19, 32), ("norms", 33, 39), ("reductions", 47, 53), ("cumulative", 89, 93), ("losses", 94, 100)]


def family(name):
    n = int(re.match(r"level1__(\d+)_", name).group(1))
    return next((f for f, a, b in FAMILIES if a <= n <= b), "other")


def ranking():
    s = json.loads((HERE / "results" / "screen.json").read_text())
    rows = []
    for name, r in s.items():
        if r.get("error") or "base_ms" not in r:
            rows.append(dict(task=name, kept=False, why="screen failed"))
            continue
        floor = (r["input_bytes"] + r["output_bytes"]) / PEAK * 1e3
        h = r["base_ms"] / floor
        why = None
        if r["base_ms"] < 1.0:
            why = "base_ms below 1"
        elif h < 3:
            why = "headroom below 3"
        elif any(d != "torch.float32" for d in r["dtypes"]):
            why = "not FP32 only"
        rows.append(dict(task=name, base_ms=r["base_ms"], floor_ms=floor, headroom=h, family=family(name), kept=why is None, why=why))
    return sorted(rows, key=lambda x: -(x.get("headroom") or 0))


def walk(rows, dropped=()):
    out, counts = [], {}
    for r in rows:
        if not r["kept"] or r["task"] in dropped or counts.get(r["family"], 0) >= 2:
            continue
        counts[r["family"]] = counts.get(r["family"], 0) + 1
        out.append(r["task"])
        if len(out) == 8:
            break
    return out


rows = ranking()
(HERE / "results" / "screen_ranked.json").write_text(json.dumps(rows, indent=1))
for r in rows:
    print(r["task"][8:40], round(r.get("base_ms", -1), 3), round(r.get("floor_ms", -1), 3), round(r.get("headroom", -1), 1), r.get("family"), r["kept"], r["why"])
if sys.argv[1] == "screen":
    # one reserve per family, so a task dropped by a control can be replaced without a second probe
    ok = [r["task"] for r in rows if r["kept"]][:14]
    (HERE / "selected_tasks_screen.json").write_text(json.dumps(ok, indent=1))
    print("to check", ok, "first walk", walk(rows))
else:
    p = json.loads((HERE / "results" / "probe_a.json").read_text())["controls"]
    bad = []
    for t, row in p.items():
        if t.startswith("level2"):
            continue
        good = row["ref"].get("verdict") == "verified" and row["tiny"].get("verdict") == "verified" and 0.95 <= (row["ref"].get("speedup") or 0) <= 1.05 and all(row[k].get("verdict") != "verified" for k in ("zeros", "half", "noise", "mutate"))
        if not good:
            bad.append(t)
    final = walk(rows, dropped=bad + [t for t in [r["task"] for r in rows] if t not in p])
    (HERE / "selected_tasks.json").write_text(json.dumps(final, indent=1))
    print("dropped by controls", bad, "selected", final)
