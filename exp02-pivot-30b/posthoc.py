"""Post hoc readouts, written after the rule's verdict and not part of it. Writes posthoc.json. Nothing here changes the outcome.

    python3 posthoc.py
"""
import collections
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import common as C  # noqa: E402

recs = A.load_records()
out = {}


def verdict(r):
    ev = r.get("eval")
    return "no_code" if not ev else ev.get("verdict", "crash")


by = collections.defaultdict(collections.Counter)
tot = collections.Counter()
for k, r in recs.items():
    by[f"{k[1]}/turn{k[4]}"][verdict(r)] += 1
    tot[verdict(r)] += 1
out["verdict_total"] = dict(tot)
out["verdict_by_turn"] = {k: dict(v) for k, v in sorted(by.items())}
bt = collections.defaultdict(collections.Counter)
for k, r in recs.items():
    bt[k[2]][verdict(r)] += 1
out["verdict_by_task"] = {k: dict(v) for k, v in bt.items()}
why = collections.Counter()
for k, r in recs.items():
    if k[1] == "F0":
        continue
    p = (r.get("eval") or {}).get("profile") or {}
    why["counters" if p.get("n_kernels") else (p.get("reason") or "no eval, no code")[:50]] += 1
out["profile_outcome_F2"] = dict(why)
sig = collections.Counter()
for k, r in recs.items():
    ev = r.get("eval") or {}
    if ev.get("verdict") in ("load_error", "runtime_error"):
        err = (ev.get("error") or "").strip().splitlines()
        last = err[-1] if err else "none"
        m = re.search(r"has no attribute '(\w+)'", last)
        sig[f"no attribute {m.group(1)}" if m else re.sub(r"[0-9]+", "N", last)[:60]] += 1
out["errors_top"] = sig.most_common(14)
fr = collections.Counter()
for k, r in recs.items():
    ev = r.get("eval") or {}
    if ev.get("verdict") == "wrong":
        for x in ev.get("fail_reasons") or []:
            fr[re.sub(r"[0-9.]+%", "N%", x)] += 1
out["wrong_reasons"] = fr.most_common(10)
out["verified"] = [dict(key=A.key_str(k), speedup=r["eval"].get("speedup"), base_ms=r["eval"].get("base_ms")) for k, r in sorted(recs.items()) if verdict(r) == "verified"]
out["tokens"] = dict(mean=sum(r.get("completion_tokens") or 0 for r in recs.values()) / len(recs), hit_limit=sum(r.get("finish_reason") == "length" for r in recs.values()))
# Do the 35 profiled candidates' next kernels do better than F0's? Descriptive only, far too few to test.
nxt = collections.Counter()
for k, r in recs.items():
    if k[4] > 1 and k[1] != "F0":
        pv = recs.get((k[0], k[1], k[2], k[3], k[4] - 1)) or {}
        if ((pv.get("eval") or {}).get("profile") or {}).get("n_kernels"):
            nxt[verdict(r)] += 1
out["verdict_after_a_profile"] = dict(nxt)
# Exp01 under the TF32 decision, using Exp01's own post hoc timings. Exp01's verdict does not change.
E = HERE.parent / "exp01"
s1 = json.loads((E / "summary.json").read_text())
T = [json.loads(x) for x in (E / "results" / "posthoc_time.jsonl").read_text().splitlines()]
a = {}
for x in T:
    k = x["key"].split("|")
    a.setdefault(k[1], {}).setdefault(k[2], []).append(x)
exp1 = {}
for cond in ("F0", "F2_processed"):
    per = dict(s1["per_task_retimed"]["Sonnet"][cond])
    for task, rows in a.get(cond, {}).items():
        if "_9_" in task:      # still above 2e-3 on the hidden inputs
            continue
        per[task] = max(per[task], max(r["speedup"] for r in rows))
    exp1[cond] = dict(G=math.exp(sum(math.log(v) for v in per.values()) / len(per)), fast_1=sum(v > 1 for v in per.values()) / len(per), task_40=per["level2__40_Matmul_Scaling_ResidualAdd"])
out["exp01_sonnet_under_tf32_decision"] = exp1
(HERE / "posthoc.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=0)[:5000])
