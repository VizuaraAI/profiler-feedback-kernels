"""Post hoc readouts, written after the rule's verdict and not part of it. Reads the same records as analyze.py and writes
posthoc.json. Nothing here changes the outcome.

    python3 posthoc.py
"""
import collections
import json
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


# Stage reached, by arm, condition and turn. Does feedback move candidates through the stages?
by_turn = collections.defaultdict(collections.Counter)
for k, r in recs.items():
    by_turn[f"{k[0]}/{k[1]}/turn{k[4]}"][verdict(r)] += 1
out["verdict_by_turn"] = {k: dict(v) for k, v in sorted(by_turn.items())}

# What the errors are, for the 4B arm.
sig = collections.Counter()
examples = {}
for k, r in recs.items():
    ev = r.get("eval") or {}
    if k[0] != "4B" or ev.get("verdict") not in ("load_error", "runtime_error"):
        continue
    err = (ev.get("error") or "").strip().splitlines()
    last = err[-1] if err else "none"
    tail = last.split(":")[0][:40]
    m = re.search(r"module 'triton.language' has no attribute '(\w+)'", last)
    label = "triton.language has no such attribute" if m else tail
    if "SyntaxError" in last or "IndentationError" in last:
        label = "SyntaxError or IndentationError"
    if "AssertionError" in tail or "CompilationError" in last or "Compilation" in tail or "triton" in tail.lower():
        label = "Triton compile error (" + tail + ")"
    sig[label] += 1
    examples.setdefault(label, last[:160])
out["4B_error_types"] = sig.most_common(14)
out["4B_error_examples"] = examples
hall = collections.Counter()
for k, r in recs.items():
    ev = r.get("eval") or {}
    if k[0] == "4B":
        for name in re.findall(r"module 'triton.language' has no attribute '(\w+)'", ev.get("error") or ""):
            hall[name] += 1
out["4B_missing_triton_names"] = hall.most_common(12)

# The candidates the 4B model got right, and those that passed KernelBench's check.
out["4B_verified"] = [dict(key=A.key_str(k), speedup=r["eval"].get("speedup"), base_ms=r["eval"].get("base_ms"), launched=r["eval"].get("launched"))
                      for k, r in sorted(recs.items()) if k[0] == "4B" and verdict(r) == "verified"]
out["4B_kb_pass_not_verified"] = [dict(key=A.key_str(k), reasons=r["eval"].get("fail_reasons")) for k, r in sorted(recs.items())
                                  if k[0] == "4B" and (r.get("eval") or {}).get("kb_pass") and verdict(r) != "verified"]
limit = collections.Counter()
for k, r in recs.items():
    if k[0] == "4B":
        limit["hit_limit" if r.get("finish_reason") == "length" else "stopped"] += 1
        limit["no_code_after_limit" if r.get("finish_reason") == "length" and not r.get("code") else "other"] += 1
out["4B_token_limit"] = dict(limit)

# Turn 1 across conditions, same request seed: were the samples identical?
same, total = 0, 0
for task in C.TASKS:
    for seed in C.SEEDS_4B:
        texts = [recs.get(("4B", c, task, seed, 1), {}).get("text") for c in C.CONDITIONS]
        total += 1
        same += len(set(texts)) == 1
out["4B_turn1_same_text_across_conditions"] = dict(same=same, of=total)

# Sonnet: why candidates failed, and how the speed-up moved.
why = collections.Counter()
for k, r in recs.items():
    ev = r.get("eval") or {}
    if k[0] == "Sonnet" and verdict(r) == "wrong":
        for x in ev.get("fail_reasons") or []:
            why[x] += 1
out["Sonnet_fail_reasons"] = why.most_common()
per = {}
for cond in C.SONNET_CONDITIONS:
    per[cond] = {}
    for task in C.TASKS:
        row = []
        for t in range(1, C.TURNS + 1):
            ev = recs.get(("Sonnet", cond, task, 1, t), {}).get("eval") or {}
            row.append(dict(v=ev.get("verdict"), speedup=round(ev["speedup"], 3) if ev.get("speedup") else None))
        per[cond][task] = row
out["Sonnet_by_task_turn"] = per
out["Sonnet_kb_pass_not_verified"] = [dict(key=A.key_str(k), reasons=r["eval"].get("fail_reasons"), worst_rel=r["eval"].get("worst_rel"), worst_tau=r["eval"].get("worst_tau"))
                                      for k, r in sorted(recs.items()) if k[0] == "Sonnet" and (r.get("eval") or {}).get("kb_pass") and verdict(r) != "verified"]
out["Sonnet_above_10x"] = [dict(key=A.key_str(k), speedup=r["eval"]["speedup"], cand_ms=r["eval"]["cand_ms"], base_ms=r["eval"]["base_ms"]) for k, r in sorted(recs.items())
                           if k[0] == "Sonnet" and (r.get("eval") or {}).get("speedup", 0) and r["eval"]["speedup"] > 10]
rows = [json.loads(x) for x in (HERE / "results" / "openrouter_costlog.jsonl").read_text().splitlines()]
out["Sonnet_reasoning_tokens"] = dict(total=sum((r.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0) or 0 for r in rows),
                                      calls_with_reasoning=sum(1 for r in rows if ((r.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0) or 0) > 0),
                                      completion_tokens=sum(r.get("completion_tokens") or 0 for r in rows), calls=len(rows))
# Sonnet kernels that used a profile: did the profile come back?
prof = collections.Counter()
for k, r in recs.items():
    p = (r.get("eval") or {}).get("profile") or {}
    if k[1] != "F0":
        prof[f"{k[0]}/{k[1]}/" + ("profiled" if p.get("n_kernels") else (p.get("reason") or "none")[:40])] += 1
out["profiles"] = dict(sorted(prof.items()))
sum_chars = [len(((r.get("eval") or {}).get("profile") or {}).get("processed_text") or "") for k, r in recs.items() if k[0] == "Sonnet" and k[1] == "F2_processed"]
out["Sonnet_processed_chars_max"] = max(sum_chars)
(HERE / "posthoc.json").write_text(json.dumps(out, indent=1))
for k in ("4B_error_types", "4B_missing_triton_names", "4B_verified", "4B_kb_pass_not_verified", "4B_token_limit", "4B_turn1_same_text_across_conditions", "Sonnet_fail_reasons",
          "Sonnet_kb_pass_not_verified", "Sonnet_above_10x", "Sonnet_reasoning_tokens", "profiles", "Sonnet_processed_chars_max"):
    print(k, json.dumps(out[k])[:1400])
for k, v in out["verdict_by_turn"].items():
    print(k, v)
for c, d in per.items():
    print(c)
    for t, row in d.items():
        print(" ", t[:32], [(x["v"][:1] if x["v"] else "-", x["speedup"]) for x in row])
