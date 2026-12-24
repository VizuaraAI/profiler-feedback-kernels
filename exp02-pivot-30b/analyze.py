"""Exp01's analysis. Reads records under results/, checks the rule's hash, applies decision_rule.json, writes summary.json.

    python3 analyze.py selftest       the rule on made-up numbers, with no records
    python3 analyze.py retime-jobs    write results/retime_jobs.json from the loop's records
    python3 analyze.py                the full analysis
"""
import gzip
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

RES, LOGS = HERE / "results", HERE / "logs"
RC = json.loads((HERE / "run_config.json").read_text()) if (HERE / "run_config.json").exists() else dict(tasks=["a"] * 8, turns=4)
C.TASKS, C.TURNS = RC["tasks"], RC["turns"]
N = len(C.TASKS)
H100_HOUR, L40S_HOUR = 3.95, 1.95
ARMS = [("Small", "main_small", C.CONDITIONS, C.SEEDS_SMALL)] + ([("Sonnet", "main_sonnet", C.SONNET_CONDITIONS, [1])] if (RES / "main_sonnet").exists() else [])
LOG105 = math.log(1.05)


def check_hash():
    logged = (LOGS / "decision_rule_sha256_at_write.log").read_text().split()[0]
    now = hashlib.sha256((HERE / "decision_rule.json").read_bytes()).hexdigest()
    if now != logged:
        sys.exit(f"decision_rule.json differs from the logged hash: {now} against {logged}")
    logged = (LOGS / "decision_rule_amendment_1_sha256.log").read_text().split()[0]
    am = hashlib.sha256((HERE / "decision_rule_amendment_1.json").read_bytes()).hexdigest()
    if am != logged:
        sys.exit(f"decision_rule_amendment_1.json differs from the logged hash: {am} against {logged}")
    return now


def load_records():
    recs = {}
    for arm, name, conds, seeds in ARMS:
        for cond in conds:
            for task in C.TASKS:
                for seed in seeds:
                    for turn in range(1, C.TURNS + 1):
                        p = RES / name / "traj" / cond / task / f"seed{seed}" / f"turn{turn}.json"
                        if p.exists():
                            recs[(arm, cond, task, seed, turn)] = json.loads(p.read_text())
    return recs


def key_str(k):
    return "|".join(str(x) for x in k)


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def best_candidate(recs, arm, cond, task, seed, upto=C.TURNS):
    """Key and speed-up of the fastest verified candidate at turns <= upto."""
    best = None
    for t in range(1, upto + 1):
        r = recs.get((arm, cond, task, seed, t))
        ev = (r or {}).get("eval") or {}
        if ev.get("verdict") == "verified" and ev.get("speedup"):
            if best is None or ev["speedup"] > best[1]:
                best = ((arm, cond, task, seed, t), ev["speedup"])
    return best


def retime_jobs():
    check_hash()
    recs = load_records()
    jobs = []
    for arm, _, conds, seeds in ARMS:
        for cond in conds:
            for task in C.TASKS:
                for seed in seeds:
                    b = best_candidate(recs, arm, cond, task, seed)
                    if b:
                        jobs.append(dict(key=key_str(b[0]), task=task, code=recs[b[0]]["code"]))
    for task in C.TASKS:
        jobs.append(dict(key=f"control|ref|{task}", task=task, code=C.control_source("ref"), control=True))
    (RES / "retime_jobs.json").write_text(json.dumps(jobs))
    print(len(jobs), "jobs,", sum(1 for j in jobs if j["key"].startswith("control")), "of them controls")
    return 0


# ----------------------------------------------------------------------------------------------------- the rule

def decide(n):
    """n holds the numbers the rule names. Returns the outcome and the reasoning for every branch."""
    why = {}
    bad = [k for k, v in n["controls"].items() if v is False]
    why["controls_failed"] = bad
    fix = n["container_diffs_max"] > 0.05 or n["retime_vs_loop_median_abs_log"] > LOG105
    why["fix_first"] = dict(container_diffs_max=n["container_diffs_max"], retime_vs_loop_median_abs_log=n["retime_vs_loop_median_abs_log"], fires=fix)
    pivot = all(n["correct_tasks"][c] <= 1 for c in C.CONDITIONS)
    why["pivot"] = pivot

    def lift(m):
        d = n[m]["F2_processed"] - n[m]["F0"]
        s = max(n[m + "_spread"]["F0"], n[m + "_spread"]["F2_processed"])
        placebo = abs(n[m + "_t1"]["F2_processed"] - n[m + "_t1"]["F0"])
        return dict(gain=d, spread=s, placebo=placebo, holds=d > s and d > placebo)
    lifts = {m: lift(m) for m in ("G", "fast_1")}
    no_floor = n["correct_tasks"]["F0"] >= 3
    go = no_floor and any(v["holds"] for v in lifts.values())
    why["go"] = dict(no_floor=no_floor, lifts=lifts, holds=go)
    s = n.get("sonnet")
    den = s["G"]["F0"] - n["G"]["F0"] if s else 0
    gap = (n["G"]["F2_processed"] - n["G"]["F0"]) / den if den > 0 else None
    strong = bool(s) and go and gap is not None and gap >= 0.25 and n["cost"]["Small"]["F2_processed"] < n["cost"]["Sonnet"]["F0"]
    why["strong_go"] = dict(gap_closed=gap, holds=strong)

    def pairs_close(m):
        conds = C.CONDITIONS
        return all(abs(n[m][a] - n[m][b]) <= max(n[m + "_spread"][a], n[m + "_spread"][b]) for i, a in enumerate(conds) for b in conds[i + 1:])
    rethink = False
    if s:
        sonnet_close_g = abs(s["G"]["F2_processed"] - s["G"]["F0"]) <= max(abs(s["G_t1"]["F2_processed"] - s["G_t1"]["F0"]), 0.05 * s["G"]["F0"])
        sonnet_close_f = abs(s["fast_1"]["F2_processed"] - s["fast_1"]["F0"]) <= max(abs(s["fast_1_t1"]["F2_processed"] - s["fast_1_t1"]["F0"]), 0.1)
        rethink = pairs_close("G") and pairs_close("fast_1") and sonnet_close_g and sonnet_close_f
        why["rethink"] = dict(pairs_close_G=pairs_close("G"), pairs_close_fast_1=pairs_close("fast_1"), sonnet_close_G=sonnet_close_g, sonnet_close_fast_1=sonnet_close_f, holds=rethink)
    if bad:
        return "INVALID_MEASUREMENT", why
    if fix:
        return "FIX_FIRST", why
    why["gate"] = n["gate"]
    if not n["gate"]["passes"]:
        return "RUNG_NOT_REACHED", why
    if pivot:
        return "PIVOT_AGAIN", why
    if strong:
        return "STRONG_GO", why
    if go:
        return "GO", why
    if rethink:
        return "RETHINK", why
    return "NO_CALL", why


def fake(g, f, c, gs=0.02, fs=0.05, t1=None, sonnet=(2.0, 2.1), cost=(0.05, 0.2)):
    """g, f, c: values for F0, F2_raw, F2_processed."""
    conds = C.CONDITIONS
    d = lambda v: dict(zip(conds, v))
    t1 = t1 or (1.0, 1.0, 1.0)
    return dict(controls=dict(C1=True, C7=None), container_diffs_max=0.01, retime_vs_loop_median_abs_log=0.01, correct_tasks=d(c), G=d(g),
                G_spread=d([gs] * 3), fast_1=d(f), fast_1_spread=d([fs] * 3), G_t1=d(t1), fast_1_t1=d([0.1] * 3),
                gate=dict(passes=True), sonnet=dict(G=dict(F0=sonnet[0], F2_processed=sonnet[1]), G_t1=dict(F0=1.5, F2_processed=1.5), fast_1=dict(F0=0.8, F2_processed=0.85), fast_1_t1=dict(F0=0.5, F2_processed=0.5)),
                cost={"Small": dict(F2_processed=cost[0]), "Sonnet": dict(F0=cost[1])})


def selftest():
    cases = [
        ("floor", fake((1.0, 1.0, 1.0), (0, 0, 0), (1, 0.67, 1)), "PIVOT_AGAIN"),
        ("strong", fake((1.2, 1.25, 1.5), (0.3, 0.3, 0.5), (4, 4, 5)), "STRONG_GO"),
        ("go, too small a share of the gap", fake((1.2, 1.2, 1.3), (0.3, 0.3, 0.3), (4, 4, 5), sonnet=(4.0, 4.1)), "GO"),
        ("go, but dearer than Sonnet", fake((1.2, 1.25, 1.5), (0.3, 0.3, 0.5), (4, 4, 5), cost=(0.5, 0.2)), "GO"),
        ("within noise", fake((1.2, 1.21, 1.21), (0.3, 0.3, 0.3), (4, 4, 4), gs=0.05, sonnet=(2.0, 2.05)), "RETHINK"),
        ("a gain that is there before feedback", fake((1.2, 1.2, 1.3), (0.3, 0.3, 0.3), (4, 4, 4), t1=(1.0, 1.0, 1.2), sonnet=(2.0, 2.6)), "NO_CALL"),
        ("low floor, some correct, no lift", fake((1.05, 1.05, 1.05), (0.1, 0.1, 0.1), (2, 2, 2), sonnet=(2.0, 3.0)), "RETHINK_OR_NO_CALL"),
    ]
    ok = True
    for name, n, want in cases:
        got = decide(n)[0]
        good = got in ("RETHINK", "NO_CALL") if want == "RETHINK_OR_NO_CALL" else got == want
        ok = ok and good
        print(f"{'ok ' if good else 'BAD'} {name}: {got}")
    n = fake((1.2, 1.25, 1.5), (0.3, 0.3, 0.5), (4, 4, 5))
    n["gate"] = dict(passes=False)
    assert decide(n)[0] == "RUNG_NOT_REACHED"
    n["controls"]["C1"] = False
    assert decide(n)[0] == "INVALID_MEASUREMENT"
    n = fake((1.2, 1.25, 1.5), (0.3, 0.3, 0.5), (4, 4, 5))
    n["container_diffs_max"] = 0.06
    assert decide(n)[0] == "FIX_FIRST"
    # best_candidate and the unsolved rule
    recs = {("Small", "F0", "t", 1, 1): dict(eval=dict(verdict="wrong")), ("Small", "F0", "t", 1, 2): dict(eval=dict(verdict="verified", speedup=0.8)),
            ("Small", "F0", "t", 1, 3): dict(eval=dict(verdict="verified", speedup=1.3))}
    assert best_candidate(recs, "Small", "F0", "t", 1)[1] == 1.3 and best_candidate(recs, "Small", "F0", "t", 1, 2)[1] == 0.8
    assert best_candidate(recs, "Small", "F0", "x", 1) is None
    print("selftest", "passed" if ok else "FAILED")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------- the numbers

def gate_numbers(recs):
    """The counter gate: of candidates at turns 1 to T-1 in the F2 conditions, the share with counters from their own kernels."""
    out = dict(passes=True, by_condition={})
    for cond in ("F2_raw", "F2_processed"):
        rows = [(k, r) for k, r in recs.items() if k[0] == "Small" and k[1] == cond and k[4] < C.TURNS]
        have = sum(bool(((r.get("eval") or {}).get("profile") or {}).get("n_kernels")) for _, r in rows)
        share = have / len(rows) if rows else 0.0
        by_turn = {}
        for t in range(1, C.TURNS):
            rr = [r for k, r in rows if k[4] == t]
            by_turn[t] = sum(bool(((r.get("eval") or {}).get("profile") or {}).get("n_kernels")) for r in rr) / max(1, len(rr))
        by_task = {}
        for task in C.TASKS:
            rr = [r for k, r in rows if k[2] == task]
            by_task[task] = sum(bool(((r.get("eval") or {}).get("profile") or {}).get("n_kernels")) for r in rr) / max(1, len(rr))
        out["by_condition"][cond] = dict(with_counters=have, of=len(rows), share=share, by_turn=by_turn, by_task=by_task)
        out["passes"] = out["passes"] and share >= 0.5
    return out


def controls_from_probe(p, recs):
    out, detail = {}, {}
    ctl = p["controls"]
    sp = lambda kind: {t: ctl[t][kind].get("speedup") for t in C.TASKS}
    ver = lambda kind: {t: ctl[t][kind].get("verdict") == "verified" for t in C.TASKS}
    detail["ref_speedup"], detail["double_speedup"] = sp("ref"), sp("double")
    out["C1_timing_aa"] = all(v is not None and 0.95 <= v <= 1.05 for v in sp("ref").values())
    out["C2_timing_scale"] = all(v is not None and 0.40 <= v <= 0.60 for v in sp("double").values())
    rejected = {k: sum(not x for x in ver(k).values()) for k in ("zeros", "half", "noise", "mutate")}
    accepted = {k: sum(ver(k).values()) for k in ("ref", "tiny")}
    detail["rejected_of_N"], detail["accepted_of_N"] = rejected, accepted
    detail["zeros_pass_kb_public"] = sum(bool(ctl[t]["zeros"].get("kb_pass")) for t in C.TASKS)
    out["C3_correctness"] = all(v == N for v in rejected.values()) and all(v == N for v in accepted.values())
    mc = ctl[C.MATRIX_CONTROL]
    detail["matrix_control"] = dict(ref=mc["ref"].get("verdict"), bf16=mc["bf16"].get("verdict"), noise=mc["noise"].get("verdict"), max_rel_ref=mc["ref"].get("worst_rel"), max_rel_bf16=mc["bf16"].get("worst_rel"), tau=mc["ref"].get("worst_tau"))
    out["C3b_tf32_class"] = mc["ref"].get("verdict") == "verified" and mc["bf16"].get("verdict") != "verified"
    tri = p["triad"]
    pick = lambda d, m: float(next(iter(d["parsed"].values()))[m] or 0)
    t1, t2 = tri["26"], tri["27"]
    tri_ok = t1.get("rc") == 0 and t2.get("rc") == 0 and t1.get("n_kernels") and t2.get("n_kernels")
    ratio_d = pick(t2, "dram__bytes_read.sum") / pick(t1, "dram__bytes_read.sum") if tri_ok else None
    ratio_i = pick(t2, "sm__inst_executed.sum") / pick(t1, "sm__inst_executed.sum") if tri_ok else None
    seed = p["ncu_seed"]
    seedp = seed.get("profile") or {}
    from summarize import RAW_METRICS
    present = 1 - len(seedp.get("missing", RAW_METRICS)) / len(RAW_METRICS)
    detail["triad"] = dict(dram_ratio=ratio_d, inst_ratio=ratio_i, dram_read_N=pick(t1, "dram__bytes_read.sum") if tri_ok else None, expected_read_N=2 ** 26 * 8)
    detail["seed_metric_share"], detail["seed_verdict"], detail["seed_speedup"] = present, seed.get("verdict"), seed.get("speedup")
    detail["seed_missing"] = seedp.get("missing")
    detail["seed_processed_text"] = seedp.get("processed_text")
    out["C4_ncu"] = bool(tri_ok and 1.8 <= ratio_d <= 2.2 and 1.9 <= ratio_i <= 2.1 and seedp.get("rc") == 0 and seedp.get("n_kernels") and present >= 0.9)

    # C5
    sample_metric = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
    fails = []
    t1s = {}
    for k, r in recs.items():
        arm, cond, task, seed_, turn = k
        prompt = r["messages"][1]["content"]
        if turn == 1:
            t1s.setdefault(task, set()).add(prompt)
        if cond == "F0" and (sample_metric in prompt or "Nsight Compute" in prompt):
            fails.append(("F0 has profile text", k))
        if turn > 1:
            prev = recs.get((arm, cond, task, seed_, turn - 1))
            prof = ((prev or {}).get("eval") or {}).get("profile") or {}
            if cond == "F2_raw" and prof.get("raw_text") and (sample_metric not in prompt or "Nsight Compute summary" in prompt):
                fails.append(("F2_raw lacks metrics", k))
            if cond == "F2_processed" and prof.get("processed_text") and ("Nsight Compute summary" not in prompt or sample_metric in prompt):
                fails.append(("F2_processed lacks summary", k))
    t1_same = all(len(v) == 1 for v in t1s.values())
    detail["c5_fails"] = [(a, key_str(b)) for a, b in fails][:20]
    detail["turn1_prompts_identical"] = t1_same
    out["C5_prompts"] = t1_same and not fails

    # C6
    tok = [r["processed_tokens"] for k, r in recs.items() if k[0] == "Small" and r.get("processed_tokens") is not None]
    detail["processed_tokens_max"], detail["processed_tokens_n"] = (max(tok) if tok else None), len(tok)
    out["C6_summary_size"] = (max(tok) <= 300) if tok else False

    # C7
    logs, groups = [], {}
    for k, r in recs.items():
        if k[4] == 1 and ((r.get("eval") or {}).get("speedup")):
            groups.setdefault((k[0], k[2], r["eval"]["code_sha"]), []).append(r["eval"]["speedup"])
    for g, v in groups.items():
        for i in range(1, len(v)):
            logs.append(abs(math.log(v[i] / v[0])))
    detail["c7_pairs"] = len(logs)
    if logs:
        logs.sort()
        q = logs[min(len(logs) - 1, int(0.9 * len(logs)))]
        detail["c7_p90_abs_log"] = q
        out["C7_same_code_aa"] = q <= LOG105
    else:
        out["C7_same_code_aa"] = None
    return out, detail


def container_diffs(pa, pb):
    res = {}
    for k in pa["noise"]:
        a = [x["speedup"] for x in pa["noise"][k] if x.get("speedup")]
        b = [x["speedup"] for x in pb["noise"][k] if x.get("speedup")]
        ma, mb = statistics.median(a), statistics.median(b)
        ta = statistics.median(x["cand_ms"] for x in pa["noise"][k] if x.get("cand_ms"))
        tb = statistics.median(x["cand_ms"] for x in pb["noise"][k] if x.get("cand_ms"))
        res[k] = dict(median_a=ma, median_b=mb, diff=abs(ma - mb) / ((ma + mb) / 2), n_a=len(a), n_b=len(b), range_a=[min(a), max(a)], range_b=[min(b), max(b)],
                      cand_ms_a=ta, cand_ms_b=tb, abs_time_diff=abs(ta - tb) / ((ta + tb) / 2))
    return res


def busy_seconds(items):
    """Length of the union of (start, end) intervals."""
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(items):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def analyze():
    rule_hash = check_hash()
    recs = load_records()
    retime = {}
    p = RES / "retime.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            x = json.loads(line)
            retime[x["key"]] = x["eval"]
    pa, pb = json.loads((RES / "probe_a.json").read_text()), json.loads((RES / "probe_b.json").read_text())
    meta_small = json.loads((RES / "main_small" / "meta.json").read_text())

    # cost per candidate
    rows4b = [r for k, r in recs.items() if k[0] == "Small"]
    tokens = sum(r.get("completion_tokens") or 0 for r in rows4b)
    l40s_s = meta_small.get("server_ready_s", 0) + meta_small.get("main_seconds", 0)
    busy = busy_seconds([(r["t_start"], r["t_end"]) for r in rows4b if r.get("t_start")])
    cost_per = {}
    for k, r in recs.items():
        h = ((r.get("eval") or {}).get("h100_seconds") or 0) * H100_HOUR / 3600
        if k[0] == "Small":
            share = (r.get("completion_tokens") or 0) / tokens if tokens else 0
            gen, gen_busy = share * l40s_s * L40S_HOUR / 3600, share * busy * L40S_HOUR / 3600
        else:
            gen = gen_busy = r.get("cost") or 0
        cost_per[k] = dict(gen=gen, gen_busy=gen_busy, h100=h)

    table, curves, per_task = {}, {}, {}
    for arm, _, conds, seeds in ARMS:
        for cond in conds:
            cell = dict(by_seed={})
            for seed in seeds:
                final, finals_strict, correct, fast1, fast105 = [], [], 0, 0, 0
                for task in C.TASKS:
                    b = best_candidate(recs, arm, cond, task, seed)
                    v = 1.0
                    if b:
                        correct += 1
                        ev = retime.get(key_str(b[0]))
                        if ev is None:
                            v = 1.0
                        elif ev.get("verdict") == "verified" and ev.get("speedup"):
                            v = max(1.0, ev["speedup"])
                    final.append(v)
                    per_task.setdefault(arm, {}).setdefault(cond, {}).setdefault(task, []).append(v)
                    fast1 += v > 1.0
                    fast105 += v > 1.05
                    s = 1.0   # the same, counting only kernels that also pass KernelBench's check as written at 1e-4
                    for t in range(1, C.TURNS + 1):
                        ev2 = ((recs.get((arm, cond, task, seed, t)) or {}).get("eval") or {})
                        if ev2.get("verdict") == "verified" and ev2.get("kb_literal_pass") and ev2.get("speedup"):
                            s = max(s, ev2["speedup"])
                    finals_strict.append(s)
                turn_vals = []
                for t in range(1, C.TURNS + 1):
                    vs, f = [], 0
                    for task in C.TASKS:
                        b = best_candidate(recs, arm, cond, task, seed, t)
                        v = max(1.0, b[1]) if b else 1.0
                        vs.append(v)
                        f += v > 1.0
                    cum = sum(sum(cost_per[(arm, cond, task, seed, u)]["gen"] + cost_per[(arm, cond, task, seed, u)]["h100"] for u in range(1, t + 1) if (arm, cond, task, seed, u) in cost_per) for task in C.TASKS) / N
                    turn_vals.append(dict(turn=t, G_loop=geomean(vs), fast_1_loop=f / N, cum_usd_per_task=cum))
                cell["by_seed"][seed] = dict(G=geomean(final), fast_1=fast1 / N, fast_1_05=fast105 / N, correct_tasks=correct, G_literal_loop=geomean(finals_strict), turns=turn_vals)
            bs = cell["by_seed"].values()
            mean = lambda f: sum(f(x) for x in bs) / len(cell["by_seed"])
            rng = lambda f: max(f(x) for x in bs) - min(f(x) for x in bs)
            cands = [r for k, r in recs.items() if k[0] == arm and k[1] == cond]
            n_exp = N * len(seeds) * C.TURNS
            verdicts = {}
            kb, kb_bad, lit_only = 0, 0, 0
            for r in cands:
                ev = r.get("eval")
                v = "no_code" if not ev else ev.get("verdict", "crash")
                verdicts[v] = verdicts.get(v, 0) + 1
                if ev and ev.get("kb_pass"):
                    kb += 1
                    kb_bad += ev.get("verdict") != "verified"
                if ev and ev.get("verdict") == "verified" and not ev.get("kb_literal_pass"):
                    lit_only += 1
            ck = [v for k, v in cost_per.items() if k[0] == arm and k[1] == cond]
            div = N * len(seeds)
            cell.update(G=mean(lambda x: x["G"]), G_spread=rng(lambda x: x["G"]), fast_1=mean(lambda x: x["fast_1"]), fast_1_spread=rng(lambda x: x["fast_1"]),
                        fast_1_05=mean(lambda x: x["fast_1_05"]), correct_tasks=mean(lambda x: x["correct_tasks"]), G_literal_loop=mean(lambda x: x["G_literal_loop"]),
                        G_t1=mean(lambda x: x["turns"][0]["G_loop"]), fast_1_t1=mean(lambda x: x["turns"][0]["fast_1_loop"]),
                        candidates=len(cands), candidates_expected=n_exp, verdicts=verdicts, kb_pass=kb, invalid=kb_bad, invalid_rate=(kb_bad / kb if kb else None),
                        verified_only_under_tf32_tolerance=lit_only, usd_per_task=sum(v["gen"] + v["h100"] for v in ck) / div, usd_per_task_busy=sum(v["gen_busy"] + v["h100"] for v in ck) / div,
                        usd_gen_per_task=sum(v["gen"] for v in ck) / div, usd_h100_per_task=sum(v["h100"] for v in ck) / div,
                        h100_seconds_per_candidate=(sum((r.get("eval") or {}).get("h100_seconds", 0) for r in cands) / len(cands) if cands else None),
                        output_tokens_per_candidate=(sum(r.get("completion_tokens") or 0 for r in cands) / len(cands) if cands else None),
                        input_tokens_per_candidate=(sum(r.get("prompt_tokens") or 0 for r in cands) / len(cands) if cands else None),
                        hit_token_limit=sum(r.get("finish_reason") == "length" for r in cands))
            table[f"{arm}/{cond}"] = cell

    ctl, ctl_detail = controls_from_probe(pa, recs)
    diffs = container_diffs(pa, pb)
    logs = []
    pairs = []
    for key, ev in retime.items():
        if key.startswith("control") or not ev.get("speedup"):
            continue
        k = key.split("|")
        k = (k[0], k[1], k[2], int(k[3]), int(k[4]))
        loop = recs[k]["eval"].get("speedup")
        if loop:
            logs.append(abs(math.log(ev["speedup"] / loop)))
            pairs.append(dict(key=key, loop=loop, retimed=ev["speedup"]))
    aa_ref = {k.split("|")[2]: v.get("speedup") for k, v in retime.items() if k.startswith("control")}
    HAS_SONNET = any(a[0] == "Sonnet" for a in ARMS)
    n4 = lambda f: {c: f(table[f"Small/{c}"]) for c in C.CONDITIONS}
    n5 = lambda f: {c: f(table[f"Sonnet/{c}"]) for c in C.SONNET_CONDITIONS}
    gate = gate_numbers(recs)
    aa = [v for v in aa_ref.values() if v]
    ctl["C8_retimed_wrappers"] = bool(aa) and sum(0.95 <= v <= 1.05 for v in aa) >= 3 and all(0.90 <= v <= 1.10 for v in aa)
    numbers = dict(gate=gate, controls=ctl, container_diffs_max=max(v["diff"] for v in diffs.values()), retime_vs_loop_median_abs_log=(statistics.median(logs) if logs else float("inf")),
                   correct_tasks=n4(lambda x: x["correct_tasks"]), G=n4(lambda x: x["G"]), G_spread=n4(lambda x: x["G_spread"]), fast_1=n4(lambda x: x["fast_1"]),
                   fast_1_spread=n4(lambda x: x["fast_1_spread"]), G_t1=n4(lambda x: x["G_t1"]), fast_1_t1=n4(lambda x: x["fast_1_t1"]),
                   sonnet=(dict(G=n5(lambda x: x["G"]), G_t1=n5(lambda x: x["G_t1"]), fast_1=n5(lambda x: x["fast_1"]), fast_1_t1=n5(lambda x: x["fast_1_t1"])) if HAS_SONNET else None),
                   cost={"Small": n4(lambda x: x["usd_per_task"]), **({"Sonnet": n5(lambda x: x["usd_per_task"])} if HAS_SONNET else {})})
    outcome, why = decide(numbers)

    or_rows = [json.loads(x) for x in (RES / "openrouter_costlog.jsonl").read_text().splitlines()] if (RES / "openrouter_costlog.jsonl").exists() else []
    billing = json.loads((RES / "billing.json").read_text()) if (RES / "billing.json").exists() else {}
    per_task_mean = {arm: {c: {t: sum(v) / len(v) for t, v in d.items()} for c, d in x.items()} for arm, x in per_task.items()}
    summary = dict(rule_sha256=rule_hash, outcome=outcome, why=why, numbers=numbers, table=table, per_task_retimed=per_task_mean, controls=ctl, controls_detail=ctl_detail,
                   container_noise=diffs, retime=dict(n=len(logs), median_abs_log_vs_loop=numbers["retime_vs_loop_median_abs_log"], pairs=pairs, aa_reference_speedup=aa_ref),
                   gap_closed=dict(F2_raw=((numbers["G"]["F2_raw"] - numbers["G"]["F0"]) / (numbers["sonnet"]["G"]["F0"] - numbers["G"]["F0"]) if HAS_SONNET and numbers["sonnet"]["G"]["F0"] > numbers["G"]["F0"] else None),
                                   F2_processed=why["strong_go"]["gap_closed"]),
                   l40s=dict(serving_stage_seconds=l40s_s, busy_seconds=busy, output_tokens=tokens, a1_seconds=meta_small.get("a1_seconds")),
                   meta_small={k: meta_small.get(k) for k in ("packages", "smi", "server_ready_s", "main_seconds", "total_seconds", "limit_s", "errors", "vllm_metrics")},
                   openrouter=dict(calls=len(or_rows), usd=sum(r.get("cost") or 0 for r in or_rows), providers=sorted({str(r.get("provider")) for r in or_rows}), models=sorted({str(r.get("model")) for r in or_rows})),
                   billing=dict(total_usd=billing.get("total_usd"), ledger_usd=billing.get("ledger_usd")), probe_env=pa.get("env"), net_block=pa.get("net_block"))
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("outcome", outcome)
    return 0


if __name__ == "__main__":
    job = sys.argv[1] if len(sys.argv) > 1 else "run"
    if job == "gate":
        check_hash()
        g = gate_numbers(load_records())
        (RES / "gate.json").write_text(json.dumps(g, indent=1))
        print(json.dumps({k: {x: v[x] for x in ("with_counters", "of", "share")} for k, v in g["by_condition"].items()}), "passes", g["passes"])
        sys.exit(0)
    sys.exit(dict(selftest=selftest, run=analyze).get(job, retime_jobs)() if job in ("selftest", "run", "retime-jobs") else "unknown job")
