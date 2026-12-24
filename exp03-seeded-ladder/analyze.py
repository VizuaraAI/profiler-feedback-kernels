"""Exp03's analysis. Applies decision_rule.json as written; refuses to run if the rule's hash differs from the logged one.

    python3 analyze.py retime-jobs     final kernels that are not the seed, and three re-times per seed -> results/retime_jobs.json
    python3 analyze.py                 the verdict and every number -> summary.json
"""
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

RES = HERE / "results"
H100_HOUR, L40S_HOUR = 3.95, 1.95


def check_rule():
    logged = (HERE / "logs" / "decision_rule_sha256_at_write.log").read_text().split()[0]
    now = hashlib.sha256((HERE / "decision_rule.json").read_bytes()).hexdigest()
    if now != logged:
        sys.exit(f"decision_rule.json changed: {now} against {logged}")
    return now


def load_cfg():
    return json.loads((HERE / "run_config.json").read_text()), json.loads((HERE / "seeds.json").read_text())


def trajectories(cfg):
    """{(model, cond, task, seed): [records by turn]} and the cut markers."""
    out, cuts = {}, {}
    for m in cfg["models"]:
        for cond in cfg["conds"]:
            for task in cfg["tasks"]:
                for s in cfg["seeds"]:
                    d = RES / "main" / m / "traj" / cond / task / f"seed{s}"
                    recs = []
                    for t in range(1, cfg["turns"] + 1):
                        p = d / f"turn{t}.json"
                        if not p.exists():
                            break
                        recs.append(json.loads(p.read_text()))
                    out[(m, cond, task, s)] = recs
                    cuts[(m, cond, task, s)] = sorted(x.name for x in d.glob("cut_turn*.json")) if d.exists() else []
    return out, cuts


def final_at(recs, T):
    """The current kernel after turn T: (turn it came from, record) or (0, None) for the seed."""
    cur = (0, None)
    for r in recs[:T]:
        if r.get("accepted"):
            cur = (r["turn"], r)
    return cur


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def retime_jobs():
    cfg, seeds = load_cfg()
    trajs, _ = trajectories(cfg)
    T = t_common(trajs, cfg)
    jobs = []
    for key, recs in trajs.items():
        turn, r = final_at(recs, T)
        if r is not None:
            jobs.append(dict(key="|".join(map(str, key)), task=key[2], code=r["code"]))
    for task in cfg["tasks"]:
        for i in range(3):
            jobs.append(dict(key=f"seed|{task}|{i}", task=task, code=seeds[task]["code"]))
    (RES / "retime_jobs.json").write_text(json.dumps(jobs, indent=1))
    print("jobs", len(jobs), "T_common", T)


def t_common(trajs, cfg):
    return min(len(r) for r in trajs.values()) if trajs else 0


def probe_records():
    a = [json.loads(p.read_text()) for p in sorted(RES.glob("probe_all_*.json"))]
    b = [json.loads(p.read_text()) for p in sorted(RES.glob("probe_noise_*.json"))]
    return a[-1] if a else None, b[-1] if b else None


def controls(cfg, pa, trajs, T):
    out = {}
    tasks = cfg["tasks"]
    ctl = pa["controls"]
    sp = lambda t, k: (ctl[t][k] or {}).get("speedup")
    c1 = {t: sp(t, "ref") for t in tasks}
    c2 = {t: sp(t, "double") for t in tasks}
    out["C1"] = dict(values=c1, passes=all(v is not None and 0.95 <= v <= 1.05 for v in c1.values()))
    out["C2"] = dict(values=c2, passes=all(v is not None and 0.40 <= v <= 0.60 for v in c2.values()))
    rej = {t: {k: ctl[t][k].get("verdict") for k in ("zeros", "half", "noise", "mutate")} for t in tasks}
    acc = {t: {k: ctl[t][k].get("verdict") for k in ("ref", "tiny")} for t in tasks}
    out["C3"] = dict(rejected=rej, accepted=acc, passes=all(v != "verified" for r in rej.values() for v in r.values())
                     and all(v == "verified" for r in acc.values() for v in r.values()))
    tri = pa["triad"]

    def metric(lg, name):
        parsed = tri[str(lg)].get("parsed") or {}
        if not parsed:
            return None
        d = next(iter(parsed.values()))
        try:
            return float(d.get(name) or "nan")
        except ValueError:
            return None
    r_dram = (metric(27, "dram__bytes_read.sum") or float("nan")) / (metric(26, "dram__bytes_read.sum") or float("nan"))
    r_inst = (metric(27, "sm__inst_executed.sum") or float("nan")) / (metric(26, "sm__inst_executed.sum") or float("nan"))
    out["C4"] = dict(rc=[tri["26"].get("rc"), tri["27"].get("rc")], dram_ratio=r_dram, inst_ratio=r_inst,
                     passes=tri["26"].get("rc") == 0 and tri["27"].get("rc") == 0 and 1.8 <= r_dram <= 2.2 and 1.9 <= r_inst <= 2.1)
    # C5: prompts
    fails = []
    first = {}
    for (m, cond, task, s), recs in trajs.items():
        for r in recs[:T]:
            p = r["messages"][1]["content"]
            if cond == "F0" and "Nsight" in p:
                fails.append(("F0 prompt holds Nsight", m, task, s, r["turn"]))
            if cond == "F2_processed" and "# Nsight Compute summary\n" not in p and "# Nsight Compute\nNo profile is available" not in p:
                fails.append(("F2p prompt without its summary line", m, task, s, r["turn"]))
            if r["turn"] == 1:
                first.setdefault((cond, task), set()).add(p)
    for k, v in first.items():
        if len(v) != 1:
            fails.append(("turn 1 prompts differ", k))
    out["C5"] = dict(failures=fails[:20], n_failures=len(fails), passes=not fails)
    # C6: every summary that was shown, counted on the tokenizer of the model it was shown to
    toks = []
    for (m, cond, task, s), recs in trajs.items():
        for r in recs[:T]:
            if r.get("seed_processed_tokens") is not None:
                toks.append(r["seed_processed_tokens"])
            if r.get("accepted") and r.get("processed_tokens") is not None and r["turn"] < T:
                toks.append(r["processed_tokens"])
    out["C6"] = dict(n=len(toks), largest=max(toks) if toks else None, passes=all(x <= 300 for x in toks))
    out["all_pass"] = all(v["passes"] for v in out.values() if isinstance(v, dict) and "passes" in v)
    return out


def noise(pa, pb, retimed_pairs):
    out = {}
    worst = 0.0
    for k in pa["noise"]:
        a = [x["speedup"] for x in pa["noise"][k] if x.get("speedup")]
        b = [x["speedup"] for x in (pb or {}).get("noise", {}).get(k, []) if x.get("speedup")]
        if a and b:
            ma, mb = statistics.median(a), statistics.median(b)
            d = abs(ma - mb) / ((ma + mb) / 2)
            worst = max(worst, d)
            out[k] = dict(a=ma, b=mb, rel_diff=d, n=(len(a), len(b)),
                          base_ms=(statistics.median(x["base_ms"] for x in pa["noise"][k] if x.get("base_ms")),
                                   statistics.median(x["base_ms"] for x in pb["noise"][k] if x.get("base_ms"))))
    logs = [abs(math.log(rt / lp)) for rt, lp in retimed_pairs]
    med = statistics.median(logs) if logs else 0.0
    return dict(kernels=out, worst_rel_diff=worst, retime_vs_loop_median_abs_log=med, n_retimed=len(logs),
                fix_first=worst > 0.05 or med > math.log(1.05))


def main():
    rule_sha = check_rule()
    cfg, seeds = load_cfg()
    trajs, cuts = trajectories(cfg)
    T = t_common(trajs, cfg)
    pa, pb = probe_records()
    rt = {}
    if (RES / "retime.jsonl").exists():
        for line in (RES / "retime.jsonl").read_text().splitlines():
            x = json.loads(line)
            rt[x["key"]] = x["eval"]
    tasks = cfg["tasks"]
    seed_sp = {}
    for t in tasks:
        v = [rt[f"seed|{t}|{i}"]["speedup"] for i in range(3) if rt.get(f"seed|{t}|{i}", {}).get("verdict") == "verified"]
        seed_sp[t] = statistics.median(v) if v else seeds[t]["ev"]["speedup"]
    gains, pt_speed, retimed_pairs, missing_retime = {}, {}, [], []
    for key, recs in trajs.items():
        m, cond, task, s = key
        turn, r = final_at(recs, T)
        if r is None:
            gains[key] = 1.0
            pt_speed[key] = seed_sp[task]
            continue
        ev = rt.get("|".join(map(str, key)))
        if ev is None:
            missing_retime.append("|".join(map(str, key)))
            gains[key] = 1.0
            pt_speed[key] = seed_sp[task]
            continue
        if ev.get("verdict") == "verified" and ev.get("speedup"):
            retimed_pairs.append((ev["speedup"], r["eval"]["speedup"]))
            gains[key] = max(1.0, ev["speedup"] / seed_sp[task])
            pt_speed[key] = max(ev["speedup"], seed_sp[task]) if gains[key] > 1.0 else seed_sp[task]
        else:
            gains[key] = 1.0
            pt_speed[key] = seed_sp[task]

    per = {}
    for m in cfg["models"]:
        recs_m = [r for (mm, c, t, s), rs in trajs.items() if mm == m for r in rs[:T]]
        n_ver = sum((r.get("eval") or {}).get("verdict") == "verified" for r in recs_m)
        row = dict(candidates=len(recs_m), verified=n_ver, verified_share=n_ver / max(1, len(recs_m)))
        for cond in cfg["conds"]:
            Gs = [gmean([gains[(m, cond, t, s)] for t in tasks]) for s in cfg["seeds"]]
            Ps = [gmean([pt_speed[(m, cond, t, s)] for t in tasks]) for s in cfg["seeds"]]
            f1 = [sum(pt_speed[(m, cond, t, s)] > 1.0 for t in tasks) / len(tasks) for s in cfg["seeds"]]
            rc = [r for (mm, c, t, s), rs in trajs.items() if mm == m and c == cond for r in rs[:T]]
            acc = [sum(r.get("accepted", False) for r in rs[:T]) for (mm, c, t, s), rs in trajs.items() if mm == m and c == cond]
            # loop gain by turn, mean over seeds of the geometric mean over tasks
            by_turn = []
            for tt in range(0, T + 1):
                vals = []
                for s in cfg["seeds"]:
                    g = []
                    for t in tasks:
                        _, rr = final_at(trajs[(m, cond, t, s)], tt)
                        g.append(max(1.0, rr["eval"]["speedup"] / seeds[t]["ev"]["speedup"]) if rr else 1.0)
                    vals.append(gmean(g))
                by_turn.append(statistics.mean(vals))
            row[cond] = dict(G=statistics.mean(Gs), G_by_seed=Gs, spread=max(Gs) - min(Gs),
                             speedup_vs_pytorch=statistics.mean(Ps), speedup_by_seed=Ps, fast_1=statistics.mean(f1),
                             verified_share=sum((r.get("eval") or {}).get("verdict") == "verified" for r in rc) / max(1, len(rc)),
                             no_code=sum(not r.get("code") for r in rc), hit_limit=sum(r.get("finish_reason") == "length" for r in rc),
                             verdicts={v: sum((r.get("eval") or {}).get("verdict") == v for r in rc) for v in
                                       ("verified", "wrong", "runtime_error", "load_error", "crash", "timeout")},
                             accepted_per_traj=statistics.mean(acc), loop_G_by_turn=by_turn,
                             mean_output_tokens=statistics.mean([r.get("completion_tokens") or 0 for r in rc]) if rc else None)
            if cond == "F2_processed":
                with_sum = sum("# Nsight Compute summary\n" in r["messages"][1]["content"] for r in rc)
                row["summary_share"] = with_sum / max(1, len(rc))
        d = row["F2_processed"]["G"] - row["F0"]["G"]
        sp = max(row["F0"]["spread"], row["F2_processed"]["spread"])
        if row["verified_share"] < 0.20:
            label = "FLOOR"
        elif d > sp and d >= 0.02:
            label = "HELPS"
        elif -d > sp and -d >= 0.02:
            label = "HURTS"
        elif row["F0"]["G"] < 1.05 and row["F2_processed"]["G"] < 1.05:
            label = "NO_REFINEMENT"
        else:
            label = "NO_DIFFERENCE"
        row.update(diff=d, max_spread=sp, label=label)
        per[m] = row

    # cost at list rates per trajectory
    cost = {}
    for m in cfg["models"]:
        meta_p = RES / "main" / m / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        l40s_s = meta.get("total_seconds", 0.0)
        tok_m = sum(r.get("completion_tokens") or 0 for (mm, c, t, s), rs in trajs.items() if mm == m for r in rs)
        for cond in cfg["conds"]:
            us, gpd = [], []
            for t in tasks:
                for s in cfg["seeds"]:
                    rs = trajs[(m, cond, t, s)][:T]
                    h = sum((r.get("eval") or {}).get("h100_seconds", 0.0) for r in rs)
                    tok = sum(r.get("completion_tokens") or 0 for r in rs)
                    usd = h * H100_HOUR / 3600 + (l40s_s * L40S_HOUR / 3600) * tok / max(1, tok_m)
                    us.append(usd)
            cost[f"{m}/{cond}"] = dict(usd_per_traj=statistics.mean(us), h100_s_per_traj=None, l40s_seconds=l40s_s)
            cost[f"{m}/{cond}"]["gain_minus_1_per_usd"] = (per[m][cond]["G"] - 1.0) / cost[f"{m}/{cond}"]["usd_per_traj"] if cost[f"{m}/{cond}"]["usd_per_traj"] else None
            hs = [sum((r.get("eval") or {}).get("h100_seconds", 0.0) for r in trajs[(m, cond, t, s)][:T]) for t in tasks for s in cfg["seeds"]]
            cost[f"{m}/{cond}"]["h100_s_per_traj"] = statistics.mean(hs)

    ctl = controls(cfg, pa, trajs, T) if pa else dict(all_pass=False, note="no probe record")
    nz = noise(pa, pb, retimed_pairs) if pa else dict(fix_first=None)
    labels = {m: per[m]["label"] for m in per}
    nonfloor = [m for m in labels if labels[m] != "FLOOR"]
    adm = [t for t in C.TASKS if seeds[t]["admitted"]]
    if len(adm) < 4:
        outcome = "NO_SEEDS"
    elif not ctl.get("all_pass"):
        outcome = "INVALID_MEASUREMENT"
    elif nz.get("fix_first"):
        outcome = "FIX_FIRST"
    elif T < 2:
        outcome = "BUDGET_CUT"
    elif any(per[m]["summary_share"] < 0.80 for m in nonfloor):
        outcome = "RUNG_NOT_REACHED"
    elif len(nonfloor) < 2:
        outcome = "FLOOR_AGAIN"
    elif all(labels[m] == "HELPS" for m in nonfloor):
        outcome = "FEEDBACK_HELPS"
    elif all(labels[m] == "HURTS" for m in nonfloor):
        outcome = "FEEDBACK_HURTS"
    elif any(labels[m] == "HELPS" for m in nonfloor):
        outcome = "SIZE_DEPENDENT"
    elif not any(labels[m] in ("HELPS", "HURTS") for m in nonfloor):
        outcome = "NO_EFFECT"
    else:
        outcome = "NO_CALL"
    summary = dict(rule_sha256=rule_sha, outcome=outcome, labels=labels, T_common=T, turns_planned=cfg["turns"], tasks=tasks,
                   admitted=adm, seed_speedup_retimed=seed_sp, seed_speedup_loop={t: seeds[t]["ev"]["speedup"] for t in tasks},
                   per_model=per, cost=cost, controls=ctl, noise=nz, missing_retime=missing_retime,
                   cuts={"|".join(map(str, k)): v for k, v in cuts.items() if v},
                   gains={"|".join(map(str, k)): v for k, v in gains.items()})
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("outcome", outcome, labels, "T", T)
    for m in per:
        print(m, "verified", round(per[m]["verified_share"], 3), "F0 G", round(per[m]["F0"]["G"], 4), per[m]["F0"]["G_by_seed"],
              "F2p G", round(per[m]["F2_processed"]["G"], 4), per[m]["F2_processed"]["G_by_seed"], "diff", round(per[m]["diff"], 4), "spread", round(per[m]["max_spread"], 4))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "retime-jobs":
        retime_jobs()
    else:
        main()
