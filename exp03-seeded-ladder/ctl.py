"""Exp03's Modal and file chores in one python3 entry point. Every modal command carries the profile flag; launch output
goes to logs/<name>.log. The Modal configuration file is never read here: the profile is passed by flag only.

    python3 ctl.py check                  compare the rule's hash with the logged one
    python3 ctl.py billing <tag>          modal billing summary into logs/billing_summary_<tag>.txt
    python3 ctl.py probe all|noise|seeds <tag>
    python3 ctl.py plan                   seed admission and the cut rule, from probe records only; writes seeds.json, run_config.json
    python3 ctl.py freeze                 hash the rule, seeds.json, run_config.json and the code before the first model call
    python3 ctl.py arms                   the three model arms in parallel (detached)
    python3 ctl.py guard <seconds>        loop: stop our apps when counted spend reaches GUARD; survives network errors
    python3 ctl.py pull                   copy records from the volume into results/
    python3 ctl.py retime-jobs | retime
    python3 ctl.py spent | status | stop
"""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

LOGS, RES = HERE / "logs", HERE / "results"
APP = VOLUME = "irb05-exp03"
PROFILE = ["--profile", os.environ.get("MODAL_PROFILE", "default")]
HARD_STOP, GUARD, PLAN_MAX = 7.50, 7.00, 6.30
RATE_L40S = 0.000542 + 4 * 0.0000131 + 32 * 0.00000222
RATE_H100 = 0.001097 + 4 * 0.0000131 + 16 * 0.00000222
CODE = ["exp03_modal.py", "ctl.py", "analyze.py", "harness.py", "common.py", "summarize.py", "requirements-ncu.lock.txt", "requirements-vllm.lock.txt"]


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def modal(args, **kw):
    """Each modal subcommand takes the profile flag, so it goes after the subcommand words."""
    return subprocess.run(["modal"] + args + PROFILE, cwd=HERE, **kw)


def launch(name, args):
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / f"{name}.log", "a") as f:
        f.write(f"# modal {' '.join(args)} {' '.join(PROFILE)} at {stamp()}\n")
        f.flush()
        rc = subprocess.run(["modal", args[0]] + PROFILE + args[1:], stdout=f, stderr=subprocess.STDOUT, cwd=HERE).returncode
        f.write(f"# exit code {rc} at {stamp()}\n")
    print(name, "exit code", rc)
    return rc


def ledger():
    with tempfile.TemporaryDirectory() as tmp:
        r = modal(["volume", "get", "--force", VOLUME, "costlog", tmp + "/"], capture_output=True, text=True, timeout=120)
        if r.returncode:
            return []
        return sorted((json.loads(p.read_text()) for p in Path(tmp).rglob("*.json")), key=lambda x: x["start"])


def billing():
    r = modal(["billing", "report", "--start", "2026-11-11", "--json"], capture_output=True, text=True, timeout=120)
    if r.returncode:
        return None, []
    rows = [x for x in json.loads(r.stdout) if x.get("description") == APP]
    return round(sum(float(x["cost"]) for x in rows), 4), rows


def spent():
    recs = ledger()
    est = round(sum(r["usd_est"] for r in recs), 4)
    bill, rows = billing()
    return max(est, bill or 0.0), est, bill, recs, rows


def apps():
    out = modal(["app", "list", "--json"], capture_output=True, text=True, timeout=120).stdout
    return [x for x in json.loads(out) if x.get("description") == APP and x.get("state") not in ("stopped",)]


def stop():
    out = []
    for x in apps():
        rc = modal(["app", "stop", "--yes", x["app_id"]], capture_output=True, text=True, timeout=120).returncode
        out.append((x["app_id"], rc))
    print(stamp(), "stopped", out, "; still running:", [(x["app_id"], x["state"]) for x in apps()], flush=True)


def hash_files(names):
    return [f"{hashlib.sha256((HERE / n).read_bytes()).hexdigest()}  {n}" for n in names]


def latest_probe(kind):
    """The newest probe record of a stage."""
    ps = sorted(RES.glob(f"probe_{kind}*.json"), key=lambda p: p.stat().st_mtime)
    return [json.loads(p.read_text()) for p in ps]


def trim_ev(ev):
    ev = dict(ev)
    ev.pop("sets", None)
    if ev.get("profile"):
        p = {k: v for k, v in ev["profile"].items() if k in ("rc", "seconds", "export_seconds", "n_kernels", "kernels", "processed_text", "reason", "passes")}
        ev["profile"] = p
    return ev


def plan():
    """Seed admission and the cut rule, as decision_rule.json states them. Reads probe records only."""
    seed_runs = []
    for kind in ("all", "seeds"):
        for rec in latest_probe(kind):
            if rec.get("seeds"):
                seed_runs.append(rec)
    if not seed_runs:
        sys.exit("no seed check record")
    seeds = {}
    for rec in seed_runs:                   # later runs (a fixed seed's re-check) replace earlier ones
        for task, ev in rec["seeds"].items():
            seeds[task] = ev
    out = {}
    for task in C.TASKS:
        ev = seeds.get(task)
        code = (HERE / "kernels" / f"seed_{task}.py").read_text()
        why = []
        if not ev:
            why.append("no seed check")
        else:
            if ev.get("verdict") != "verified":
                why.append(f"not verified: {ev.get('verdict')} {ev.get('fail_reasons')}")
            if not ev.get("uses_triton"):
                why.append("no @triton.jit kernel launched")
            if not (ev.get("profile") or {}).get("n_kernels"):
                why.append(f"no counters: {(ev.get('profile') or {}).get('reason')}")
            if ev.get("speedup") is not None and ev["speedup"] > C.HEADROOM[task] / 1.5:
                why.append(f"too little room: {ev['speedup']:.3f} > {C.HEADROOM[task] / 1.5:.3f}")
        out[task] = dict(admitted=not why, why=why, code=code, code_sha=hashlib.sha256(code.encode()).hexdigest(),
                         room=(ev["speedup"] / C.HEADROOM[task]) if ev and ev.get("speedup") else None, ev=trim_ev(ev) if ev else None)
    adm = [t for t in C.TASKS if out[t]["admitted"]]
    print("admitted", adm)
    for t in C.TASKS:
        print(t, out[t]["admitted"], out[t]["why"], round(out[t]["ev"]["speedup"], 3) if out[t]["ev"] and out[t]["ev"].get("speedup") else None)
    (HERE / "seeds.json").write_text(json.dumps(out, indent=1))
    if len(adm) < 4:
        print("NO_SEEDS: fewer than 4 tasks admitted")
        return 0
    e = statistics.mean(out[t]["ev"]["h100_seconds"] - ((out[t]["ev"]["profile"] or {}).get("seconds", 0) + (out[t]["ev"]["profile"] or {}).get("export_seconds", 0)) for t in adm)
    p = statistics.mean((out[t]["ev"]["profile"] or {}).get("seconds", 0) + (out[t]["ev"]["profile"] or {}).get("export_seconds", 0) for t in adm)
    s = spent()[0]
    by_room = sorted(adm, key=lambda t: out[t]["room"])         # most room first; a cut drops the end of this list
    plans = []
    for n, turns in ((len(adm), 4), (5, 4), (4, 4), (len(adm), 3), (4, 3)):
        n = min(n, len(adm))
        cand = 3 * 2 * n * 3 * turns
        h = cand / 2 * e + cand / 2 * (e + p)
        h100 = h * 1.25 * RATE_H100
        l40s = 3 * (300 + h / 8 + 60 * turns) * RATE_L40S
        trajs = 3 * 2 * n * 3
        rt = (trajs / 2 + 3 * n) * e * 1.25 * RATE_H100
        proj = s + h100 + l40s + rt
        plans.append(dict(tasks=n, turns=turns, candidates=cand, h100_usd=round(h100, 3), l40s_usd=round(l40s, 3), retime_usd=round(rt, 3), projected_usd=round(proj, 3)))
    chosen = next((x for x in plans if x["projected_usd"] <= PLAN_MAX), None)
    res = dict(spent_before_plan=s, eval_s=e, profile_s=p, plans=plans, chosen=chosen, by_room=by_room)
    (RES / "plan.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not chosen:
        print("NO_BUDGET: the cut rule finds no plan")
        return 0
    tasks = [t for t in C.TASKS if t in by_room[:chosen["tasks"]]]
    (HERE / "run_config.json").write_text(json.dumps(dict(models=C.MODELS, tasks=tasks, turns=chosen["turns"], conds=C.CONDITIONS, seeds=C.SEEDS,
                                                          max_tokens=4096, eval_timeout=45, ncu_timeout=60, concurrency=36, eval_inflight=3,
                                                          projected_usd=chosen["projected_usd"]), indent=1) + "\n")
    print((HERE / "run_config.json").read_text())
    return 0


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    job, a = sys.argv[1], sys.argv[2:]
    if job == "check":
        logged = (LOGS / "decision_rule_sha256_at_write.log").read_text().split()[0]
        now = hashlib.sha256((HERE / "decision_rule.json").read_bytes()).hexdigest()
        print(now, "matches" if now == logged else "DIFFERS FROM", logged)
        return 0 if now == logged else 1
    if job == "billing":
        r = modal(["billing", "summary"], capture_output=True, text=True, timeout=180)
        (LOGS / f"billing_summary_{a[0]}.txt").write_text(f"{stamp()}\n{r.stdout}{r.stderr}")
        print(r.stdout)
        return r.returncode
    if job == "probe":
        limit = {"all": "900", "noise": "300", "seeds": "400"}[a[0]]
        RES.mkdir(exist_ok=True)
        return launch(f"probe_{a[1]}", ["run", "exp03_modal.py::probe", "--stage", a[0], "--limit-s", limit, "--out", str(RES / f"probe_{a[0]}_{a[1]}.json")])
    if job == "plan":
        return plan()
    if job == "freeze":
        p = LOGS / "frozen_sha256_before_main.log"
        if p.exists():
            sys.exit("already frozen: " + p.read_text())
        seeds = sorted(str(x.relative_to(HERE)) for x in (HERE / "kernels").glob("seed_*.py"))
        p.write_text(f"frozen {stamp()}, before any model call\n" + "\n".join(hash_files(["decision_rule.json", "seeds.json", "run_config.json"] + seeds + CODE)) + "\n")
        print(p.read_text())
        return 0
    if job == "arms":
        if not (LOGS / "frozen_sha256_before_main.log").exists():
            sys.exit("refused: freeze first")
        rc = json.loads((HERE / "run_config.json").read_text())
        seeds = json.loads((HERE / "seeds.json").read_text())
        s = spent()[0]
        room = HARD_STOP - s
        # A time backstop only: money is held by the in-app stop at 6.60 and the guard at 7.00.
        limit = 2400
        print(f"spent {s}; room {room:.2f}; limit {limit} s")
        if room < 3.0:
            sys.exit("refused: too little room under the hard stop")
        cfg = dict(rc, spent_before=s, seed_records={t: dict(code=seeds[t]["code"], ev=seeds[t]["ev"]) for t in rc["tasks"]})
        cp = RES / "main_cfg.json"
        cp.write_text(json.dumps(cfg, indent=1))
        return launch("arms", ["run", "--detach", "exp03_modal.py::arms", "--cfg-file", str(cp), "--limit-s", str(limit)])
    if job == "guard":
        every = int(a[0])
        seen_app, quiet, t0 = False, 0, time.time()
        while True:
            try:
                s, est, bill, _, _ = spent()
                run = apps()
                seen_app = seen_app or bool(run)
                print(stamp(), "billed", bill, "ledger", est, "counted", s, "apps", len(run), flush=True)
                if s >= GUARD:
                    print(stamp(), "GUARD: counted spend reached", GUARD, "; stopping our apps", flush=True)
                    stop()
                    if not apps():
                        return 0
                quiet = quiet + 1 if not run else 0
                if (seen_app and quiet >= 3) or (not seen_app and time.time() - t0 > 900):
                    print(stamp(), "no app of ours is running; guard exits", flush=True)
                    return 0
            except Exception as e:      # a network error must not end the guard
                print(stamp(), "guard poll failed:", type(e).__name__, str(e)[:200], flush=True)
            time.sleep(every)
    if job == "pull":
        out = RES / "main"
        out.mkdir(parents=True, exist_ok=True)
        r = modal(["volume", "get", "--force", VOLUME, "main", str(RES) + "/"], capture_output=True, text=True, timeout=900)
        print("main", "ok" if r.returncode == 0 else r.stderr[-400:])
        s, est, bill, recs, rows = spent()
        (RES / "billing.json").write_text(json.dumps(dict(rows=rows, total_usd=bill, ledger_usd=est, ledger=recs), indent=1))
        print("billing", bill, "ledger", est)
        return 0
    if job == "retime-jobs":
        return subprocess.run([sys.executable, str(HERE / "analyze.py"), "retime-jobs"]).returncode
    if job == "retime":
        s = spent()[0]
        limit = int(min((HARD_STOP - 0.3 - s) / (8 * RATE_H100 * 1.25), 900))
        print(f"spent {s}; limit {limit} s")
        if limit < 120:
            sys.exit("refused: too little room under the hard stop")
        return launch("retime", ["run", "exp03_modal.py::retime", "--jobs-file", str(RES / "retime_jobs.json"), "--out-file", str(RES / "retime.jsonl"), "--limit-s", str(limit)])
    if job == "spent":
        s, est, bill, recs, rows = spent()
        for r in recs:
            print(f"{r['fn']:18s} {r['stage']:6s} {r['seconds']:8.1f} s  h100 {r.get('h100_s', 0):8.1f} s  ${r['usd_est']:.4f}")
        print(f"ledger ${est}; Modal billing ${bill} over {len(rows)} rows; counted ${s}; hard stop ${HARD_STOP}, guard ${GUARD}")
        return 0
    if job == "status":
        print([(x.get("app_id"), x.get("state"), x.get("tasks")) for x in apps()])
        return 0
    if job == "stop":
        stop()
        return 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
