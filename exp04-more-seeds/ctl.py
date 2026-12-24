"""Exp04's Modal and file chores in one python3 entry point. Modal always runs with the profile named in MODAL_PROFILE, by the
--profile flag on every modal command and MODAL_PROFILE set for the child process only. Nothing here reads a credential
file or prints a token. Only the app irb05-exp04 is ever stopped.

    python3 ctl.py hash-rule            log the rule's SHA-256 (before any GPU job); refuses if already logged
    python3 ctl.py check                the rule's hash against the logged one
    python3 ctl.py snapshot NAME        Modal's billing report for today and yesterday (UTC) to logs/billing_NAME.json
    python3 ctl.py spawn-probe          modal deploy, then spawn probe_remote('all') and probe_remote('noise')
    python3 ctl.py pull-probe           copy probe records from the volume into results/
    python3 ctl.py plan                 seed admission and the budget rule, from probe records only -> seeds.json, run_config.json
    python3 ctl.py freeze               hash the rule, seeds.json, run_config.json and the code before the first model call
    python3 ctl.py spawn-arms           modal deploy, then spawn arm_remote for each model
    python3 ctl.py guardloop PHASE      the local guard for the calls of PHASE (probe, arms, retime)
    python3 ctl.py pull                 copy records, retime results and costlog from the volume into results/
    python3 ctl.py spawn-retime         modal deploy, then spawn retime_remote on results/retime_jobs.json
    python3 ctl.py costs | status | stop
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
APP = VOLUME = "irb05-exp04"
PROFILE = ["--profile", os.environ.get("MODAL_PROFILE", "default")]
ENV = dict(os.environ, MODAL_PROFILE=PROFILE[1])
IN_APP_USD, GUARD_USD, HARD_USD, PLAN_MAX = 8.00, 9.00, 10.00, 8.00
UNKNOWN_WORDS = ("connect", "unavailable", "deadline", "stream", "ssl", "network", "auth")   # a read error, not a finished call
MAX_FAILS = 15                 # consecutive polls with neither billing nor ledger readable; a Mac sleep gap is not one
RATE_L40S = 0.000542 + 4 * 0.0000131 + 32 * 0.00000222
RATE_H100 = 0.001097 + 4 * 0.0000131 + 16 * 0.00000222
RUN_TASKS = ["level1__100_HingeLoss", "level1__99_TripletMarginLoss"]
SEEDS_ALL = list(range(4, 14))         # ten new sampling seeds; Exp03 used 1, 2, 3
CODE = ["exp04_modal.py", "ctl.py", "analyze.py", "harness.py", "common.py", "summarize.py", "requirements-ncu.lock.txt",
        "requirements-vllm.lock.txt"]
# From Exp03's records (decision_rule.json, budget): H100 seconds per candidate on these two tasks, Exp03 seed eval seconds,
# Exp03's slowest arm, and Exp03's billed re-timing cost per job.
H_PER_CAND = {"F0": 3.05, "F2_processed": 4.83}
EXP03_SEED_EVAL_S = {"level1__100_HingeLoss": 4.98, "level1__99_TripletMarginLoss": 4.02}
EXP03_ARM_MAIN_S, EXP03_ARM_CANDS = 414.4, 96
BILL_OVER_LEDGER = 1.12
RETIME_USD_PER_JOB = 0.3587 / 52


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def run(args, timeout=180, **kw):
    return subprocess.run(args, env=ENV, cwd=HERE, capture_output=True, text=True, timeout=timeout, **kw)


def sha(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


# ------------------------------------------------------------------ billing and ledger

def billing_rows():
    rows = []
    for when in ("today", "yesterday"):
        out = run(["modal", "billing", "report", "--for", when, "--json"] + PROFILE)
        if out.returncode:
            raise RuntimeError(out.stderr.strip()[:200])
        rows += [dict(r, period=when) for r in json.loads(out.stdout)]
    return rows


def billed():
    rows = billing_rows()
    mine = [r for r in rows if r.get("description") == APP]
    today = sum(float(r["cost"]) for r in rows if r["period"] == "today")
    return round(sum(float(r["cost"]) for r in mine), 4), round(today, 4), mine


def costlog():
    """Every container's ledger record on the volume. Raises if the volume cannot be read; [] if the folder is absent."""
    with tempfile.TemporaryDirectory() as tmp:
        r = run(["modal", "volume", "get", "--force", VOLUME, "costlog", tmp + "/"] + PROFILE, timeout=300)
        if r.returncode:
            if "No such file" in r.stderr or "not found" in r.stderr.lower():
                return []
            raise RuntimeError(r.stderr.strip()[:200])
        return sorted((json.loads(p.read_text()) for p in Path(tmp).rglob("*.json")), key=lambda x: x["start"])


def spend():
    b, today, _ = billed()
    est = round(sum(r["usd_est"] for r in costlog()), 4)
    return b, est, max(b, est), today


def snapshot(name):
    rows = billing_rows()
    LOGS.mkdir(exist_ok=True)
    mine = [r for r in rows if r.get("description") == APP]
    topic = [r for r in rows if str(r.get("description", "")).startswith("irb05")]
    out = dict(taken=stamp(), app_total=round(sum(float(r["cost"]) for r in mine), 4),
               today_total_all_apps_utc=round(sum(float(r["cost"]) for r in rows if r["period"] == "today"), 4),
               topic05_rows_today_and_yesterday=topic, app_rows=mine)
    (LOGS / f"billing_{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k in ("taken", "app_total", "today_total_all_apps_utc")}))
    return 0


# ------------------------------------------------------------------ deploy and spawn

SPAWN = """
import json, sys, modal
f = modal.Function.from_name({app!r}, sys.argv[1])
for args in json.loads(open(sys.argv[2]).read()):
    print(f.spawn(*args).object_id)
"""

CALL_STATE = """
import sys, modal, modal.exception
for cid in sys.argv[1:]:
    try:
        modal.FunctionCall.from_id(cid).get(timeout=0)
        print(cid, "done")
    except (TimeoutError, modal.exception.TimeoutError):
        print(cid, "running")
    except Exception as e:
        print(cid, "error", type(e).__name__, str(e)[:160].replace(chr(10), " "))
"""


def deploy():
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / "deploy.log", "a") as f:
        f.write(f"# {stamp()} modal deploy exp04_modal.py --profile {PROFILE[1]}\n")
        f.flush()
        rc = subprocess.run(["modal", "deploy", "exp04_modal.py"] + PROFILE, env=ENV, cwd=HERE, stdout=f, stderr=subprocess.STDOUT,
                            timeout=1800).returncode
        f.write(f"# deploy exit code {rc} at {stamp()}\n")
    if rc:
        print(open(LOGS / "deploy.log").read()[-2000:])
    return rc


def spawn(phase, fn, arg_list):
    """arg_list: one positional-argument list per call. Call ids go to logs/calls.json under the phase."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, dir=str(RES)) as tf:
        tf.write(json.dumps(arg_list))
        argf = tf.name
    try:
        r = run([sys.executable, "-c", SPAWN.format(app=APP), fn, argf], timeout=600)
    finally:
        os.unlink(argf)
    if r.returncode:
        print(r.stderr[-1500:])
        return r.returncode
    ids = r.stdout.strip().splitlines()[-len(arg_list):]
    calls = json.loads((LOGS / "calls.json").read_text()) if (LOGS / "calls.json").exists() else []
    for cid, a in zip(ids, arg_list):
        calls.append(dict(phase=phase, fn=fn, call_id=cid, at=stamp(), arg_head=json.dumps(a)[:200]))
    (LOGS / "calls.json").write_text(json.dumps(calls, indent=1))
    print("spawned", phase, fn, ids)
    return 0


def call_states(ids):
    r = run([sys.executable, "-c", CALL_STATE] + list(ids), timeout=300)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[-300:])
    out = {}
    for line in r.stdout.strip().splitlines():
        parts = line.split(" ", 2)
        out[parts[0]] = parts[1] if len(parts) == 2 else parts[1] + ": " + parts[2]
    return out


def stop():
    r = run(["modal", "app", "stop", "-y", APP] + PROFILE, timeout=120)
    print(stamp(), "modal app stop -y", APP, "exit", r.returncode, r.stderr.strip()[:200], flush=True)
    return r.returncode


# ------------------------------------------------------------------ guard

def guardloop(phase):
    """Polls every minute. Stops the app when max(billed, ledger) reaches GUARD_USD, or after MAX_FAILS consecutive polls
    in which neither billing nor the ledger could be read; a successful read resets the count, and a gap while the Mac
    slept is logged, not counted. A call state that cannot be read is unknown, never finished. Today's spend over all
    apps is logged, never a stop. Returns when every call of the phase has finished, after stopping the app."""
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"guard_{phase}.log", "a")

    def say(x):
        log.write(f"{stamp()} {x}\n")
        log.flush()

    say(f"start pid {os.getpid()} phase {phase} guard {GUARD_USD} hard {HARD_USD} max consecutive failed reads {MAX_FAILS}")
    fails, last, t_prev = 0, dict(b=0.0, est=0.0), time.time()
    while True:
        if time.time() - t_prev > 300:
            say(f"resumed after a {time.time() - t_prev:.0f} s gap (Mac asleep?), not counted as a failure")
        t_prev = time.time()
        states, running = {}, None
        try:
            calls = [c for c in json.loads((LOGS / "calls.json").read_text()) if c["phase"] == phase]
            states = call_states([c["call_id"] for c in calls])
            if len(states) != len(calls) or any(x.startswith("error") and any(w in x.lower() for w in UNKNOWN_WORDS)
                                                for x in states.values()):
                say(f"call state unreadable, treated as unknown: {list(states.values())}")
                states, running = {}, None
            else:
                running = [i for i, x in states.items() if x == "running"]
        except Exception as e:
            say(f"call state read failed: {str(e)[:160]}")
        try:
            b, today, _ = billed()
            last["b"] = max(last["b"], b)
            bill_ok = True
        except Exception as e:
            say(f"billing read failed: {str(e)[:160]}")
            today, bill_ok = None, False
        try:
            last["est"] = max(last["est"], sum(r["usd_est"] for r in costlog()))
            led_ok = True
        except Exception as e:
            say(f"ledger read failed: {str(e)[:160]}")
            led_ok = False
        fails = 0 if (bill_ok or led_ok) else fails + 1
        top = max(last["b"], last["est"])
        say(f"billed {last['b']:.3f} ledger {last['est']:.3f} top {top:.3f} today_all_apps_utc {today} (logged only) "
            f"fails {fails} running {running} states {list(states.values())}")
        if top >= GUARD_USD:
            say("GUARD: spend reached the guard, stopping the app")
            stop()
            return 2
        if fails >= MAX_FAILS:
            say(f"GUARD: {MAX_FAILS} consecutive failed reads, stopping the app to be safe")
            stop()
            return 4
        if running == [] and states:
            say("all calls of the phase finished, stopping the app")
            stop()
            return 0
        time.sleep(60)


# ------------------------------------------------------------------ probe records and the plan

def latest_probe(kind):
    ps = sorted((RES / "probes").glob(f"{kind}_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
    return [json.loads(p.read_text()) for p in ps]


def trim_ev(ev):
    ev = dict(ev)
    ev.pop("sets", None)
    if ev.get("profile"):
        ev["profile"] = {k: v for k, v in ev["profile"].items() if k in ("rc", "seconds", "export_seconds", "n_kernels", "kernels",
                                                                        "processed_text", "reason", "passes")}
    return ev


def project(n_seeds, spent_now, r):
    cand = 3 * 2 * n_seeds * 4                                   # per condition: models x tasks x seeds x turns
    h100 = sum(cand * H_PER_CAND[c] * r * 1.25 * RATE_H100 for c in C.CONDITIONS)
    per_arm = 2 * 2 * n_seeds * 4
    l40s = 3 * (300 + EXP03_ARM_MAIN_S * per_arm / EXP03_ARM_CANDS + 60) * RATE_L40S
    main = BILL_OVER_LEDGER * (h100 + l40s)
    trajs = 3 * 2 * 2 * n_seeds
    rt = (trajs / 2 + 3 * 2) * RETIME_USD_PER_JOB
    return dict(seeds=n_seeds, candidates=2 * cand, h100_usd=round(h100, 3), l40s_usd=round(l40s, 3), main_usd=round(main, 3),
                retime_usd=round(rt, 3), spent_now=round(spent_now, 4), projected_usd=round(spent_now + main + rt, 3))


def plan():
    """Seed admission and the budget rule, as decision_rule.json states them. Reads probe records only."""
    recs = latest_probe("all")
    if not recs or not recs[-1].get("seeds"):
        sys.exit("no seed check record")
    seeds_ev = recs[-1]["seeds"]
    out = {}
    for task in RUN_TASKS:
        ev = seeds_ev.get(task)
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
        print(task, out[task]["admitted"], why, round(ev["speedup"], 3) if ev and ev.get("speedup") else None)
    (HERE / "seeds.json").write_text(json.dumps(out, indent=1))
    adm = [t for t in RUN_TASKS if out[t]["admitted"]]
    if len(adm) < 2:
        print("NO_SEEDS: a task's seed was not admitted; no model is called")
        return 0
    eval_s = {t: out[t]["ev"]["h100_seconds"] - ((out[t]["ev"]["profile"] or {}).get("seconds", 0) + (out[t]["ev"]["profile"] or {}).get("export_seconds", 0))
              for t in RUN_TASKS}
    r = max(1.0, statistics.mean(eval_s[t] / EXP03_SEED_EVAL_S[t] for t in RUN_TASKS))
    b, est, s, today = spend()
    plans = [project(n, s, r) for n in range(10, 5, -1)]
    chosen = next((x for x in plans if x["projected_usd"] <= PLAN_MAX), None)
    res = dict(at=stamp(), billed=b, ledger=est, spent_counted=s, today_all_apps_utc=today, seed_eval_s=eval_s, eval_ratio=r,
               plans=plans, chosen=chosen)
    (RES / "plan.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not chosen:
        print("NO_BUDGET: no plan with at least 6 seeds fits")
        return 0
    if chosen["seeds"] < 10:
        print(f"PROJECTION ABOVE ${PLAN_MAX} AT 10 SEEDS: the cut to {chosen['seeds']} seeds needs a hashed amendment before the main run")
    (HERE / "run_config.json").write_text(json.dumps(dict(models=C.MODELS, tasks=RUN_TASKS, turns=4, conds=C.CONDITIONS,
                                                          seeds=SEEDS_ALL[:chosen["seeds"]], max_tokens=4096, eval_timeout=45,
                                                          ncu_timeout=60, concurrency=36, eval_inflight=3,
                                                          projected_usd=chosen["projected_usd"]), indent=1) + "\n")
    print((HERE / "run_config.json").read_text())
    return 0


# ------------------------------------------------------------------ results

def vol_get(name, dest, timeout=1800):
    r = run(["modal", "volume", "get", "--force", VOLUME, name, str(dest) + "/"] + PROFILE, timeout=timeout)
    print(name, "ok" if r.returncode == 0 else r.stderr.strip()[-300:])
    return r.returncode


def costs():
    recs = costlog()
    est = round(sum(r["usd_est"] for r in recs), 4)
    total, today, rows = billed()
    RES.mkdir(exist_ok=True)
    (RES / "billing.json").write_text(json.dumps(dict(rows=rows, total_usd=total, ledger_usd=est, ledger=recs, today_all_apps_utc=today,
                                                      read_at=stamp()), indent=1))
    for r in recs:
        print(f"{r['fn']:12s} {r['stage']:7s} {r['seconds']:8.1f} s  h100 {r.get('h100_s', 0):8.1f} s  ${r['usd_est']:.4f}")
    print(f"ledger ${est}; Modal billing for {APP} ${total} over {len(rows)} rows; today all apps ${today}")
    return 0


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    job, a = sys.argv[1], sys.argv[2:]
    LOGS.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    if job == "hash-rule":
        p = LOGS / "decision_rule_sha256_at_write.log"
        if p.exists():
            sys.exit("already logged: " + p.read_text())
        p.write_text(f"{sha('decision_rule.json')}  decision_rule.json\nwritten {stamp()} ({time.strftime('%H:%M:%S UTC', time.gmtime())}), "
                     f"before any probe, seed check, model call or other GPU job of Exp04\n")
        print(p.read_text())
        return 0
    if job == "check":
        logged = (LOGS / "decision_rule_sha256_at_write.log").read_text().split()[0]
        now = sha("decision_rule.json")
        print(now, "matches" if now == logged else "DIFFERS FROM", logged)
        return 0 if now == logged else 1
    if job == "snapshot":
        return snapshot(a[0])
    if job == "spawn-probe":
        if not (LOGS / "decision_rule_sha256_at_write.log").exists():
            sys.exit("refused: hash the rule first")
        return deploy() or spawn("probe", "probe_remote", [["all", 900], ["noise", 300]])
    if job == "pull-probe":
        return vol_get("probes", RES)
    if job == "plan":
        return plan()
    if job == "freeze":
        p = LOGS / "frozen_sha256_before_main.log"
        if p.exists():
            sys.exit("already frozen: " + p.read_text())
        seeds = sorted(str(x.relative_to(HERE)) for x in (HERE / "kernels").glob("*.py"))
        tasks = sorted(str(x.relative_to(HERE)) for x in (HERE / "tasks").glob("*.py"))
        amend = sorted(str(x.relative_to(HERE)) for x in HERE.glob("AMENDMENT-*.md"))
        names = ["decision_rule.json", "seeds.json", "run_config.json"] + amend + seeds + tasks + CODE
        p.write_text(f"frozen {stamp()}, before any model call\n" + "\n".join(f"{sha(n)}  {n}" for n in names) + "\n")
        print(p.read_text())
        return 0
    if job == "spawn-arms":
        if not (LOGS / "frozen_sha256_before_main.log").exists():
            sys.exit("refused: freeze first")
        rc = json.loads((HERE / "run_config.json").read_text())
        seeds = json.loads((HERE / "seeds.json").read_text())
        b, est, s, today = spend()
        print(f"billed {b} ledger {est} counted {s}; today all apps {today} (logged only)")
        if s >= IN_APP_USD - 3.0:
            sys.exit("refused: too little room under the in-app stop")
        cfg = dict(rc, spent_before=s, seed_records={t: dict(code=seeds[t]["code"], ev=seeds[t]["ev"]) for t in rc["tasks"]})
        (RES / "main_cfg.json").write_text(json.dumps(cfg, indent=1))
        return deploy() or spawn("arms", "arm_remote", [[dict(cfg, model=m), 3000] for m in rc["models"]])
    if job == "spawn-rerun":                    # AMENDMENT-1: the crashed trajectories, in full, from turn 1
        if not (LOGS / "amendment1_sha256.log").exists():
            sys.exit("refused: hash AMENDMENT-1.md first")
        rr = json.loads((HERE / "rerun_list.json").read_text())
        cfg0 = json.loads((RES / "main_cfg.json").read_text())
        b, est, s, today = spend()
        print(f"billed {b} ledger {est} counted {s}; today all apps {today} (logged only)")
        if s >= IN_APP_USD - 1.0:
            sys.exit("refused: too little room under the in-app stop")
        args = []
        for m in cfg0["models"]:
            only = [x[1:] for x in rr if x[0] == m]
            if only:
                args.append([dict(cfg0, model=m, only=only, stage="rerun", root_name="main_rerun", spent_before=s), 1800])
        return deploy() or spawn("rerun", "arm_remote", args)
    if job == "pull-rerun":
        return vol_get("main_rerun", RES)
    if job == "guardloop":
        return guardloop(a[0])
    if job == "pull":
        out = RES / "main"
        out.mkdir(parents=True, exist_ok=True)
        vol_get("main", RES)
        vol_get("retime", RES)
        return costs()
    if job == "spawn-retime":
        jobs = json.loads((RES / "retime_jobs.json").read_text())
        b, est, s, today = spend()
        print(f"billed {b} ledger {est} counted {s}")
        if s >= IN_APP_USD - 0.3:
            sys.exit("refused: too little room under the in-app stop")
        return deploy() or spawn("retime", "retime_remote", [[jobs, s, 900]])
    if job == "costs":
        return costs()
    if job == "status":
        print("billed, ledger, counted, today all apps:", spend())
        if (LOGS / "calls.json").exists():
            print("calls:", call_states([c["call_id"] for c in json.loads((LOGS / "calls.json").read_text())]))
        return 0
    if job == "stop":
        return stop()
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
