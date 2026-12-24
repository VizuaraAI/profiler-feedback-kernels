"""Exp02's Modal and file chores in one python3 entry point. Every modal command carries the profile flag. Launch output goes to logs/<name>.log.

    python3 ctl.py check                 compare the rule's hash with the logged one
    python3 ctl.py download | screen | select <coder30|qwen9>
    python3 ctl.py probe all|noise <tag>
    python3 ctl.py choose                apply the rule's model choice and the cut rule, write run_config.json
    python3 ctl.py freeze                hash run_config.json, selected_tasks.json and the code before the main run
    python3 ctl.py arm | gate | sonnet | retime-jobs | retime
    python3 ctl.py pull <name>           copy records from the volume into results/
    python3 ctl.py spent | status | stop
    python3 ctl.py guard <seconds>       loop: stop our apps if billed spend reaches the guard, until no app of ours runs
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS, RES = HERE / "logs", HERE / "results"
APP = VOLUME = "irb05-exp02"
PROFILE = ["--profile", os.environ.get("MODAL_PROFILE", "default")]
BUDGET, HARD_STOP, GUARD, PLAN_MAX = 8.0, 10.0, 9.5, 7.6
RATE_L40S = 0.000542 + 4 * 0.0000131 + 32 * 0.00000222
RATE_H100 = 0.001097 + 4 * 0.0000131 + 16 * 0.00000222
EVAL_TIMEOUT = 45
RESERVE_SONNET_RETIME = 1.2      # room kept for the Sonnet arm's H100 time and the re-timing


def modal(args, **kw):
    """Each modal subcommand takes the profile flag, so it goes after the subcommand words."""
    return subprocess.run(["modal"] + args + PROFILE, cwd=HERE, **kw)


def launch(name, args):
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / f"{name}.log", "a") as f:
        f.write(f"# modal {' '.join(args)} {' '.join(PROFILE)} at {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        f.flush()
        rc = subprocess.run(["modal", args[0]] + PROFILE + args[1:], stdout=f, stderr=subprocess.STDOUT, cwd=HERE).returncode
        f.write(f"# exit code {rc}\n")
    print(name, "exit code", rc)
    return rc


def ledger():
    with tempfile.TemporaryDirectory() as tmp:
        r = modal(["volume", "get", "--force", VOLUME, "costlog", tmp + "/"], capture_output=True, text=True)
        if r.returncode:
            return []
        return sorted((json.loads(p.read_text()) for p in Path(tmp).rglob("*.json")), key=lambda x: x["start"])


def billing():
    r = modal(["billing", "report", "--for", "today", "--json"], capture_output=True, text=True)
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
    out = modal(["app", "list", "--json"], capture_output=True, text=True).stdout
    return [x for x in json.loads(out) if x.get("description") == APP and x.get("state") != "stopped"]


def hash_files(names):
    return [f"{hashlib.sha256((HERE / n).read_bytes()).hexdigest()}  {n}" for n in names]


def stamp():
    return subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()


CODE = ["analyze.py", "exp02_modal.py", "select_tasks.py", "harness.py", "common.py", "summarize.py", "ctl.py", "requirements-ncu.lock.txt", "requirements-vllm.lock.txt"]


def stop():
    out = []
    for x in apps():
        rc = modal(["app", "stop", "--yes", x["app_id"]]).returncode
        out.append((x["app_id"], rc))
    print("stopped", out, "; still running:", [(x["app_id"], x["state"]) for x in apps()])


def choose():
    """The rule's model choice, then the cut rule. The cut rule reads throughput and cost only."""
    out = {}
    for key in ("coder30", "qwen9"):
        for prm in ("P0", "P1"):
            recs = [json.loads(q.read_text()) for q in (RES / f"selection_{key}" / "cands").glob(f"{prm}_*.json")]
            v = sum((r.get("eval") or {}).get("verdict") == "verified" for r in recs)
            ran = v + sum((r.get("eval") or {}).get("verdict") == "wrong" for r in recs)
            out[f"{key}/{prm}"] = dict(n=len(recs), verified=v, ran=ran, passes=(ran >= 6 and v >= 2),
                                       h100_s=sum((r.get("eval") or {}).get("h100_seconds", 0) for r in recs) / max(1, len(recs)),
                                       tokens=sum(r.get("completion_tokens") or 0 for r in recs) / max(1, len(recs)), no_code=sum(not r.get("code") for r in recs),
                                       hit_limit=sum(r.get("finish_reason") == "length" for r in recs))
        out[f"{key}/meta"] = json.loads((RES / f"selection_{key}" / "meta.json").read_text())
    order = {"coder30": 1, "qwen9": 0}      # the smaller model wins a full tie
    pick = None
    for prm in ("P0", "P1"):
        good = [k for k in ("coder30", "qwen9") if out[f"{k}/{prm}"]["passes"]]
        if good:
            k = sorted(good, key=lambda k: (-out[f"{k}/{prm}"]["verified"], -out[f"{k}/{prm}"]["ran"], order[k]))[0]
            pick = dict(model=k, prompt=prm)
            break
    print(json.dumps({k: v for k, v in out.items() if "meta" not in k}, indent=1))
    res = dict(selection=out, pick=pick)
    (RES / "selection.json").write_text(json.dumps(res, indent=1))
    if not pick:
        print("FLOOR: no model passes on either prompt")
        return 0
    s = spent()[0]
    m = out[f"{pick['model']}/{pick['prompt']}"]
    meta = out[f"{pick['model']}/meta"]
    # tokens per second while requests are in flight; the stage's wall time also holds evaluation waits
    spans = sorted((r["t_start"], r["t_end"]) for r in (json.loads(q.read_text()) for q in (RES / f"selection_{pick['model']}" / "cands").glob("*.json")) if r.get("t_start"))
    busy, end = 0.0, 0.0
    for a0, b0 in spans:
        busy += max(0.0, b0 - max(a0, end))
        end = max(end, b0)
    tps = meta["tokens"] / busy
    pa = json.loads((RES / "probe_a.json").read_text())
    prof_s = pa["ncu_seed"]["h100_seconds"] - pa["ncu_seed"]["eval_seconds"]
    # H100 seconds per candidate in the smoke test, with hung candidates counted at the main arm's timeout (amendment 1)
    cand_s = [(json.loads(q.read_text()).get("eval") or {}).get("h100_seconds", 0.0) for q in (RES / f"selection_{pick['model']}" / "cands").glob(f"{pick['prompt']}_*.json")]
    h0 = sum(min(x, EVAL_TIMEOUT) for x in cand_s) / len(cand_s)
    tasks = json.loads((HERE / "selected_tasks.json").read_text())
    plan = []
    for n, t in ((8, 5), (8, 4), (6, 4)):
        n = min(n, len(tasks))
        c = n * 9 * t
        h = c * (h0 + (2 / 3) * prof_s)
        wall = meta.get("server_ready_s", 240) + max(h / 2, c * m["tokens"] / tps)
        proj = s + h * RATE_H100 + wall * RATE_L40S + 1.2
        plan.append(dict(tasks=n, turns=t, candidates=c, projected_usd=round(proj, 2)))
    print(json.dumps(dict(spent=s, tps=tps, h0=h0, prof_s=prof_s, plan=plan), indent=1))
    chosen = next((x for x in plan if x["projected_usd"] <= PLAN_MAX), None)
    res["plan"] = plan
    res["plan_inputs"] = dict(spent=s, tps=tps, h0=h0, prof_s=prof_s)
    (RES / "selection.json").write_text(json.dumps(res, indent=1))
    if not chosen:
        print("NO_BUDGET: the cut rule finds no plan")
        return 0
    (HERE / "run_config.json").write_text(json.dumps(dict(pick, tasks=tasks[:chosen["tasks"]], turns=chosen["turns"], projected_usd=chosen["projected_usd"], eval_timeout=EVAL_TIMEOUT, ncu_timeout=60), indent=1) + "\n")
    print((HERE / "run_config.json").read_text())
    return 0


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    job, a = sys.argv[1], sys.argv[2:]
    if job == "check":
        p = LOGS / "decision_rule_sha256_at_write.log"
        now = hashlib.sha256((HERE / "decision_rule.json").read_bytes()).hexdigest()
        logged = p.read_text().split()[0]
        print(now, "matches" if now == logged else "DIFFERS FROM", logged)
        return 0 if now == logged else 1
    if job == "freeze":
        p = LOGS / "run_config_sha256_before_main.log"
        if p.exists():
            sys.exit("already frozen: " + p.read_text())
        p.write_text(f"frozen {stamp()}, before any main-run candidate\n" + "\n".join(hash_files(["run_config.json", "selected_tasks.json", "decision_rule.json"] + CODE)) + "\n")
        print(p.read_text())
        return 0
    if job == "download":
        return launch("download", ["run", "--detach", "exp02_modal.py::download"])
    if job == "screen":
        names = sorted(q.stem for q in (HERE / "tasks").glob("level1__*.py") if q.stem not in ("level1__40_LayerNorm", "level1__88_MinGPTNewGelu", "level1__26_GELU_", "level1__23_Softmax"))
        RES.mkdir(exist_ok=True)
        nf = RES / "pool_names.json"
        nf.write_text(json.dumps(names))
        return launch("screen", ["run", "exp02_modal.py::screen", "--names-file", str(nf), "--out", str(RES / "screen.json"), "--limit-s", "600"])
    if job == "probe":
        tf = HERE / ("selected_tasks_screen.json" if a[0] == "all" else "selected_tasks.json")
        return launch(f"probe_{a[1]}", ["run", "exp02_modal.py::probe", "--stage", a[0], "--limit-s", {"all": "900", "noise": "300"}[a[0]], "--out", str(RES / f"probe_{a[1]}.json"), "--tasks-file", str(tf)])
    if job == "select":
        return launch(f"select_{a[0]}", ["run", "exp02_modal.py::select_model", "--key", a[0], "--limit-s", "1000"])
    if job == "choose":
        return choose()
    if job == "arm":
        rc = json.loads((HERE / "run_config.json").read_text())
        s, est, bill, _, _ = spent()
        room = HARD_STOP - s - RESERVE_SONNET_RETIME
        rate = RATE_L40S + 2 * RATE_H100
        limit = int(room / rate)
        print(f"spent {s}; room for this stage {room:.2f}; worst-case rate {rate:.5f} per s; limit {limit} s")
        if limit < 600:
            sys.exit("refused: too little room under the hard stop")
        cfg = dict(name="main_small", model=rc["model"], prompt=rc["prompt"], tasks=rc["tasks"], turns=rc["turns"], eval_timeout=rc["eval_timeout"], ncu_timeout=rc["ncu_timeout"], conds=["F0", "F2_raw", "F2_processed"], seeds=[1, 2, 3], concurrency=36, eval_inflight=4)
        cp = RES / "main_small_cfg.json"
        cp.write_text(json.dumps(cfg, indent=1))
        return launch("arm_main", ["run", "--detach", "exp02_modal.py::arm4b", "--cfg-file", str(cp), "--limit-s", str(limit)])
    if job == "gate":
        return subprocess.run([sys.executable, str(HERE / "analyze.py"), "gate"]).returncode
    if job == "sonnet":
        rc = json.loads((HERE / "run_config.json").read_text())
        if not json.loads((RES / "gate.json").read_text())["passes"]:
            sys.exit("refused: the counter gate did not pass, so the rule does not need this arm")
        cfg = dict(name="main_sonnet", tasks=rc["tasks"], turns=rc["turns"], prompt=rc["prompt"], eval_timeout=rc["eval_timeout"], ncu_timeout=rc["ncu_timeout"], conds=["F0", "F2_processed"], seeds=[1], max_usd=5.40, worst_call_usd=0.13, max_tokens=8192, concurrency=8)
        cp = RES / "main_sonnet_cfg.json"
        cp.write_text(json.dumps(cfg, indent=1))
        return launch("sonnet_main", ["run", "exp02_modal.py::sonnet", "--cfg-file", str(cp), "--limit-s", "2000"])
    if job == "retime-jobs":
        return subprocess.run([sys.executable, str(HERE / "analyze.py"), "retime-jobs"]).returncode
    if job == "retime":
        s = spent()[0]
        limit = int(min((HARD_STOP - s) / (2 * RATE_H100), 900))
        print(f"spent {s}; limit {limit} s")
        if limit < 120:
            sys.exit("refused: too little room under the hard stop")
        return launch("retime", ["run", "exp02_modal.py::retime", "--jobs-file", str(RES / "retime_jobs.json"), "--out-file", str(RES / "retime.jsonl"), "--limit-s", str(limit)])
    if job == "pull":
        names = a or ["main_small"]
        for name in names:
            (RES / name).mkdir(parents=True, exist_ok=True)
            for sub in ("traj", "cands", "meta.json", "server.log"):
                r = modal(["volume", "get", "--force", VOLUME, f"{name}/{sub}", str(RES / name) + "/"], capture_output=True, text=True)
                print(name, sub, "ok" if r.returncode == 0 else "absent")
        s, est, bill, recs, rows = spent()
        (RES / "billing.json").write_text(json.dumps(dict(rows=rows, total_usd=bill, ledger_usd=est, ledger=recs), indent=1))
        print("billing", bill, "ledger", est)
        return 0
    if job == "spent":
        s, est, bill, recs, rows = spent()
        for r in recs:
            print(f"{r['fn']:18s} {r['seconds']:8.1f} s  ${r['usd_est']:.4f}")
        print(f"ledger ${est}; Modal billing ${bill} over {len(rows)} rows; counted ${s}; budget ${BUDGET}, hard stop ${HARD_STOP}")
        return 0
    if job == "guard":
        every = int(a[0])
        while True:
            bill, _ = billing()
            run = apps()
            print(stamp(), "billed", bill, "apps", len(run), flush=True)
            if bill is not None and bill >= GUARD:
                print("GUARD: stopping our apps", flush=True)
                stop()
                return 0
            if not run:
                print("no app of ours is running", flush=True)
                return 0
            time.sleep(every)
    if job == "status":
        print([(x.get("app_id"), x.get("state"), x.get("tasks")) for x in apps()])
        return 0
    if job == "stop":
        stop()
        return 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
