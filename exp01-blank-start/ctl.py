"""Exp01's Modal and file chores in one python3 entry point. Every modal command carries --profile, from MODAL_PROFILE.
Launch output goes to logs/<name>.log.

    python3 ctl.py hash                    write the SHA-256 of decision_rule.json and the code to logs/ (refuses if it exists)
    python3 ctl.py check                   compare the rule's hash with the logged one
    python3 ctl.py freeze                  hash run_config.json and the code just before the main run (refuses if it exists)
    python3 ctl.py download
    python3 ctl.py probe all|noise <tag>   the H100 smoke test
    python3 ctl.py arm4b-smoke
    python3 ctl.py sonnet-smoke
    python3 ctl.py arm4b                   the main 4B arm, with its limit worked out from what has been spent
    python3 ctl.py sonnet
    python3 ctl.py retime-jobs             write the re-timing jobs from the records (hash check first)
    python3 ctl.py retime
    python3 ctl.py pull [name]             copy records (not checkpoints or reports) from the volume into results/
    python3 ctl.py spent                   our ledger and Modal's billing rows for this app
    python3 ctl.py guard <seconds>         loop: stop our apps if billed spend reaches the guard, until no app of ours runs
    python3 ctl.py status | stop           apps named irb05-exp01, and only those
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
APP = VOLUME = "irb05-exp01"
PROFILE = ["--profile", os.environ.get("MODAL_PROFILE", "default")]
BUDGET, HARD_STOP, GUARD = 15.0, 18.0, 17.0
RATE_L40S = 0.000542 + 4 * 0.0000131 + 32 * 0.00000222
RATE_H100 = 0.001097 + 4 * 0.0000131 + 16 * 0.00000222
RESERVE_SONNET_RETIME = 3.0      # room kept for the Sonnet arm's H100 time and the re-timing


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


CODE = ["analyze.py", "exp01_modal.py", "harness.py", "common.py", "summarize.py", "ctl.py", "requirements-ncu.lock.txt", "requirements-vllm.lock.txt"]


def stop():
    out = []
    for x in apps():
        rc = modal(["app", "stop", "--yes", x["app_id"]]).returncode
        out.append((x["app_id"], rc))
    print("stopped", out, "; still running:", [(x["app_id"], x["state"]) for x in apps()])


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    job, a = sys.argv[1], sys.argv[2:]
    if job in ("hash", "check"):
        p = LOGS / "decision_rule_sha256_at_write.log"
        now = hashlib.sha256((HERE / "decision_rule.json").read_bytes()).hexdigest()
        if job == "check":
            logged = p.read_text().split()[0]
            print(now, "matches" if now == logged else "DIFFERS FROM", logged)
            return 0 if now == logged else 1
        if p.exists():
            sys.exit("already hashed: " + p.read_text())
        LOGS.mkdir(exist_ok=True)
        p.write_text(f"{now}  decision_rule.json  written {stamp()}\n" + "\n".join(x + "  at the same time, for the record" for x in hash_files(CODE)) + "\n")
        print(p.read_text())
        return 0
    if job == "freeze":
        p = LOGS / "run_config_sha256_before_main.log"
        if p.exists():
            sys.exit("already frozen: " + p.read_text())
        p.write_text(f"frozen {stamp()}, before any main-run candidate\n" + "\n".join(hash_files(["run_config.json", "decision_rule.json"] + CODE)) + "\n")
        print(p.read_text())
        return 0
    if job == "download":
        return launch("download", ["run", "--detach", "exp01_modal.py::download"])
    if job == "probe":
        return launch(f"probe_{a[1]}", ["run", "exp01_modal.py::probe", "--stage", a[0], "--limit-s", {"all": "1100", "noise": "400", "ncu": "240"}[a[0]],
                                        "--out", str(RES / f"probe_{a[1]}.json")])
    if job == "arm4b-smoke":
        rc = json.loads((HERE / "run_config.json").read_text())["arm4b"]
        cfg = dict(rc, name="smoke4b", a1=False, tasks=["level1__40_LayerNorm", "level2__12_Gemm_Multiply_LeakyReLU"], conds=["F2_processed"], seeds=[93, 94], turns=2)
        cp = RES / "smoke4b_cfg.json"
        RES.mkdir(exist_ok=True)
        cp.write_text(json.dumps(cfg, indent=1))
        return launch("arm4b_smoke", ["run", "exp01_modal.py::arm4b", "--cfg-file", str(cp), "--limit-s", "900"])
    if job == "sonnet-smoke":
        rc = json.loads((HERE / "run_config.json").read_text())["sonnet"]
        cfg = dict(rc, name="smoke_sonnet", tasks=["level1__40_LayerNorm"], conds=["F2_processed"], seeds=[91], turns=1, concurrency=1)
        cp = RES / "smoke_sonnet_cfg.json"
        cp.write_text(json.dumps(cfg, indent=1))
        return launch("sonnet_smoke", ["run", "exp01_modal.py::sonnet", "--cfg-file", str(cp), "--limit-s", "400"])
    if job == "arm4b":
        s, est, bill, _, _ = spent()
        room = HARD_STOP - s - RESERVE_SONNET_RETIME
        rate = RATE_L40S + 2 * RATE_H100
        limit = int(room / rate)
        print(f"spent {s}; room for this stage {room:.2f}; worst-case rate {rate:.5f} per s; limit {limit} s")
        if limit < 600:
            sys.exit("refused: too little room under the hard stop")
        limit = min(limit, json.loads((HERE / "run_config.json").read_text())["arm4b_max_seconds"])
        rc = json.loads((HERE / "run_config.json").read_text())["arm4b"]
        cfg = dict(rc, name="main4b", tasks=__import__("common").TASKS, conds=__import__("common").CONDITIONS, seeds=__import__("common").SEEDS_4B, a1=True)
        cp = RES / "main4b_cfg.json"
        cp.write_text(json.dumps(cfg, indent=1))
        return launch("arm4b_main", ["run", "--detach", "exp01_modal.py::arm4b", "--cfg-file", str(cp), "--limit-s", str(limit)])
    if job == "sonnet":
        rc = json.loads((HERE / "run_config.json").read_text())
        cfg = dict(rc["sonnet"], name="main_sonnet", tasks=__import__("common").TASKS, conds=__import__("common").SONNET_CONDITIONS, seeds=[1])
        cp = RES / "main_sonnet_cfg.json"
        cp.write_text(json.dumps(cfg, indent=1))
        return launch("sonnet_main", ["run", "exp01_modal.py::sonnet", "--cfg-file", str(cp), "--limit-s", str(rc["sonnet_max_seconds"])])
    if job == "retime-jobs":
        return subprocess.run([sys.executable, str(HERE / "analyze.py"), "retime-jobs"]).returncode
    if job == "retime":
        s = spent()[0]
        limit = int(min((HARD_STOP - s) / (2 * RATE_H100), 1500))
        print(f"spent {s}; limit {limit} s")
        if limit < 120:
            sys.exit("refused: too little room under the hard stop")
        return launch("retime", ["run", "exp01_modal.py::retime", "--jobs-file", str(RES / "retime_jobs.json"), "--out-file", str(RES / "retime.jsonl"), "--limit-s", str(limit)])
    if job == "pull":
        names = a or ["main4b"]
        for name in names:
            (RES / name).mkdir(parents=True, exist_ok=True)
            for sub in ("traj", "a1_samples", "meta.json", "server.log"):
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
