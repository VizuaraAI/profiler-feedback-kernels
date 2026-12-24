"""Exp04 for topic 05: more seeds on the two tasks with room. Exp03's code with two changes of substance, the task set
(HingeLoss and TripletMarginLoss) and the sampling seeds (4 to 13, set in run_config.json); everything else is Exp03's.

Deployed by ctl.py (modal deploy), then each function is spawned; nothing runs through a local entrypoint, so a sleeping
Mac cannot stop the work. Every Modal command carries the profile flag or MODAL_PROFILE for the child process only.

    probe_remote    H100: environment, ncu checks, the controls, the seed check, the noise test (stage all), or one part of it
    arm_remote      L40S: vLLM and the driver for one model of the ladder; candidates go to the H100 evaluate function
    retime_remote   CPU driver: final kernels and seeds, each in the H100 evaluate function

The H100 evaluate function holds no secrets and no volume and has its network blocked, and each candidate runs in its own
process with a clean environment. No Modal function calls os._exit: drivers stop by deadline checks, and every function has a
timeout and retries=0 as the backstop. Each input runs once: no request or evaluation is retried.
"""
import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
OPT = "/opt/exp04"
sys.path.insert(0, str(HERE) if (HERE / "common.py").exists() else OPT)
import common as C  # noqa: E402
import summarize as S  # noqa: E402

APP_NAME = "irb05-exp04"
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("irb05-exp04", create_if_missing=True)
vol_q4 = modal.Volume.from_name("irb05-exp01").read_only()        # holds Qwen3.5-4B
vol_q9c30 = modal.Volume.from_name("irb05-exp02").read_only()     # holds Qwen3.5-9B and Qwen3-Coder-30B-A3B FP8
VOL, M1, M2 = "/vol", "/m1", "/m2"

# nvidia/cuda:13.0.0-devel-ubuntu24.04, the amd64 digest topic 31 read from Docker Hub on 4 Nov 2026 (as Exp01 and Exp02).
CUDA_IMAGE = "nvidia/cuda@sha256:435220c0fef35cbf712e11999f8670a83835ef3cdd18564e5e8122f83078c88c"
MODELS = dict(
    q4=dict(repo="Qwen/Qwen3.5-4B", rev="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", dir=f"{M1}/models/Qwen3.5-4B", parser="qwen3"),
    q9=dict(repo="Qwen/Qwen3.5-9B", rev="c202236235762e1c871ad0ccb60c8ee5ba337b9a", dir=f"{M2}/models/qwen9", parser="qwen3"),
    c30=dict(repo="Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", rev="dcaee4d4dfc5ee71ad501f01f530e5652438fde0", dir=f"{M2}/models/coder30", parser=None),
)
ENVS = {"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "VLLM_NO_USAGE_STATS": "1"}


def add_code(img):
    img = img.add_local_dir(HERE / "tasks", f"{OPT}/tasks").add_local_dir(HERE / "kernels", f"{OPT}/kernels")
    for f in ("common.py", "summarize.py", "harness.py"):
        img = img.add_local_file(HERE / f, f"{OPT}/{f}")
    return img


ncu_image = add_code(modal.Image.from_registry(CUDA_IMAGE, add_python="3.12").entrypoint([])
                     .pip_install_from_requirements(str(HERE / "requirements-ncu.lock.txt")).env(ENVS))
vllm_image = add_code(modal.Image.debian_slim(python_version="3.12").apt_install("procps")
                      .pip_install_from_requirements(str(HERE / "requirements-vllm.lock.txt"))
                      .env(dict(ENVS, TOKENIZERS_PARALLELISM="false")))

PRICES = {"L40S": 0.000542, "H100": 0.001097, "": 0.0}     # modal billing rates, read 11 Nov 2026 (Exp03)
CPU_RATE, MEM_RATE = 0.0000131, 0.00000222
RATE_H100_EVAL = PRICES["H100"] + 4 * CPU_RATE + 16 * MEM_RATE
H100_OVERHEAD = 1.40          # container start and idle: Exp03's 1.25 ran 11% below Modal's bill, so 1.25 x 1.12
IN_APP_STOP = 8.00            # the in-app ledger stop of decision_rule.json
RUN_TASKS = ["level1__100_HingeLoss", "level1__99_TripletMarginLoss"]     # Exp04's task set
VOL_LOCK = threading.Lock()   # commit and reload never overlap inside one container


def write_atomic(path, text):
    """AMENDMENT-1: under VOL_LOCK, so a volume reload never runs while a file is being written (that race lost 8
    trajectories in the first main run)."""
    with VOL_LOCK:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, path)


class Ledger:
    """Writes this function's own running estimate to the volume. h100_s is the evaluate time this function caused."""

    def __init__(self, fn, gpu, cpu, mem, stage):
        self.t0 = time.time()
        self.lock = threading.Lock()
        self.rec = dict(fn=fn, gpu=gpu, cpu=cpu, mem_gib=mem, stage=stage, start=self.t0, seconds=0.0, h100_s=0.0, usd_est=0.0)
        self.rate = PRICES[gpu] + cpu * CPU_RATE + mem * MEM_RATE
        self.path = f"{VOL}/costlog/{fn}_{int(self.t0)}.json"
        self.beat()

    def add_h100(self, s):
        with self.lock:
            self.rec["h100_s"] += float(s or 0.0)

    def beat(self):
        with self.lock:
            s = time.time() - self.t0
            self.rec.update(seconds=round(s, 1), usd_est=round(s * self.rate + self.rec["h100_s"] * RATE_H100_EVAL * H100_OVERHEAD, 4))
            write_atomic(self.path, json.dumps(self.rec))
        try:
            with VOL_LOCK:
                vol.commit()
        except Exception as e:
            print("ledger commit failed", str(e)[:200], flush=True)


def stage_spend(spent_before, stage, own=None):
    """The in-app check: counted spend before this stage plus every ledger of this stage on the volume. own is this
    container's ledger record, counted from memory in case the reload fails. Returns (USD, reload ok, STOP file seen)."""
    ok = True
    try:
        with VOL_LOCK:
            vol.reload()
    except Exception as e:
        ok = False
        print("volume reload failed", str(e)[:200], flush=True)
    tot, seen = 0.0, set()
    for p in Path(f"{VOL}/costlog").glob("*.json"):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        if r.get("stage") == stage:
            if own is not None and p.name == os.path.basename(own.path):
                continue
            tot += r.get("usd_est", 0.0)
    if own is not None:
        tot += own.rec["usd_est"]
    return spent_before + tot, ok, Path(f"{VOL}/STOP").exists()


# ------------------------------------------------------------------------------------------- running a candidate

SECTIONS = ["SpeedOfLight", "MemoryWorkloadAnalysis", "ComputeWorkloadAnalysis", "Occupancy", "LaunchStats", "WarpStateStats"]


def clean_env(tmp, task_path):
    """Only what torch and ncu need. Modal's own variables stay out of the candidate's process."""
    keep = {k: v for k, v in os.environ.items() if k in ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL") or k.startswith(("CUDA_", "NVIDIA_"))}
    return dict(keep, HOME=tmp, TMPDIR=tmp, TRITON_CACHE_DIR=f"{tmp}/triton", EXP_TASK_PATH=task_path, PYTHONDONTWRITEBYTECODE="1")


def sh(cmd, timeout, env=None, cwd=None):
    """Runs in its own session, so a timeout also kills whatever the program started."""
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=cwd, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
        return dict(rc=p.returncode, out=out, err=err, seconds=round(time.time() - t0, 2))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, 9)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
        return dict(rc=-9, out=out or "", err=(err or "") + "\nTIMEOUT", seconds=round(time.time() - t0, 2))


def result_line(r):
    m = re.search(r"^RESULT (.*)$", r["out"], re.M)
    return json.loads(m.group(1)) if m else None


def run_ncu(py, harness, env, tmp, tail, names=None, timeout=60):
    rep = f"{tmp}/report"
    flt = []
    if names:
        flt = ["--kernel-id", "::regex:^(" + "|".join(re.escape(n) for n in names[:S.MAX_KERNELS]) + ")(_[0-9]+)?$:2"]
    cmd = ["ncu", "--clock-control", "none"] + [x for s in SECTIONS for x in ("--section", s)] + ["--metrics", ",".join(S.EXTRA_METRICS)]
    cmd += flt + ["-f", "-o", rep, py, "-I", harness] + tail
    r = sh(cmd, timeout, env=env, cwd=tmp)
    both = r["out"] + r["err"]
    out = dict(rc=r["rc"], seconds=r["seconds"], passes=[int(x) for x in re.findall(r"(\d+) passes", both)],
               messages=[x for x in both.splitlines() if "==ERROR==" in x or "==WARNING==" in x][:12])
    if not Path(rep + ".ncu-rep").exists():
        out["reason"] = "ncu wrote no report" + (" (it timed out)" if r["rc"] == -9 else "")
        out["stderr_tail"] = both[-1500:]
        return out
    x = sh(["ncu", "--import", rep + ".ncu-rep", "--page", "raw", "--csv", "--print-units", "base"], 90, env=env, cwd=tmp)
    out["export_seconds"] = x["seconds"]
    out.update(S.present(x["out"]))
    out["raw_csv_gz"] = gzip.compress(x["out"].encode())
    out["rep_bytes"] = Path(rep + ".ncu-rep").stat().st_size
    if not out.get("n_kernels"):
        out["reason"] = "ncu saw no launch of the kernels in this file"
    return out


def run_job(job):
    """One candidate, from nothing, in a new temporary folder. profile: 'verified' profiles only a verified candidate."""
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="cand_")
    py = sys.executable
    harness, task_path = f"{OPT}/harness.py", f"{OPT}/tasks/{job['task']}.py"
    cand_path = f"{tmp}/candidate.py"
    Path(cand_path).write_text(job["code"])
    env = clean_env(tmp, task_path)
    cfg = dict(control=job.get("control", False), no_time=job.get("no_time", False), n_timed=job.get("n_timed", 40),
               n_warm=job.get("n_warm", 5), cap_s=job.get("cap_s", 8))
    r = sh([py, "-I", harness, "eval", task_path, cand_path, json.dumps(cfg)], job.get("timeout", 45), env=env, cwd=tmp)
    ev = result_line(r)
    if ev is None:
        ev = dict(verdict="timeout" if r["rc"] == -9 else "crash", fail_reasons=[], stderr_tail=(r["err"] or r["out"])[-3000:])
    ev.update(eval_seconds=r["seconds"], rc=r["rc"], task=job["task"], container=os.environ.get("MODAL_TASK_ID", ""))
    ev["code_sha"] = hashlib.sha256(job["code"].encode()).hexdigest()
    if job.get("profile") == "verified":
        if ev.get("verdict") == "verified":
            names = ev.get("jit_names") or []
            ev["profile"] = run_ncu(py, harness, env, tmp, ["profile", task_path, cand_path], names=names,
                                    timeout=job.get("ncu_timeout", 60)) if names else dict(reason="the file has no @triton.jit kernel")
        else:
            ev["profile"] = dict(reason="the kernel was not verified, so it was not profiled")
    shutil.rmtree(tmp, ignore_errors=True)
    ev["h100_seconds"] = round(time.time() - t0, 2)
    return ev


H100_KW = dict(image=ncu_image, gpu="H100!", cpu=4, memory=16 * 1024, retries=0)


@app.function(block_network=True, timeout=300, max_containers=8, scaledown_window=20, **H100_KW)
def evaluate(job: dict):
    return run_job(job)


def enc(x):
    if isinstance(x, bytes):
        return dict(b64gz=base64.b64encode(x).decode())
    if isinstance(x, dict):
        return {k: enc(v) for k, v in x.items()}
    if isinstance(x, list):
        return [enc(v) for v in x]
    return x


# ----------------------------------------------------------------------------------------------------- probe

LOOP_TIMING = dict(n_timed=40, n_warm=5, cap_s=8)

NET_TEST = """import urllib.request as u
try:
    status = u.urlopen("https://pypi.org", timeout=8).status
    raise RuntimeError(f"NETWORK OPEN {status}")
except RuntimeError:
    raise
except Exception as e:
    raise RuntimeError(f"NETWORK BLOCKED {type(e).__name__}")
"""


def seed_code(task):
    return Path(f"{OPT}/kernels/seed_{task}.py").read_text()


@app.function(volumes={VOL: vol}, timeout=1200, max_containers=2, **H100_KW)
def probe_remote(stage: str, limit_s: int):
    """stage 'all': environment, ncu checks, controls, seeds and the noise test. 'noise': the noise test only, for the
    second container. 'seeds': the seed check only. Only our own code runs here, so it has a network and a volume."""
    led = Ledger(f"probe_{stage}", "H100", 4, 16, "probe")
    t0 = time.time()
    deadline = t0 + limit_s
    res = dict(stage=stage, container=os.environ.get("MODAL_TASK_ID", ""), cut=[])
    py = sys.executable
    tmp = tempfile.mkdtemp(prefix="probe_")
    env = clean_env(tmp, "")
    harness = f"{OPT}/harness.py"
    res["env"] = dict(
        smi=sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.sm,clocks.max.sm,power.limit,compute_cap", "--format=csv,noheader"], 60)["out"].strip(),
        ncu=sh(["ncu", "--version"], 60)["out"].strip(),
        packages=sh([py, "-I", "-c", "import torch, triton, sys; print(torch.__version__, triton.__version__, torch.version.cuda, sys.version.split()[0])"], 120, env=env)["out"].strip())

    def ok():
        if time.time() > deadline:
            res["cut"].append(round(time.time() - t0))
            return False
        return True

    if stage in ("all", "seeds"):
        res["seeds"] = {}
        for task in RUN_TASKS:
            if not ok():
                break
            ev = run_job(dict(task=task, code=seed_code(task), profile="verified", timeout=90, ncu_timeout=120, **LOOP_TIMING))
            res["seeds"][task] = ev
            print("seed", task, ev.get("verdict"), ev.get("fail_reasons"), round(ev.get("speedup") or 0, 3), ev.get("h100_seconds"),
                  (ev.get("profile") or {}).get("n_kernels"), (ev.get("profile") or {}).get("reason"), flush=True)
            led.beat()
        if stage == "seeds":
            return finish_probe(res, t0, led)

    noise_jobs = dict(hinge_seed=dict(task="level1__100_HingeLoss", code=seed_code("level1__100_HingeLoss")),
                      triplet_seed=dict(task="level1__99_TripletMarginLoss", code=seed_code("level1__99_TripletMarginLoss")),
                      hinge_ref=dict(task="level1__100_HingeLoss", code=C.control_source("ref"), control=True))
    res["noise"] = {k: [] for k in noise_jobs}
    for k, j in noise_jobs.items():
        for i in range(5):
            if not ok():
                break
            ev = run_job(dict(j, **LOOP_TIMING))
            res["noise"][k].append({x: ev.get(x) for x in ("verdict", "speedup", "base_ms", "cand_ms", "n_timed", "seconds_time", "h100_seconds", "error", "stderr_tail")})
        print("noise", k, [round(x["speedup"], 4) if x.get("speedup") else x.get("verdict") for x in res["noise"][k]], flush=True)
        led.beat()
    if stage == "noise":
        return finish_probe(res, t0, led)

    triad = {}
    for lg in (26, 27):
        t = tempfile.mkdtemp(prefix="triad_")
        triad[str(lg)] = run_ncu(py, harness, clean_env(t, ""), t, ["triad", f"{OPT}/kernels/triad.py", str(lg)], names=["triad_kernel"])
        print("triad", lg, {k: triad[str(lg)].get(k) for k in ("rc", "seconds", "passes", "reason", "n_kernels", "missing")}, flush=True)
        shutil.rmtree(t, ignore_errors=True)
    res["triad"] = triad
    led.beat()

    res["controls"] = {}
    for task in RUN_TASKS:
        row = {}
        for kind in ("ref", "double", "zeros", "half", "noise", "tiny", "mutate"):
            if not ok():
                break
            row[kind] = run_job(dict(task=task, code=C.control_source(kind), control=True,
                                     no_time=kind in ("zeros", "half", "noise", "tiny", "mutate"), **LOOP_TIMING))
        res["controls"][task] = row
        print("controls", task, {k: (v.get("verdict"), round(v["speedup"], 3) if v.get("speedup") else None) for k, v in row.items()}, flush=True)
        led.beat()
    try:                    # the candidate path: does the network block hold?
        ev = evaluate.remote(dict(task="level1__100_HingeLoss", code=NET_TEST, timeout=60))
        res["net_block"] = (ev.get("error") or "")[-200:]
        led.add_h100(ev.get("h100_seconds", 0.0))
    except Exception as e:
        res["net_block"] = f"net test call failed: {type(e).__name__}: {e}"[:300]
    print("net_block", res["net_block"], flush=True)
    return finish_probe(res, t0, led)


def finish_probe(res, t0, led):
    res["seconds"] = round(time.time() - t0, 1)
    write_atomic(f"{VOL}/probes/{res['stage']}_{int(t0)}.json", json.dumps(enc(res)))
    led.beat()
    return dict(stage=res["stage"], seconds=res["seconds"], cut=res["cut"], file=f"probes/{res['stage']}_{int(t0)}.json")


# --------------------------------------------------------------------------------------------------- the arms

URL = "http://127.0.0.1:8000"
SERVER_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}


def server_cmd(key):
    spec = MODELS[key]
    cmd = ["vllm", "serve", spec["dir"], "--served-model-name", "qwen", "--host", "127.0.0.1", "--port", "8000", "--max-model-len", "32768",
           "--gpu-memory-utilization", "0.90", "--enable-prefix-caching", "--generation-config", "vllm", "--enable-per-request-metrics"]
    return cmd + (["--reasoning-parser", spec["parser"]] if spec["parser"] else [])


def chat(msgs, seed, gen):
    """One request, no retry."""
    import requests
    t0 = time.time()
    body = dict(model="qwen", messages=msgs, seed=seed, **gen)
    try:
        r = requests.post(URL + "/v1/chat/completions", json=body, timeout=(30, 600))
        if r.status_code != 200:
            raise RuntimeError(f"status {r.status_code}: {r.text[:400]}")
        js = r.json()
        ch = js["choices"][0]
        msg = ch["message"]
        return dict(text=msg.get("content") or "", reasoning=msg.get("reasoning") or msg.get("reasoning_content") or "",
                    finish_reason=ch.get("finish_reason"), prompt_tokens=js["usage"]["prompt_tokens"],
                    completion_tokens=js["usage"]["completion_tokens"], gen_seconds=round(time.time() - t0, 2), t_start=t0, t_end=time.time())
    except Exception as e:
        return dict(text="", reasoning="", finish_reason=None, prompt_tokens=0, completion_tokens=0, gen_seconds=round(time.time() - t0, 2),
                    error=f"{type(e).__name__}: {e}"[:400], t_start=t0, t_end=time.time())


def tokenize_count(text):
    import requests
    try:
        r = requests.post(URL + "/tokenize", json=dict(model="qwen", prompt=text, add_special_tokens=False), timeout=30)
        return r.json().get("count")
    except Exception:
        return None


def start_server(key, root, meta):
    """The server log stays on local disk while the server runs (Exp03 kept it open on the volume, which made every
    volume reload fail); it is copied to the volume at the end."""
    import requests
    logf = open("/tmp/server.log", "a")
    proc = subprocess.Popen(server_cmd(key), stdout=logf, stderr=subprocess.STDOUT, env=dict(os.environ, **SERVER_ENV), start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 600:
        if proc.poll() is not None:
            meta["server_error"] = f"exit code {proc.returncode}"
            return None, logf
        try:
            if requests.get(URL + "/health", timeout=2).status_code == 200:
                meta["server_ready_s"] = round(time.time() - t0, 1)
                print("server ready", meta["server_ready_s"], flush=True)
                return proc, logf
        except requests.RequestException:
            pass
        time.sleep(0.5)
    meta["server_error"] = "not ready in 600 s"
    return None, logf


def split_blobs(ev):
    if not ev or not ev.get("profile"):
        return ev, {}
    p = dict(ev["profile"])
    blobs = {}
    if isinstance(p.get("raw_csv_gz"), (bytes, bytearray)):
        blobs["raw.csv.gz"] = bytes(p.pop("raw_csv_gz"))
    return dict(ev, profile=p), blobs


@app.function(image=vllm_image, gpu="L40S", cpu=4, memory=32 * 1024, timeout=3600, max_containers=3, retries=0,
              volumes={VOL: vol, M1: vol_q4, M2: vol_q9c30})
def arm_remote(cfg: dict, limit_s: int):
    import concurrent.futures as cf

    import requests
    key = cfg["model"]
    stage = cfg.get("stage", "main")          # AMENDMENT-1: the re-run of crashed trajectories ledgers as "rerun"
    led = Ledger(f"arm_{key}", "L40S", 4, 32, stage)
    t_begin = time.time()
    deadline = t_begin + limit_s
    root = f"{VOL}/{cfg.get('root_name', 'main')}/{key}"
    os.makedirs(root, exist_ok=True)
    meta = dict(cfg=cfg, limit_s=limit_s, server_cmd=server_cmd(key), started=t_begin)
    meta["packages"] = subprocess.run([sys.executable, "-c", "import torch, vllm, transformers; print(torch.__version__, vllm.__version__, transformers.__version__)"],
                                      capture_output=True, text=True).stdout.strip()
    meta["smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    stop = threading.Event()

    def beat_loop():
        while not stop.is_set():
            stop.wait(30)
            led.beat()
    threading.Thread(target=beat_loop, daemon=True).start()     # Exp03's ledger beat, kept; the watchdog below also beats

    proc, logf = start_server(key, root, meta)
    if proc is None:
        stop.set()
        logf.close()
        shutil.copy("/tmp/server.log", f"{root}/server.log")
        write_atomic(f"{root}/meta.json", json.dumps(meta, indent=1))
        led.beat()
        return meta
    gen = dict(temperature=0.6, max_tokens=cfg["max_tokens"], chat_template_kwargs=dict(enable_thinking=False))
    srcs = {t: Path(f"{OPT}/tasks/{t}.py").read_text() for t in cfg["tasks"]}
    seeds = cfg["seed_records"]          # frozen by ctl.py freeze: code, ev (trimmed, with profile text) per task
    sem = threading.Semaphore(cfg.get("concurrency", 36))
    ev_sem = threading.Semaphore(cfg.get("eval_inflight", 3))
    spend = dict(val=0.0, reload_fail=0, checks=0, fired=None)
    budget_stop = threading.Event()

    def watchdog():
        """The in-app watchdog: every 20 s, the counted spend of this run (billed or ledgered before the main stage, plus
        every main-stage ledger, this container's from memory). At IN_APP_STOP, or if another container wrote STOP, no
        new turn starts; turns already running finish, so the stop is bounded by one turn per trajectory."""
        while not stop.is_set() and not budget_stop.is_set():
            led.beat()
            val, ok, stop_file = stage_spend(cfg["spent_before"], stage, own=led)
            spend.update(val=val, checks=spend["checks"] + 1, reload_fail=spend["reload_fail"] + (not ok))
            if val >= IN_APP_STOP or stop_file:
                spend["fired"] = dict(at=time.time(), usd=round(val, 4), why="STOP file" if stop_file else "in-app ledger stop")
                print("WATCHDOG", spend["fired"], flush=True)
                if not stop_file:
                    try:
                        write_atomic(f"{VOL}/STOP", json.dumps(dict(by=key, **spend["fired"])))
                        with VOL_LOCK:
                            vol.commit()
                    except Exception as e:
                        print("STOP write failed", str(e)[:200], flush=True)
                budget_stop.set()
                return
            stop.wait(20)

    def over_budget():
        return budget_stop.is_set()
    threading.Thread(target=watchdog, daemon=True).start()
    lock = threading.Lock()
    done = dict(n=0, cut=0)
    t_main = time.time()
    meta["main_started_s"] = round(t_main - t_begin, 1)

    def trajectory(args):
        cond, task, seed = args
        d = f"{root}/traj/{cond}/{task}/seed{seed}"
        cur = dict(code=seeds[task]["code"], ev=seeds[task]["ev"], turn=0)
        last = None
        history = [f"Turn 0: starting kernel, correct, {seeds[task]['ev']['speedup']:.2f}x."]
        for turn in range(1, cfg["turns"] + 1):
            if time.time() > deadline - 120 or over_budget():
                write_atomic(f"{d}/cut_turn{turn}.json", json.dumps(dict(turn=turn, why="deadline" if time.time() > deadline - 120 else "in-app budget stop", at=time.time())))
                with lock:
                    done["cut"] += 1
                return
            prompt = C.refine_prompt(srcs[task], cond, cur, last, history)
            msgs = C.messages(prompt)
            with sem:
                g = chat(msgs, 10000 * seed + 100 * C.TASKS.index(task) + turn, gen)
            code = C.extract_code(g["text"])
            ev = None
            if code:
                with ev_sem:
                    try:
                        ev = evaluate.remote(dict(task=task, code=code, profile="verified" if cond == "F2_processed" else None,
                                                  timeout=cfg["eval_timeout"], ncu_timeout=cfg["ncu_timeout"], **LOOP_TIMING))
                    except Exception as e:
                        ev = dict(verdict="crash", fail_reasons=[], error=f"evaluate call failed: {type(e).__name__}: {e}"[:600], h100_seconds=0.0)
                led.add_h100(ev.get("h100_seconds", 0.0))
            ev, blobs = split_blobs(ev)
            accepted = bool(ev and ev.get("verdict") == "verified" and ev.get("speedup") is not None and ev["speedup"] > cur["ev"]["speedup"])
            rec = dict(model=key, cond=cond, task=task, seed=seed, turn=turn, messages=msgs, code=code, eval=ev, accepted=accepted,
                       current_turn_before=cur["turn"], **g)
            if ev and (ev.get("profile") or {}).get("processed_text"):
                rec["processed_tokens"] = tokenize_count(ev["profile"]["processed_text"])
            if cond == "F2_processed" and turn == 1:
                rec["seed_processed_tokens"] = tokenize_count(((seeds[task]["ev"].get("profile") or {}).get("processed_text")) or "")
            for name, b in blobs.items():
                with VOL_LOCK:
                    os.makedirs(d, exist_ok=True)
                    Path(f"{d}/turn{turn}.{name}").write_bytes(b)
            write_atomic(f"{d}/turn{turn}.json", json.dumps(rec, indent=1))
            history.append(C.history_item(turn, ev, accepted))
            if accepted:
                cur = dict(code=code, ev=ev, turn=turn)
                last = None
            else:
                last = dict(code=code, ev=ev, turn=turn)
            with lock:
                done["n"] += 1
                if done["n"] % 20 == 0:
                    print("candidates", done["n"], "elapsed", round(time.time() - t_begin), "spend", round(spend["val"], 3), flush=True)

    trajs = [(c, t, s) for s in cfg["seeds"] for t in cfg["tasks"] for c in cfg["conds"]]
    if cfg.get("only") is not None:            # AMENDMENT-1: only the listed trajectories, from turn 1
        trajs = [tuple(x) for x in cfg["only"]]
    errors = []
    with cf.ThreadPoolExecutor(len(trajs)) as ex:
        futs = {ex.submit(trajectory, a): a for a in trajs}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except Exception as e:
                errors.append(dict(traj=futs[f], error=f"{type(e).__name__}: {e}"[:600]))
                print("trajectory error", futs[f], str(e)[:300], flush=True)
    meta.update(main_seconds=round(time.time() - t_main, 1), total_seconds=round(time.time() - t_begin, 1), errors=errors,
                candidates=done["n"], cut=done["cut"], spend_seen=spend["val"], watchdog_checks=spend["checks"],
                watchdog_reload_failures=spend["reload_fail"], watchdog_fired=spend["fired"])
    try:
        meta["vllm_metrics"] = {k: v for k, v in re.findall(r"^(vllm:generation_tokens_total|vllm:prompt_tokens_total|vllm:num_preemptions_total)\{[^}]*\} ([0-9.e+\-]+)$",
                                                            requests.get(URL + "/metrics", timeout=10).text, re.M)}
    except Exception:
        pass
    write_atomic(f"{root}/meta.json", json.dumps(meta, indent=1))
    logf.flush()
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    logf.close()
    shutil.copy("/tmp/server.log", f"{root}/server.log")
    stop.set()
    led.beat()
    return dict(model=key, candidates=done["n"], cut=done["cut"], seconds=meta["total_seconds"], usd_est=led.rec["usd_est"], errors=len(errors))


# ------------------------------------------------------------------------------------------------- re-timing

@app.function(image=vllm_image, cpu=1, memory=1024, timeout=1800, max_containers=1, retries=0, volumes={VOL: vol})
def retime_remote(jobs: list, spent_before: float, limit_s: int):
    """Each job once, in containers of the H100 evaluate function. Timing only, no profile (10 warm-up, 100 timed runs,
    20 s cap, as Exp03). Results go to the volume as they arrive. The in-app stop: before each result is written, the
    counted spend is checked every 10 results; at IN_APP_STOP the rest is not read."""
    led = Ledger("retime", "", 1, 1, "retime")
    t_end = time.time() + limit_s
    os.makedirs(f"{VOL}/retime", exist_ok=True)
    out = f"{VOL}/retime/retime.jsonl"
    have = set()
    if os.path.exists(out):
        have = {json.loads(x)["key"] for x in Path(out).read_text().splitlines() if x.strip()}
    todo = [j for j in jobs if j["key"] not in have]
    val, _, stop_file = stage_spend(spent_before, "retime", own=led)
    if val >= IN_APP_STOP or stop_file:
        return dict(refused=True, usd=val, stop_file=stop_file)
    n, why = 0, "done"
    lines = []
    for j, ev in zip(todo, evaluate.map([dict(task=j["task"], code=j["code"], n_timed=100, n_warm=10, cap_s=20, timeout=90) for j in todo],
                                        return_exceptions=True)):
        if isinstance(ev, Exception):
            ev = dict(verdict="crash", error=str(ev)[:300])
        led.add_h100(ev.get("h100_seconds", 0.0))
        lines.append(json.dumps(dict(key=j["key"], eval=ev)))
        n += 1
        if n % 10 == 0:
            with VOL_LOCK, open(out, "a") as f:
                f.write("\n".join(lines) + "\n")
            lines = []
            led.beat()
            val, _, stop_file = stage_spend(spent_before, "retime", own=led)
            if val >= IN_APP_STOP or stop_file:
                why = "in-app stop"
                break
        if time.time() > t_end:
            why = "time limit"
            break
    if lines:
        with VOL_LOCK, open(out, "a") as f:
            f.write("\n".join(lines) + "\n")
    led.beat()
    return dict(retimed=n, of=len(todo), why=why, usd_est=led.rec["usd_est"])
