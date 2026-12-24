"""Exp01 for topic 05: does processed profiler feedback move a 4B model toward a frontier model, and what does each step cost?

Launched through ctl.py, which passes --profile (from MODAL_PROFILE) on every modal command.

    download             the pinned Qwen3.5-4B checkpoint, CPU only
    probe                H100: ncu, the harness controls on all ten tasks, the timing noise test
    arm4b                L40S: vLLM and the driver for the 4B arm and the ablation A1 samples; candidates go to the H100
    sonnet               runs on the Mac: OpenRouter calls and the driver; candidates go to the H100
    retime               H100: the best kernel of each trajectory, in a fresh container

The H100 function holds no secrets and no volume, has its network blocked, and runs each candidate in its own process with
a clean environment. The OpenRouter key exists only in the environment of the Mac process that runs `sonnet`. It is never
printed, logged, written to a file, or passed to Modal.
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
import urllib.error
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE) if (HERE / "common.py").exists() else "/opt/exp01")
import common as C  # noqa: E402
import summarize as S  # noqa: E402

app = modal.App("irb05-exp01")
vol = modal.Volume.from_name("irb05-exp01", create_if_missing=True)
VOL = "/vol"

# nvidia/cuda:13.0.0-devel-ubuntu24.04, the amd64 digest topic 31 read from Docker Hub on 4 Nov 2026.
CUDA_IMAGE = "nvidia/cuda@sha256:435220c0fef35cbf712e11999f8670a83835ef3cdd18564e5e8122f83078c88c"
MODEL_REPO, MODEL_REV = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MODEL_DIR = f"{VOL}/models/Qwen3.5-4B"
ENVS = {"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "VLLM_NO_USAGE_STATS": "1"}
OPT = "/opt/exp01"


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

PRICES = {"L40S": 0.000542, "H100": 0.001097, "": 0.0}     # modal.com/pricing, read 4 Nov 2026 by topic 31
CPU_RATE, MEM_RATE = 0.0000131, 0.00000222


class Ledger:
    def __init__(self, fn, gpu, cpu, mem):
        self.t0 = time.time()
        self.rec = dict(fn=fn, gpu=gpu, cpu=cpu, mem_gib=mem, start=self.t0, seconds=0.0, usd_est=0.0)
        self.rate = PRICES[gpu] + cpu * CPU_RATE + mem * MEM_RATE
        os.makedirs(f"{VOL}/costlog", exist_ok=True)
        self.path = f"{VOL}/costlog/{fn}_{int(self.t0)}.json"
        self.beat()

    def beat(self):
        s = time.time() - self.t0
        self.rec.update(seconds=round(s, 1), usd_est=round(s * self.rate, 4))
        with open(self.path, "w") as f:
            json.dump(self.rec, f)
        vol.commit()


def watchdog(limit_s, ledger=None):
    def run():
        time.sleep(limit_s)
        print(f"watchdog: {limit_s} s passed, stopping", flush=True)
        try:
            if ledger:
                ledger.beat()
        finally:
            os._exit(3)
    threading.Thread(target=run, daemon=True).start()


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


def run_ncu(py, harness, env, tmp, tail, names=None, timeout=180):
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
    out["rep_bytes"] = Path(rep + ".ncu-rep").stat().st_size     # the binary report stays behind: see H100_KW
    if not out.get("n_kernels"):
        out["reason"] = "ncu saw no launch of the kernels in this file"
    return out


def run_job(job):
    """One candidate, from nothing, in a new temporary folder. Used by the H100 function only."""
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="cand_")
    py = sys.executable
    harness, task_path = f"{OPT}/harness.py", f"{OPT}/tasks/{job['task']}.py"
    cand_path = f"{tmp}/candidate.py"
    Path(cand_path).write_text(job["code"])
    env = clean_env(tmp, task_path)
    cfg = dict(control=job.get("control", False), no_time=job.get("no_time", False), n_timed=job.get("n_timed", 100),
               n_warm=job.get("n_warm", 10), cap_s=job.get("cap_s", 25))
    r = sh([py, "-I", harness, "eval", task_path, cand_path, json.dumps(cfg)], job.get("timeout", 180), env=env, cwd=tmp)
    ev = result_line(r)
    if ev is None:
        ev = dict(verdict="timeout" if r["rc"] == -9 else "crash", fail_reasons=[], stderr_tail=(r["err"] or r["out"])[-3000:])
    ev.update(eval_seconds=r["seconds"], rc=r["rc"], task=job["task"], container=os.environ.get("MODAL_TASK_ID", ""))
    ev["code_sha"] = hashlib.sha256(job["code"].encode()).hexdigest()
    if job.get("profile") and ev.get("verdict") in ("verified", "wrong"):
        names = ev.get("jit_names") or []
        if names:
            ev["profile"] = run_ncu(py, harness, env, tmp, ["profile", task_path, cand_path], names=names)
        else:
            ev["profile"] = dict(reason="the file has no @triton.jit kernel")
    elif job.get("profile"):
        ev["profile"] = dict(reason="the kernel did not run")
    shutil.rmtree(tmp, ignore_errors=True)
    ev["h100_seconds"] = round(time.time() - t0, 2)
    return ev


# With the network blocked, a return value above Modal's inline limit (about 2 MB) cannot be uploaded, and the call fails.
# So evaluate returns the gzipped raw page, not the binary report. The raw page holds every metric ncu collected.
H100_KW = dict(image=ncu_image, gpu="H100!", cpu=4, memory=16 * 1024, timeout=1800, max_containers=2, scaledown_window=30)


@app.function(block_network=True, **H100_KW)
def evaluate(job: dict):
    return run_job(job)


# -------------------------------------------------------------------------------------------------- download

@app.function(image=vllm_image, cpu=2, memory=8 * 1024, volumes={VOL: vol}, timeout=1500)
def download_remote():
    from huggingface_hub import snapshot_download
    led = Ledger("download", "", 2, 8)
    t0 = time.time()
    snapshot_download(MODEL_REPO, revision=MODEL_REV, local_dir=MODEL_DIR)
    files = {str(p.relative_to(MODEL_DIR)): p.stat().st_size for p in Path(MODEL_DIR).rglob("*") if p.is_file()}
    rec = dict(repo=MODEL_REPO, revision=MODEL_REV, seconds=round(time.time() - t0, 1), bytes=sum(files.values()), n_files=len(files))
    Path(f"{VOL}/checkpoint.json").write_text(json.dumps(rec, indent=1))
    led.beat()
    vol.commit()
    return rec


@app.local_entrypoint()
def download():
    print(json.dumps(download_remote.remote()))


# ----------------------------------------------------------------------------------------------------- probe

@app.function(volumes={VOL: vol}, **dict(H100_KW, timeout=1500))
def probe_remote(stage: str, limit_s: int):
    """stage 'all' runs everything; 'noise' only the noise test, for a second container; 'ncu' only the ncu checks. Only our own
    code runs here, so this function has a network and a volume, and the evaluate function has neither."""
    led = Ledger(f"probe_{stage}", "H100", 4, 16)
    watchdog(limit_s, led)
    t0 = time.time()
    res = dict(stage=stage, container=os.environ.get("MODAL_TASK_ID", ""))
    py = sys.executable
    tmp = tempfile.mkdtemp(prefix="probe_")
    env = clean_env(tmp, "")
    harness = f"{OPT}/harness.py"
    res["env"] = dict(
        smi=sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.limit,compute_cap", "--format=csv,noheader"], 60)["out"].strip(),
        ncu=sh(["ncu", "--version"], 60)["out"].strip(),
        packages=sh([py, "-I", "-c", "import torch, triton, sys; print(torch.__version__, triton.__version__, torch.version.cuda, sys.version.split()[0])"], 120, env=env)["out"].strip())

    seed_code = Path(f"{OPT}/kernels/layernorm.py").read_text()
    noise_jobs = dict(layernorm_seed=dict(task="level1__40_LayerNorm", code=seed_code),
                      gemm_ref=dict(task="level2__12_Gemm_Multiply_LeakyReLU", code=C.control_source("ref"), control=True),
                      softmax_ref=dict(task="level1__23_Softmax", code=C.control_source("ref"), control=True))
    res["noise"] = {k: [] for k in noise_jobs}
    for k, j in ({} if stage == "ncu" else noise_jobs).items():
        for i in range(10):
            ev = run_job(dict(j, cap_s=15))
            res["noise"][k].append({x: ev.get(x) for x in ("verdict", "speedup", "base_ms", "cand_ms", "n_timed", "seconds_time", "h100_seconds", "error", "stderr_tail", "base_first_last", "cand_first_last")})
        print("noise", k, [round(x["speedup"], 3) if x["speedup"] else x["verdict"] for x in res["noise"][k]], flush=True)
    if stage == "noise":
        return finish_probe(res, t0, led)
    r = sh(["ncu", "--query-metrics", "--query-metrics-mode", "all"], 120)
    res["query_metrics_gz"] = gzip.compress((r["out"] + r["err"]).encode())

    # ncu on known kernels.
    res["ncu_seed"] = run_job(dict(task="level1__40_LayerNorm", code=seed_code, profile=True, cap_s=15))
    triad = {}
    for lg in (26, 27):
        t = tempfile.mkdtemp(prefix="triad_")
        triad[str(lg)] = run_ncu(py, harness, clean_env(t, ""), t, ["triad", f"{OPT}/kernels/triad.py", str(lg)], names=["triad_kernel"])
        print("triad", lg, {k: triad[str(lg)].get(k) for k in ("rc", "seconds", "passes", "messages", "reason", "n_kernels", "missing")}, flush=True)
        shutil.rmtree(t, ignore_errors=True)
    res["triad"] = triad
    if stage == "ncu":
        return finish_probe(res, t0, led)

    # The controls, on all ten tasks.
    res["controls"] = {}
    for task in C.TASKS:
        row = {}
        for kind in ("ref", "double", "zeros", "half", "noise", "tiny", "mutate") + (("bf16",) if "Gemm" in task or "Matmul" in task else ()):
            ev = run_job(dict(task=task, code=C.control_source(kind), control=True, no_time=kind in ("zeros", "half", "noise", "tiny", "mutate", "bf16"), cap_s=15))
            row[kind] = ev
        res["controls"][task] = row
        print("controls", task, {k: (v.get("verdict"), round(v["speedup"], 3) if v.get("speedup") else None, v.get("kb_pass"), v.get("eval_seconds")) for k, v in row.items()}, flush=True)
    return finish_probe(res, t0, led)


def enc(x):
    if isinstance(x, bytes):
        return dict(b64gz=base64.b64encode(x).decode())
    if isinstance(x, dict):
        return {k: enc(v) for k, v in x.items()}
    if isinstance(x, list):
        return [enc(v) for v in x]
    return x


def finish_probe(res, t0, led):
    res["seconds"] = round(time.time() - t0, 1)
    write_atomic(f"{VOL}/probes/{res['stage']}_{int(t0)}.json", json.dumps(enc(res)))
    led.beat()
    vol.commit()
    return res


NET_TEST = """import urllib.request as u
try:
    status = u.urlopen("https://pypi.org", timeout=8).status
    raise RuntimeError(f"NETWORK OPEN {status}")
except RuntimeError:
    raise
except Exception as e:
    raise RuntimeError(f"NETWORK BLOCKED {type(e).__name__}")
"""


@app.local_entrypoint()
def probe(stage: str, limit_s: int, out: str):
    res = probe_remote.remote(stage, limit_s)
    if stage == "all":      # the candidate path: does the block hold, and does a profiled candidate come back?
        ev = evaluate.remote(dict(task="level1__40_LayerNorm", code=NET_TEST))
        res["net_block"] = (ev.get("error") or "")[-200:]
        ev = evaluate.remote(dict(task="level1__40_LayerNorm", code=Path(HERE / "kernels" / "layernorm.py").read_text(), profile=True, cap_s=15))
        res["evaluate_blocked_path"] = {k: ev.get(k) for k in ("verdict", "speedup", "h100_seconds", "container")}
        res["evaluate_blocked_path"]["profile_rc"] = (ev.get("profile") or {}).get("rc")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(enc(res)))
    print("seconds", res.get("seconds"), "container", res.get("container"))


# ------------------------------------------------------------------------------------------------ records

def split_blobs(ev):
    """The report bytes go to their own files, so the JSON records stay small. Returns (record, blobs)."""
    if not ev or not ev.get("profile"):
        return ev, {}
    p = dict(ev["profile"])
    blobs = {}
    for k, name in (("raw_csv_gz", "raw.csv.gz"),):
        if isinstance(p.get(k), (bytes, bytearray)):
            blobs[name] = bytes(p.pop(k))
    return dict(ev, profile=p), blobs


def traj_prompt(task_src, turn, last_code, feedback, history):
    return C.first_prompt(task_src) if turn == 1 else C.next_prompt(task_src, last_code, feedback, " ".join(history))


def state_after(rec, cond, state):
    ev = rec.get("eval")
    if rec.get("code"):
        state["code"] = rec["code"]
    state["feedback"] = C.feedback_text(cond, ev)
    state["history"].append(C.history_item(rec["turn"], ev))


# --------------------------------------------------------------------------------------------------- 4B arm

URL = "http://127.0.0.1:8000"
SERVER_CMD = ["vllm", "serve", MODEL_DIR, "--served-model-name", "qwen", "--host", "127.0.0.1", "--port", "8000", "--max-model-len", "32768",
              "--gpu-memory-utilization", "0.90", "--enable-prefix-caching", "--generation-config", "vllm", "--enable-per-request-metrics", "--reasoning-parser", "qwen3"]
SERVER_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}


def chat(msgs, seed, gen):
    import requests
    t0 = time.time()
    body = dict(model="qwen", messages=msgs, seed=seed, **gen)
    for attempt in range(3):
        try:
            r = requests.post(URL + "/v1/chat/completions", json=body, timeout=(30, 900))
            if r.status_code != 200:
                raise RuntimeError(f"status {r.status_code}: {r.text[:400]}")
            js = r.json()
            ch = js["choices"][0]
            msg = ch["message"]
            text = msg.get("content") or ""
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            return dict(text=text, reasoning=reasoning, finish_reason=ch.get("finish_reason"), prompt_tokens=js["usage"]["prompt_tokens"],
                        completion_tokens=js["usage"]["completion_tokens"], gen_seconds=round(time.time() - t0, 2), attempt=attempt, t_start=t0, t_end=time.time())
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:400]
            time.sleep(3)
    return dict(text="", reasoning="", finish_reason=None, prompt_tokens=0, completion_tokens=0, gen_seconds=round(time.time() - t0, 2), error=err)


def tokenize_count(text):
    import requests
    r = requests.post(URL + "/tokenize", json=dict(model="qwen", prompt=text, add_special_tokens=False), timeout=30)
    return r.json().get("count")


def write_atomic(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


@app.function(image=vllm_image, gpu="L40S", cpu=4, memory=32 * 1024, volumes={VOL: vol}, timeout=7000, max_containers=1)
def arm4b_remote(cfg: dict, limit_s: int):
    import concurrent.futures as cf

    import requests
    led = Ledger(f"arm4b_{cfg['name']}", "L40S", 4, 32)
    watchdog(limit_s, led)
    t_begin = time.time()
    deadline = t_begin + limit_s - 60
    root = f"{VOL}/{cfg['name']}"
    os.makedirs(root, exist_ok=True)
    meta = dict(cfg=cfg, limit_s=limit_s, server_cmd=SERVER_CMD, started=t_begin)
    r = subprocess.run([sys.executable, "-c", "import torch, vllm, transformers; print(torch.__version__, vllm.__version__, transformers.__version__)"], capture_output=True, text=True)
    meta["packages"] = r.stdout.strip()
    meta["smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    logf = open(f"{root}/server.log", "a")
    proc = subprocess.Popen(SERVER_CMD, stdout=logf, stderr=subprocess.STDOUT, env=dict(os.environ, **SERVER_ENV), start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 600:
        if proc.poll() is not None:
            meta["server_error"] = f"exit code {proc.returncode}"
            logf.flush()
            write_atomic(f"{root}/meta.json", json.dumps(meta, indent=1))
            led.beat()
            vol.commit()
            return meta
        try:
            if requests.get(URL + "/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(0.5)
    meta["server_ready_s"] = round(time.time() - t0, 1)
    print("server ready", meta["server_ready_s"], meta["packages"], flush=True)
    write_atomic(f"{root}/meta.json", json.dumps(meta, indent=1))

    gen = dict(temperature=0.6, max_tokens=8192, **cfg.get("gen_extra", {}))
    srcs = {t: Path(f"{OPT}/tasks/{t}.py").read_text() for t in C.TASKS}
    sem = threading.Semaphore(cfg.get("concurrency", 36))
    ev_sem = threading.Semaphore(cfg.get("eval_inflight", 4))

    def beat_loop():
        while True:
            time.sleep(60)
            led.beat()
    threading.Thread(target=beat_loop, daemon=True).start()

    # Ablation A1: pre-generated samples, so that the student needs no key to our endpoint.
    if cfg.get("a1"):
        t_a1 = time.time()

        def a1_one(args):
            task, backend, i = args
            path = f"{root}/a1_samples/{task}/{backend}_{i}.json"
            if os.path.exists(path):
                return
            prompt = C.first_prompt(srcs[task]) if backend == "triton" else C.a1_cuda_prompt(srcs[task])
            msgs = C.messages(prompt)
            with sem:
                g = chat(msgs, 500000 + 1000 * C.TASKS.index(task) + (0 if backend == "triton" else 100) + i, gen)
            code = C.extract_code(g["text"])
            write_atomic(path, json.dumps(dict(task=task, backend=backend, sample=i, messages=msgs, gen=gen, code=code, **g), indent=1))
        jobs = [(t, b, i) for t in C.TASKS for b in ("triton", "cuda") for i in range(4)]
        with cf.ThreadPoolExecutor(36) as ex:
            list(ex.map(a1_one, jobs))
        meta["a1_seconds"] = round(time.time() - t_a1, 1)
        vol.commit()
        print("a1 done", meta["a1_seconds"], flush=True)
        write_atomic(f"{root}/meta.json", json.dumps(meta, indent=1))

    t_main = time.time()
    meta["main_started_s"] = round(t_main - t_begin, 1)
    lock = threading.Lock()
    done = dict(n=0)

    def trajectory(args):
        cond, task, seed = args
        state = dict(code=None, feedback="", history=[])
        for turn in range(1, cfg.get("turns", C.TURNS) + 1):
            d = f"{root}/traj/{cond}/{task}/seed{seed}"
            path = f"{d}/turn{turn}.json"
            if os.path.exists(path):      # a resumed run continues from what is on the volume
                state_after(json.loads(Path(path).read_text()), cond, state)
                continue
            if time.time() > deadline:
                return
            prompt = traj_prompt(srcs[task], turn, state["code"], state["feedback"], state["history"])
            msgs = C.messages(prompt)
            with sem:
                g = chat(msgs, 10000 * seed + 100 * C.TASKS.index(task) + turn, gen)
            code = C.extract_code(g["text"])
            ev = None
            if code:
                with ev_sem:
                    ev = evaluate.remote(dict(task=task, code=code, profile=cond != "F0"))
            ev, blobs = split_blobs(ev)
            rec = dict(arm="4B", cond=cond, task=task, seed=seed, turn=turn, messages=msgs, code=code, eval=ev, **g)
            if ev and ev.get("profile", {}).get("processed_text"):
                try:
                    rec["processed_tokens"] = tokenize_count(ev["profile"]["processed_text"])
                except Exception as e:
                    rec["processed_tokens_error"] = str(e)[:200]
            for name, b in blobs.items():
                os.makedirs(f"{root}/reports/{cond}/{task}/seed{seed}", exist_ok=True)
                Path(f"{root}/reports/{cond}/{task}/seed{seed}/turn{turn}.{name}").write_bytes(b)
            write_atomic(path, json.dumps(rec, indent=1))
            state_after(rec, cond, state)
            with lock:
                done["n"] += 1
                if done["n"] % 20 == 0:
                    print("candidates", done["n"], "elapsed", round(time.time() - t_begin), flush=True)
                    vol.commit()

    trajs = [(c, t, s) for s in cfg["seeds"] for t in cfg["tasks"] for c in cfg["conds"]]
    errors = []
    with cf.ThreadPoolExecutor(max(1, len(trajs))) as ex:
        futs = {ex.submit(trajectory, a): a for a in trajs}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except Exception as e:
                errors.append(dict(traj=futs[f], error=f"{type(e).__name__}: {e}"[:600]))
                print("trajectory error", futs[f], str(e)[:300], flush=True)
    meta.update(main_seconds=round(time.time() - t_main, 1), total_seconds=round(time.time() - t_begin, 1), errors=errors, candidates_this_run=done["n"])
    try:
        meta["vllm_metrics"] = {k: v for k, v in re.findall(r"^(vllm:generation_tokens_total|vllm:prompt_tokens_total|vllm:num_preemptions_total)\{[^}]*\} ([0-9.e+\-]+)$", requests.get(URL + "/metrics", timeout=10).text, re.M)}
    except Exception:
        pass
    write_atomic(f"{root}/meta.json", json.dumps(meta, indent=1))
    logf.flush()
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    led.beat()
    vol.commit()
    return dict(name=cfg["name"], candidates=done["n"], seconds=meta["total_seconds"], usd_est=led.rec["usd_est"], errors=len(errors))


@app.local_entrypoint()
def arm4b(cfg_file: str, limit_s: int):
    print(json.dumps(arm4b_remote.remote(json.loads(Path(cfg_file).read_text()), limit_s)))


# ---------------------------------------------------------------------------------------------- Sonnet arm, on the Mac

OR_URL = "https://openrouter.ai/api/v1/chat/completions"
OR_MODEL = "anthropic/claude-sonnet-5.5"


class Spend:
    """The hard stop at the arm's limit, from logged per-call costs. A call may start only if every call in flight could
    reach its worst case and the total would still be under the limit."""

    def __init__(self, ledger_path, limit, worst_call):
        self.path, self.limit, self.worst = Path(ledger_path), limit, worst_call
        self.lock = threading.Lock()
        self.inflight = 0
        self.spent = 0.0
        self.calls = 0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.spent += r.get("cost") or 0.0
                self.calls += 1

    def reserve(self):
        with self.lock:
            if self.spent + (self.inflight + 1) * self.worst > self.limit:
                return False
            self.inflight += 1
            return True

    def settle(self, rec):
        with self.lock:
            self.inflight -= 1
            self.spent += rec.get("cost") or 0.0
            self.calls += 1
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")


def openrouter(msgs, gen):
    """One call. The key stays in this process's environment and appears in the Authorization header only."""
    body = dict(model=OR_MODEL, provider=dict(order=["anthropic"], allow_fallbacks=False), usage=dict(include=True), messages=msgs, **gen)
    req = urllib.request.Request(OR_URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"], "Content-Type": "application/json",
                                          "X-Title": "irb05-exp01"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            js = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return dict(http_error=e.code, error=e.read().decode(errors="replace")[:500], gen_seconds=round(time.time() - t0, 2), cost=0.0)
    except Exception as e:
        return dict(http_error=None, error=type(e).__name__ + ": " + str(e)[:300], gen_seconds=round(time.time() - t0, 2), cost=0.0)
    if "choices" not in js:
        return dict(http_error=None, error=json.dumps(js.get("error", js))[:500], gen_seconds=round(time.time() - t0, 2), cost=0.0)
    ch = js["choices"][0]
    u = js.get("usage") or {}
    return dict(text=ch["message"].get("content") or "", finish_reason=ch.get("finish_reason"), native_finish_reason=ch.get("native_finish_reason"),
                provider=js.get("provider"), model=js.get("model"), generation_id=js.get("id"), prompt_tokens=u.get("prompt_tokens"),
                completion_tokens=u.get("completion_tokens"), usage=u, cost=u.get("cost"), gen_seconds=round(time.time() - t0, 2))


def read_key_into_env():
    # As run, this read the key from the local keychain into this process only. Here it must already be in the environment.
    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        sys.exit("set OPENROUTER_API_KEY in the environment of this process")


@app.local_entrypoint()
def sonnet(cfg_file: str, limit_s: int):
    """Runs on the Mac. Modal gets the candidates' code and nothing else."""
    import concurrent.futures as cf
    cfg = json.loads(Path(cfg_file).read_text())
    t_end = time.time() + limit_s
    read_key_into_env()
    root = HERE / "results" / cfg["name"]
    root.mkdir(parents=True, exist_ok=True)
    spend = Spend(HERE / "results" / "openrouter_costlog.jsonl", cfg["max_usd"], cfg["worst_call_usd"])
    gen = dict(max_tokens=cfg["max_tokens"], reasoning=dict(effort="medium"))
    srcs = {t: (HERE / "tasks" / f"{t}.py").read_text() for t in C.TASKS}
    stop = threading.Event()
    n = dict(done=0)
    lock = threading.Lock()

    def trajectory(args):
        cond, task, seed = args
        state = dict(code=None, feedback="", history=[])
        for turn in range(1, cfg.get("turns", C.TURNS) + 1):
            path = root / "traj" / cond / task / f"seed{seed}" / f"turn{turn}.json"
            if path.exists():
                state_after(json.loads(path.read_text()), cond, state)
                continue
            if stop.is_set() or time.time() > t_end:
                return
            msgs = C.messages(traj_prompt(srcs[task], turn, state["code"], state["feedback"], state["history"]))
            g = None
            for attempt in range(3):
                while not spend.reserve():
                    if spend.inflight == 0 or stop.is_set():
                        stop.set()
                        print("hard stop: the OpenRouter limit leaves no room for another call", round(spend.spent, 4), flush=True)
                        return
                    time.sleep(2)
                g = openrouter(msgs, gen)
                spend.settle(dict(cond=cond, task=task, seed=seed, turn=turn, attempt=attempt, cost=g.get("cost"), prompt_tokens=g.get("prompt_tokens"),
                                  completion_tokens=g.get("completion_tokens"), usage=g.get("usage"), provider=g.get("provider"), model=g.get("model"),
                                  finish_reason=g.get("finish_reason"), native_finish_reason=g.get("native_finish_reason"), generation_id=g.get("generation_id"),
                                  gen_seconds=g.get("gen_seconds"), error=g.get("error"), http_error=g.get("http_error")))
                if not g.get("error"):
                    break
                print("call error", cond, task, turn, g.get("http_error"), (g.get("error") or "")[:160], flush=True)
                time.sleep(10 * (attempt + 1))
            if g.get("error"):
                stop.set()     # an API that keeps failing is a reason to stop, not to keep paying
                return
            if g.get("cost") is None:
                stop.set()
                print("hard stop: a call came back without a cost", flush=True)
                return
            code = C.extract_code(g["text"])
            ev = evaluate.remote(dict(task=task, code=code, profile=cond != "F0")) if code else None
            ev, blobs = split_blobs(ev)
            rec = dict(arm="Sonnet", cond=cond, task=task, seed=seed, turn=turn, messages=msgs, code=code, eval=ev, gen=gen, **g)
            path.parent.mkdir(parents=True, exist_ok=True)
            for name, b in blobs.items():
                (path.parent / f"turn{turn}.{name}").write_bytes(b)
            path.write_text(json.dumps(rec, indent=1))
            state_after(rec, cond, state)
            with lock:
                n["done"] += 1
                if n["done"] % 10 == 0:
                    print("calls", n["done"], "spent", round(spend.spent, 3), flush=True)

    trajs = [(c, t, s) for s in cfg["seeds"] for t in cfg["tasks"] for c in cfg["conds"]]
    with cf.ThreadPoolExecutor(cfg.get("concurrency", 8)) as ex:
        list(ex.map(trajectory, trajs))
    print(json.dumps(dict(name=cfg["name"], calls=n["done"], spent_usd=round(spend.spent, 4), stopped=stop.is_set())))


# ------------------------------------------------------------------------------------------------- re-timing

@app.local_entrypoint()
def retime(jobs_file: str, out_file: str, limit_s: int):
    """Jobs run in fresh containers of the same H100 function. Results are written as they arrive; timing only, no profile."""
    jobs = json.loads(Path(jobs_file).read_text())
    t_end = time.time() + limit_s
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = set()
    if out.exists():
        have = {json.loads(x)["key"] for x in out.read_text().splitlines()}
    todo = [j for j in jobs if j["key"] not in have]
    with open(out, "a") as f:
        for j, ev in zip(todo, evaluate.map([dict(task=j["task"], code=j["code"], control=j.get("control", False), cap_s=60) for j in todo], return_exceptions=True)):
            if isinstance(ev, Exception):
                ev = dict(verdict="crash", error=str(ev)[:300])
            f.write(json.dumps(dict(key=j["key"], eval=ev)) + "\n")
            f.flush()
            if time.time() > t_end:
                print("retime stopped at its time limit", flush=True)
                break
    print("retimed", len(todo))
