"""Post hoc only, decided after the rule's verdict: how fast were the Sonnet kernels that passed KernelBench's check but failed
ours? This asks whether the choice of tolerance changed the Sonnet numbers. It does not touch the outcome.

    python3 posthoc_time.py       write the jobs, launch them under the app name, write results/posthoc_time.jsonl
"""
import json
import sys
import tempfile
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OPT = "/opt/exp01"
CUDA_IMAGE = "nvidia/cuda@sha256:435220c0fef35cbf712e11999f8670a83835ef3cdd18564e5e8122f83078c88c"     # as exp01_modal.py

image = (modal.Image.from_registry(CUDA_IMAGE, add_python="3.12").entrypoint([])
         .pip_install_from_requirements(str(HERE / "requirements-ncu.lock.txt"))
         .add_local_dir(HERE / "tasks", f"{OPT}/tasks").add_local_file(HERE / "posthoc_timer.py", f"{OPT}/posthoc_timer.py"))
app = modal.App("irb05-exp01")


@app.function(image=image, gpu="H100!", cpu=4, memory=16 * 1024, timeout=900, max_containers=1, scaledown_window=30, block_network=True)
def time_all(jobs: list):
    import os
    import re
    import subprocess
    out = []
    for j in jobs:
        tmp = tempfile.mkdtemp(prefix="post_")
        p = Path(tmp) / "candidate.py"
        p.write_text(j["code"])
        task = f"{OPT}/tasks/{j['task']}.py"
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL") or k.startswith(("CUDA_", "NVIDIA_"))}
        env.update(HOME=tmp, TMPDIR=tmp, TRITON_CACHE_DIR=f"{tmp}/triton")
        try:
            r = subprocess.run([sys.executable, "-I", f"{OPT}/posthoc_timer.py", task, str(p)], capture_output=True, text=True, timeout=120, env=env, cwd=tmp)
            m = re.search(r"^RESULT (.*)$", r.stdout, re.M)
            res = json.loads(m.group(1)) if m else dict(error=(r.stderr or r.stdout)[-500:])
        except subprocess.TimeoutExpired:
            res = dict(error="timeout")
        out.append(dict(key=j["key"], **res))
    return out


@app.local_entrypoint()
def main():
    import analyze as A
    recs = A.load_records()
    jobs = [dict(key=A.key_str(k), task=k[2], code=r["code"]) for k, r in sorted(recs.items())
            if k[0] == "Sonnet" and (r.get("eval") or {}).get("kb_pass") and r["eval"].get("verdict") != "verified"]
    res = time_all.remote(jobs)
    with open(HERE / "results" / "posthoc_time.jsonl", "w") as f:
        for x in res:
            f.write(json.dumps(x) + "\n")
    print(len(res), "timed")
