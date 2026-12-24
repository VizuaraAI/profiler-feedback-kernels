"""Post hoc only: time a kernel beside the baseline whatever the correctness check said, with the harness's settings.
Prints RESULT and one line of JSON.

    python3 -I posthoc_timer.py <task.py> <cand.py>
"""
import importlib.util
import json
import statistics
import sys
import time

import torch
import triton  # noqa: F401


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


task, cand = load(sys.argv[1], "task"), load(sys.argv[2], "cand")
init = task.get_init_inputs()
torch.manual_seed(7)
ref = task.Model(*init).cuda()
torch.manual_seed(7)
new = cand.ModelNew(*init).cuda()
torch.manual_seed(101)
torch.cuda.manual_seed(101)
with torch.device("cuda"):
    xs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in task.get_inputs()]
torch.backends.cuda.matmul.allow_tf32 = True
flush = torch.empty((256 * 1024 * 1024 // 8,), dtype=torch.int64, device="cuda")


def timed(m):
    flush.fill_(42)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    m(*xs)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e)


t0 = time.time()
with torch.no_grad():
    for _ in range(10):
        ref(*xs)
        new(*xs)
    torch.cuda.synchronize()
    tb, tc = [], []
    while len(tb) < 100 and (len(tb) < 20 or time.time() - t0 < 25):
        for m, ts in ((ref, tb), (new, tc), (new, tc), (ref, tb)):
            ts.append(timed(m))
print("RESULT " + json.dumps(dict(base_ms=statistics.median(tb), cand_ms=statistics.median(tc), speedup=statistics.median(tb) / statistics.median(tc), n=len(tb))), flush=True)
