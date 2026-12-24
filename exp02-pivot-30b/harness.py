"""The evaluator. Runs model-written code in its own process on the GPU, so only this process can be hurt by it.

    python3 -I harness.py eval <task.py> <cand.py> <cfg json>      correctness, then timing beside the baseline
    python3 -I harness.py profile <task.py> <cand.py>              three forward calls, for ncu
    python3 -I harness.py screen <task.py>                         time the reference only
    python3 -I harness.py triad <file> <log2 n>                        a kernel whose memory traffic is known, for ncu

The last line of output is JSON. See decision_rule.json for what each check means.
"""
import ast
import importlib.util
import json
import statistics
import sys
import time
import traceback

t0 = time.time()
SEED_INIT, PUBLIC, HIDDEN, TIME_SEED = 7, (101, 102), 201, 101
LITERAL_TOL = 1e-4
TF32_TOL = 2e-3
WRITTEN_MIN = 0.999
FLUSH_MB = 256


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jit_names(path):
    """Names of functions with a jit decorator, in source order."""
    names = []
    for node in ast.walk(ast.parse(open(path).read())):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                if "jit" in ast.unparse(d):
                    names.append(node.name)
                    break
    return names


def main_eval(task_path, cand_path, cfg):
    out = dict(stage="import", verdict="crash", fail_reasons=[])
    import torch
    import triton  # noqa: F401
    out["seconds_import"] = round(time.time() - t0, 3)
    tf32 = lambda on: setattr(torch.backends.cuda.matmul, "allow_tf32", on)
    sync = torch.cuda.synchronize

    def inputs_for(task, kind, seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        with torch.device("cuda"):
            xs = list(task.get_inputs())
        xs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in xs]
        if kind == "hidden":      # same shapes; a standard normal, so it has negative values
            xs = [torch.randn_like(x) if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in xs]
        return xs

    task = load(task_path, "task")
    init = task.get_init_inputs()
    torch.manual_seed(SEED_INIT)
    ref = task.Model(*init).cuda()
    out["stage"] = "load"
    t1 = time.time()
    try:
        cand = load(cand_path, "cand")
        torch.manual_seed(SEED_INIT)
        new = cand.ModelNew(*init).cuda()
    except BaseException:
        out.update(verdict="load_error", error=traceback.format_exc()[-6000:])
        return out
    names = jit_names(cand_path)
    out["jit_names"] = names

    out["stage"] = "run"
    sets = []
    try:
        with torch.no_grad():
            for kind, seed in [("public", s) for s in PUBLIC] + [("hidden", HIDDEN)]:
                xs = inputs_for(task, kind, seed)
                tf32(False)
                a = ref(*xs).detach().clone()
                sync()
                tf32(True)
                t = ref(*xs).detach()
                sync()
                scale = max(float(a.abs().max()), 1e-12)
                delta = float((t - a).abs().max()) / scale
                del t
                # Decision in decision_rule.json: where TF32 changes the reference, TF32 is an allowed precision class with a fixed limit.
                matrix = delta > 1e-7
                tau = TF32_TOL if matrix else LITERAL_TOL
                atol = TF32_TOL * scale if matrix else LITERAL_TOL
                clones = [x.clone() if isinstance(x, torch.Tensor) else x for x in xs]
                t2 = time.time()
                b = new(*clones)
                sync()
                rec = dict(kind=kind, seed=seed, delta_tf32=delta, tau=tau, atol=atol, scale=scale, first_call_s=round(time.time() - t2, 3))
                rec["is_tensor"] = isinstance(b, torch.Tensor)
                rec["shape_ok"] = rec["is_tensor"] and tuple(b.shape) == tuple(a.shape)
                rec["mutated"] = any(not torch.equal(x, y) for x, y in zip(xs, clones) if isinstance(x, torch.Tensor))
                if rec["shape_ok"]:
                    b = b.to(a.device).to(a.dtype)
                    rec["finite"] = bool(torch.isfinite(b).all())
                    d = (a - b).abs()
                    rec["max_abs"] = float(d.max())
                    rec["max_rel"] = float(d.max()) / scale
                    rec["kb"] = bool(torch.allclose(a, b, atol=atol, rtol=tau))
                    rec["kb_literal"] = bool(torch.allclose(a, b, atol=LITERAL_TOL, rtol=LITERAL_TOL))
                    nz = (a != 0)
                    n = int(nz.sum())
                    rec["written"] = float(((b != 0) & nz).sum()) / n if n else 1.0
                    rec["ref_nonzero_frac"] = n / a.numel()
                sets.append(rec)
                del a, b, clones, xs
    except BaseException:
        out.update(verdict="runtime_error", error=traceback.format_exc()[-6000:], sets=sets)
        return out
    out["stage"] = "check"
    out["seconds_load_and_check"] = round(time.time() - t1, 3)
    out["sets"] = sets

    launched = None
    if names:
        try:
            launched = False
            for n in names:
                fn = getattr(cand, n, None)
                caches = getattr(fn, "device_caches", None)
                if caches is None:
                    launched = None
                    break
                if any(v and v[0] for v in caches.values()):
                    launched = True
                    break
        except Exception:
            launched = None
    out["launched"] = launched
    out["uses_triton"] = bool(names) and launched is not False

    reasons = []
    for r in sets:
        where = "on inputs from get_inputs()" if r["kind"] == "public" else "on the hidden inputs"
        if not r["is_tensor"]:
            reasons.append("the output is not a tensor")
        elif not r["shape_ok"]:
            reasons.append(f"the output shape is wrong {where}")
        else:
            if not r["finite"]:
                reasons.append(f"the output has non-finite values {where}")
            if not r["kb"]:
                reasons.append(f"the output does not match {where}")
            elif r["max_rel"] > r["tau"]:
                reasons.append(f"the error scaled by output size is too large {where}")
            if r["written"] < WRITTEN_MIN:
                reasons.append(f"only {100 * r['written']:.1f}% of the nonzero output is written {where}")
        if r["mutated"]:
            reasons.append("the kernel changed its inputs in place")
    if not cfg.get("control") and not out["uses_triton"]:
        reasons.append("no @triton.jit kernel was launched")
    reasons = list(dict.fromkeys(reasons))
    out["fail_reasons"] = reasons
    ok = [r for r in sets if r["shape_ok"]]
    pub = [r for r in sets if r["kind"] == "public"]
    out["worst_abs"] = max((r["max_abs"] for r in ok), default=float("nan"))
    out["worst_rel"] = max((r["max_rel"] for r in ok), default=float("nan"))
    out["worst_tau"] = max((r["tau"] for r in ok), default=float("nan"))
    out["kb_pass"] = all(r["shape_ok"] and r["kb"] for r in pub)                 # KernelBench's check, tolerance widened for TF32
    out["kb_literal_pass"] = all(r["shape_ok"] and r["kb_literal"] for r in pub)  # KernelBench's check as written, at 1e-4
    out["verified"] = not reasons
    out["verdict"] = "verified" if not reasons else "wrong"
    if not reasons and not cfg.get("no_time"):
        out["stage"] = "time"
        t3 = time.time()
        tf32(True)
        xs = inputs_for(task, "public", TIME_SEED)
        flush = torch.empty((FLUSH_MB * 1024 * 1024 // 8,), dtype=torch.int64, device="cuda")

        def timed(m):
            flush.fill_(42)
            sync()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            h = time.perf_counter()
            s.record()
            m(*xs)
            e.record()
            sync()
            return s.elapsed_time(e), (time.perf_counter() - h) * 1e3

        n_warm, n_timed, cap = cfg.get("n_warm", 10), cfg.get("n_timed", 100), cfg.get("cap_s", 25)
        with torch.no_grad():
            for _ in range(n_warm):
                ref(*xs)
                new(*xs)
            sync()
            tb, tc, hb, hc = [], [], [], []
            while len(tb) < n_timed:      # ABBA order, so a slow drift hits both alike
                for m, ts, hs in ((ref, tb, hb), (new, tc, hc), (new, tc, hc), (ref, tb, hb)):
                    a, h = timed(m)
                    ts.append(a)
                    hs.append(h)
                if len(tb) >= 20 and time.time() - t3 > cap:
                    break
        out.update(base_ms=statistics.median(tb), cand_ms=statistics.median(tc), base_host_ms=statistics.median(hb),
                   cand_host_ms=statistics.median(hc), n_timed=len(tb), seconds_time=round(time.time() - t3, 3),
                   base_first_last=[statistics.median(tb[:10]), statistics.median(tb[-10:])],
                   cand_first_last=[statistics.median(tc[:10]), statistics.median(tc[-10:])])
        out["speedup"] = out["base_ms"] / out["cand_ms"]
        out["memory_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    out["stage"] = "done"
    return out


def main_screen(task_path):
    """Time only the PyTorch reference, for the headroom screen. No model output is involved."""
    import torch
    out = dict()
    task = load(task_path, "task")
    init = task.get_init_inputs()
    torch.manual_seed(SEED_INIT)
    ref = task.Model(*init).cuda()
    torch.manual_seed(PUBLIC[0])
    torch.cuda.manual_seed(PUBLIC[0])
    with torch.device("cuda"):
        xs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in task.get_inputs()]
    torch.backends.cuda.matmul.allow_tf32 = True
    flush = torch.empty((FLUSH_MB * 1024 * 1024 // 8,), dtype=torch.int64, device="cuda")
    ts = []
    with torch.no_grad():
        for _ in range(3):
            y = ref(*xs)
        torch.cuda.synchronize()
        for _ in range(20):
            flush.fill_(42)
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            y = ref(*xs)
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
    tensors = [x for x in xs if isinstance(x, torch.Tensor)]
    out.update(base_ms=statistics.median(ts), input_bytes=sum(x.numel() * x.element_size() for x in tensors), output_bytes=y.numel() * y.element_size(),
               dtypes=sorted({str(x.dtype) for x in tensors} | {str(y.dtype)}), output_shape=list(y.shape))
    return out


def main_profile(task_path, cand_path):
    import torch
    import triton  # noqa: F401
    task = load(task_path, "task")
    cand = load(cand_path, "cand")
    init = task.get_init_inputs()
    torch.manual_seed(SEED_INIT)
    new = cand.ModelNew(*init).cuda()
    torch.manual_seed(PUBLIC[0])
    torch.cuda.manual_seed(PUBLIC[0])
    with torch.device("cuda"):
        xs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in task.get_inputs()]
    with torch.no_grad():
        for _ in range(3):
            new(*xs)
            torch.cuda.synchronize()
    return dict(profiled=True)


def main_triad(path, log2n):
    import torch
    fn = load(path, "triad").make(2 ** log2n)
    for _ in range(3):
        fn()
        torch.cuda.synchronize()
    return dict(max_abs_diff=fn.check())


if __name__ == "__main__":
    mode = sys.argv[1]
    try:
        if mode == "eval":
            res = main_eval(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))
        elif mode == "profile":
            res = main_profile(sys.argv[2], sys.argv[3])
        elif mode == "screen":
            res = main_screen(sys.argv[2])
        else:
            res = main_triad(sys.argv[2], int(sys.argv[3]))
    except BaseException:
        res = dict(verdict="crash", error=traceback.format_exc()[-6000:])
    res["seconds_total"] = round(time.time() - t0, 3)
    print("RESULT " + json.dumps(res), flush=True)
