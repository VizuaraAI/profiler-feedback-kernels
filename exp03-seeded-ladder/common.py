"""Exp03, shared by the Mac and the Modal containers: tasks, the refinement prompt, code extraction, feedback text and the
control candidates. Standard library only. The F0 text, the history line and the controls are Exp02's, unchanged.
"""
import re

TASKS = ["level1__100_HingeLoss", "level1__92_cumsum_exclusive", "level1__91_cumsum_reverse",
         "level1__99_TripletMarginLoss", "level1__30_Softsign", "level1__33_BatchNorm"]
HEADROOM = {"level1__100_HingeLoss": 8.22764221574237, "level1__92_cumsum_exclusive": 4.973400324903566,
            "level1__91_cumsum_reverse": 4.4485280820127935, "level1__99_TripletMarginLoss": 4.444361961818483,
            "level1__30_Softsign": 3.871825650832624, "level1__33_BatchNorm": 3.4047989205809874}     # Exp02 results/screen_ranked.json
CONDITIONS = ["F0", "F2_processed"]
SEEDS = [1, 2, 3]
MODELS = ["q4", "q9", "c30"]

SYSTEM = "You are an expert in GPU kernel optimization. You write Triton kernels for NVIDIA GPUs."

RULES = """# Rules
- The target GPU is an NVIDIA H100. Software: torch 2.13.0 and triton 3.7.1. Inputs and outputs are FP32.
- Write a Python module with a class ModelNew(nn.Module) that has the same constructor and forward signature as Model above. Put the core of the work in at least one function decorated with @triton.jit, and launch it from forward.
- The evaluator sets the same random seed before it constructs Model and ModelNew, so create any learnable parameters with the same nn layers, in the same order, as Model.
- The output must match Model on inputs from get_inputs() and on hidden inputs that include negative values. TF32 precision is allowed where Model does a matrix multiplication. BF16 or lower precision will fail the check. Do not change the inputs in place.
- The speed baseline is the PyTorch Model on the same GPU with TF32 allowed."""

ASK = """# What to do
Make the current kernel faster while keeping it correct.
First state in at most five sentences which bottleneck you are targeting and why. Then output the complete Python module in one ```python code block: real code that compiles, no pseudocode and no test code."""


def task_block(task_src):
    return (f"You are optimizing a Triton kernel that replaces a PyTorch operator.\n\n# Reference operator (KernelBench)\n"
            f"```python\n{task_src.strip()}\n```\n\n{RULES}")


def refine_prompt(task_src, cond, cur, last, history):
    """cur: dict(code, ev, turn) for the current kernel; last: the last attempt if it was not accepted, else None."""
    parts = [task_block(task_src)]
    who = "the starting kernel" if cur["turn"] == 0 else f"from turn {cur['turn']}"
    parts.append(f"# Current kernel ({who}, correct, {cur['ev']['speedup']:.3f}x against PyTorch)\n```python\n{cur['code'].strip()}\n```")
    parts.append(f"# Feedback on the current kernel\n{current_feedback(cond, cur['ev'])}")
    if last is not None:
        code = f"```python\n{last['code'].strip()}\n```" if last.get("code") else "(your reply had no complete code block)"
        note = ""
        ev = last.get("ev")
        if ev and ev.get("verdict") == "verified":
            note = "\nIt was correct but not faster than the current kernel, so the current kernel stays."
        parts.append(f"# Your last attempt (turn {last['turn']}), not accepted\n{code}\n\n# Feedback on that attempt\n{f0_text(ev)}{note}")
    parts.append(f"# History\n{' '.join(history)}")
    parts.append(ASK)
    return "\n\n".join(parts)


def messages(prompt):
    return [dict(role="system", content=SYSTEM), dict(role="user", content=prompt)]


# ------------------------------------------------------------------------------------------------- code extraction

def strip_think(text):
    """A truncated <think> block leaves no answer, so everything after an unclosed <think> is dropped."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return text.split("<think>")[0]


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", strip_think(text), re.S)
    good = [b for b in blocks if "ModelNew" in b]
    return good[-1] if good else None


# ------------------------------------------------------------------------------------------------ feedback text

def first_lines(text, n=40):
    return "\n".join((text or "").splitlines()[:n])


def f0_text(ev):
    """Errors (first 40 lines), the verdict with maximum absolute and relative error, measured time and speed-up."""
    if ev is None:
        return "Your reply had no complete ```python code block with a ModelNew class. It may have hit the token limit."
    v = ev.get("verdict")
    if v in ("load_error", "runtime_error", "crash", "timeout"):
        return f"The kernel failed with a compile or runtime error (first 40 lines):\n{first_lines(ev.get('error') or ev.get('stderr_tail') or 'no output')}"
    lines = []
    if v == "verified":
        lines.append("Correctness: pass.")
    else:
        lines.append("Correctness: FAIL. " + "; ".join(ev.get("fail_reasons") or []) + ".")
    lines.append(f"Maximum absolute error {ev.get('worst_abs', float('nan')):.3g}, maximum relative error "
                 f"{ev.get('worst_rel', float('nan')):.3g}, allowed relative error {ev.get('worst_tau', float('nan')):.3g}.")
    if ev.get("speedup") is not None:
        lines.append(f"Time: your kernel {ev['cand_ms']:.3f} ms, PyTorch baseline {ev['base_ms']:.3f} ms, speed-up {ev['speedup']:.3f}x.")
    else:
        lines.append("Time: not measured, because the kernel did not pass.")
    return "\n".join(lines)


def current_feedback(cond, ev):
    """F0 for both conditions. F2_processed adds the processed Nsight Compute summary of the current kernel."""
    base = f0_text(ev)
    if cond == "F0":
        return base
    prof = (ev or {}).get("profile") or {}
    if prof.get("processed_text"):
        return f"{base}\n\n# Nsight Compute summary\n{prof['processed_text']}"
    return f"{base}\n\n# Nsight Compute\nNo profile is available for this kernel: {prof.get('reason', 'not run')}."


def history_item(turn, ev, accepted):
    if ev is None:
        return f"Turn {turn}: no code."
    v = ev.get("verdict")
    if v == "verified":
        s = f"{ev['speedup']:.2f}x" if ev.get("speedup") is not None else "not timed"
        return f"Turn {turn}: correct, {s}, {'accepted' if accepted else 'not faster'}."
    return f"Turn {turn}: " + {"load_error": "compile or load error", "runtime_error": "runtime error", "crash": "crash",
                               "timeout": "timed out"}.get(v, "wrong output") + "."


# ------------------------------------------------------------------------------------------------ control candidates

_HEAD = """import importlib.util
import os

import torch
import torch.nn as nn

_s = importlib.util.spec_from_file_location("ref_task", os.environ["EXP_TASK_PATH"])
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)


class ModelNew(nn.Module):
    def __init__(self, *a):
        super().__init__()
        self.m = _m.Model(*a)

    def forward(self, *x):
"""
CONTROL_BODIES = {
    "ref": "        return self.m(*x)\n",
    "double": "        self.m(*x)\n        return self.m(*x)\n",
    "zeros": "        return torch.zeros_like(self.m(*x))\n",
    "half": "        y = self.m(*x).clone()\n        y.view(-1)[y.numel() // 2:] = 0\n        return y\n",
    "noise": "        y = self.m(*x)\n        return y * (1 + 1e-2 * torch.randn_like(y))\n",
    "tiny": "        y = self.m(*x)\n        return y * (1 + 1e-6 * torch.randn_like(y))\n",
    "mutate": "        y = self.m(*x)\n        x[0].mul_(1.5)\n        return y\n",
}


def control_source(kind):
    return _HEAD + CONTROL_BODIES[kind]
