"""Shared by the Mac and the Modal containers: tasks, prompts, code extraction, feedback text and the control candidates.
Standard library only, so that it can be imported anywhere.
"""
import re

# The main tasks come from selected_tasks.json, written by the rule's screen before any model output exists.
SELECTION_TASKS = ["level1__40_LayerNorm", "level1__88_MinGPTNewGelu", "level1__26_GELU_", "level1__23_Softmax"]
MATRIX_CONTROL = "level2__12_Gemm_Multiply_LeakyReLU"
CONDITIONS = ["F0", "F2_raw", "F2_processed"]
SONNET_CONDITIONS = ["F0", "F2_processed"]
SEEDS_SMALL = [1, 2, 3]

SYSTEM = "You are an expert in GPU kernel optimization. You write Triton kernels for NVIDIA GPUs."

RULES = """# Rules
- The target GPU is an NVIDIA H100. Software: torch 2.13.0 and triton 3.7.1. Inputs and outputs are FP32.
- Write a Python module with a class ModelNew(nn.Module) that has the same constructor and forward signature as Model above. Put the core of the work in at least one function decorated with @triton.jit, and launch it from forward.
- The evaluator sets the same random seed before it constructs Model and ModelNew, so create any learnable parameters with the same nn layers, in the same order, as Model.
- The output must match Model on inputs from get_inputs() and on hidden inputs that include negative values. TF32 precision is allowed where Model does a matrix multiplication. BF16 or lower precision will fail the check. Do not change the inputs in place.
- The speed baseline is the PyTorch Model on the same GPU with TF32 allowed."""

ASK_FIRST = """# What to do
Write the fastest correct kernel you can.
First state in at most five sentences which bottleneck you are targeting and why. Then output the complete Python module in one ```python code block: real code that compiles, no pseudocode and no test code."""

ASK_NEXT = """# What to do
Write a better version, using the feedback.
First state in at most five sentences which bottleneck you are targeting and why. Then output the complete Python module in one ```python code block: real code that compiles, no pseudocode and no test code."""


EXAMPLE = """# A working Triton kernel, for the API only
```python
import torch
import triton
import triton.language as tl


@triton.jit
def triad_kernel(a_ptr, b_ptr, c_ptr, n, s, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(c_ptr + offs, a + s * b, mask=mask)


def run(a, b, s, block=4096):
    c = torch.empty_like(a)
    triad_kernel[(triton.cdiv(a.numel(), block),)](a, b, c, a.numel(), s, BLOCK=block)
    return c
```
Call only functions that exist in triton.language."""


def task_block(task_src, example=False):
    extra = f"\n\n{EXAMPLE}" if example else ""
    return f"You are writing a Triton kernel that replaces a PyTorch operator.\n\n# Reference operator (KernelBench)\n```python\n{task_src.strip()}\n```\n\n{RULES}{extra}"


def first_prompt(task_src, example=False):
    return f"{task_block(task_src, example)}\n\n{ASK_FIRST}"


def next_prompt(task_src, last_code, feedback, history, example=False):
    code = f"```python\n{last_code.strip()}\n```" if last_code else "(no kernel yet)"
    return (f"{task_block(task_src, example)}\n\n# Your last kernel\n{code}\n\n# Feedback on that kernel\n{feedback.strip()}\n\n"
            f"# History\n{history}\n\n{ASK_NEXT}")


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
        return "Your last reply had no complete ```python code block with a ModelNew class. It may have hit the token limit."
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


def feedback_text(cond, ev):
    """F0 for every condition. The two F2 conditions add the same measurement, in two presentations."""
    base = f0_text(ev)
    if cond == "F0":
        return base
    prof = (ev or {}).get("profile") or {}
    key = "raw_text" if cond == "F2_raw" else "processed_text"
    if prof.get(key):
        title = "Nsight Compute metrics" if cond == "F2_raw" else "Nsight Compute summary"
        return f"{base}\n\n# {title}\n{prof[key]}"
    if ev is None or ev.get("verdict") in ("load_error", "runtime_error", "crash", "timeout"):
        return base
    return f"{base}\n\n# Nsight Compute\nNo profile is available for this kernel: {prof.get('reason', 'not run')}."


def history_item(turn, ev):
    if ev is None:
        return f"Turn {turn}: no code"
    v = ev.get("verdict")
    if v == "verified":
        return f"Turn {turn}: correct, {ev['speedup']:.2f}x" if ev.get("speedup") is not None else f"Turn {turn}: correct"
    return f"Turn {turn}: " + {"load_error": "compile or load error", "runtime_error": "runtime error", "crash": "crash",
                               "timeout": "timed out"}.get(v, "wrong output")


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
    "bf16": "        with torch.autocast('cuda', dtype=torch.bfloat16):\n            y = self.m(*x)\n        return y.float()\n",
}


def control_source(kind):
    return _HEAD + CONTROL_BODIES[kind]
