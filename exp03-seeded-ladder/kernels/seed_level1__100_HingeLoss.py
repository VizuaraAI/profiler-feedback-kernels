import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def mul_bcast_kernel(p_ptr, t_ptr, y_ptr, n, d, BLOCK: tl.constexpr):
    # predictions (rows, d) times targets (d,), broadcast along the last dimension
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    t = tl.load(t_ptr + offs % d, mask=mask, other=0.0)
    tl.store(y_ptr + offs, p * t, mask=mask)


@triton.jit
def rsub_scalar_kernel(x_ptr, y_ptr, n, s, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, s - x, mask=mask)


@triton.jit
def clamp_min_kernel(x_ptr, y_ptr, n, lo, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, tl.maximum(x, lo), mask=mask)


@triton.jit
def partial_sum_kernel(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(part_ptr + pid, tl.sum(x, axis=0))


@triton.jit
def final_mean_kernel(part_ptr, out_ptr, n_parts, n_total, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_parts, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.load(part_ptr + offs, mask=offs < n_parts, other=0.0)
    tl.store(out_ptr, tl.sum(acc, axis=0) / n_total)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        p = predictions.contiguous()
        t = targets.contiguous()
        n = p.numel()
        d = t.numel()
        grid = (triton.cdiv(n, BLOCK),)
        prod = torch.empty_like(p)
        mul_bcast_kernel[grid](p, t, prod, n, d, BLOCK=BLOCK)
        diff = torch.empty_like(p)
        rsub_scalar_kernel[grid](prod, diff, n, 1.0, BLOCK=BLOCK)
        clamped = torch.empty_like(p)
        clamp_min_kernel[grid](diff, clamped, n, 0.0, BLOCK=BLOCK)
        n_parts = grid[0]
        parts = torch.empty(n_parts, device=p.device, dtype=torch.float32)
        partial_sum_kernel[grid](clamped, parts, n, BLOCK=BLOCK)
        out = torch.empty((), device=p.device, dtype=torch.float32)
        final_mean_kernel[(1,)](parts, out, n_parts, float(n), BLOCK=BLOCK)
        return out
