import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 1024
EPS = 1e-6     # pairwise_distance's default


@triton.jit
def sub_kernel(a_ptr, b_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, a - b, mask=mask)


@triton.jit
def add_scalar_kernel(x_ptr, y_ptr, n, s, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, x + s, mask=mask)


@triton.jit
def row_norm2_kernel(x_ptr, y_ptr, width, BLOCK: tl.constexpr):
    # one program per row: sqrt(sum(x * x))
    row = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, width, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * width + offs, mask=offs < width, other=0.0)
        acc += x * x
    tl.store(y_ptr + row, tl.sqrt(tl.sum(acc, axis=0)))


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


def _ew_grid(n):
    return (triton.cdiv(n, BLOCK),)


class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = float(margin)

    def _pairwise_distance(self, x1, x2):
        # torch: norm(x1 - x2 + eps, 2, dim=-1)
        rows, width = x1.shape
        n = x1.numel()
        diff = torch.empty_like(x1)
        sub_kernel[_ew_grid(n)](x1, x2, diff, n, BLOCK=BLOCK)
        shifted = torch.empty_like(x1)
        add_scalar_kernel[_ew_grid(n)](diff, shifted, n, EPS, BLOCK=BLOCK)
        dist = torch.empty(rows, device=x1.device, dtype=torch.float32)
        row_norm2_kernel[(rows,)](shifted, dist, width, BLOCK=BLOCK)
        return dist

    def forward(self, anchor, positive, negative):
        a, p, q = anchor.contiguous(), positive.contiguous(), negative.contiguous()
        d_pos = self._pairwise_distance(a, p)
        d_neg = self._pairwise_distance(a, q)
        rows = d_pos.numel()
        # clamp_min(margin + d_pos - d_neg, 0), then the mean
        t1 = torch.empty_like(d_pos)
        add_scalar_kernel[_ew_grid(rows)](d_pos, t1, rows, self.margin, BLOCK=BLOCK)
        t2 = torch.empty_like(d_pos)
        sub_kernel[_ew_grid(rows)](t1, d_neg, t2, rows, BLOCK=BLOCK)
        t3 = torch.empty_like(d_pos)
        clamp_min_kernel[_ew_grid(rows)](t2, t3, rows, 0.0, BLOCK=BLOCK)
        n_parts = triton.cdiv(rows, BLOCK)
        parts = torch.empty(n_parts, device=a.device, dtype=torch.float32)
        partial_sum_kernel[(n_parts,)](t3, parts, rows, BLOCK=BLOCK)
        out = torch.empty((), device=a.device, dtype=torch.float32)
        final_mean_kernel[(1,)](parts, out, n_parts, float(rows), BLOCK=BLOCK)
        return out
