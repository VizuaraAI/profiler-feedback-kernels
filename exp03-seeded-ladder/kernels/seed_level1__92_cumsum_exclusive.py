import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def cumsum_rows_kernel(x_ptr, y_ptr, length, x_row_stride, y_row_stride, BLOCK: tl.constexpr):
    # one program per row, a running carry across chunks
    row = tl.program_id(0)
    carry = tl.sum(tl.zeros([BLOCK], dtype=tl.float32), axis=0)
    for start in range(0, length, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < length
        x = tl.load(x_ptr + row * x_row_stride + offs, mask=mask, other=0.0)
        c = tl.cumsum(x, axis=0) + carry
        tl.store(y_ptr + row * y_row_stride + offs, c, mask=mask)
        carry += tl.sum(x, axis=0)


@triton.jit
def fill_kernel(y_ptr, n, value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(y_ptr + offs, tl.zeros([BLOCK], dtype=tl.float32) + value, mask=mask)


@triton.jit
def cat_cols_kernel(a_ptr, b_ptr, y_ptr, n, width, BLOCK: tl.constexpr):
    # y[r, 0] = a[r], y[r, c] = b[r, c - 1] for c >= 1; y has width columns, b has width - 1
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    r = offs // width
    c = offs % width
    a = tl.load(a_ptr + r, mask=mask & (c == 0), other=0.0)
    b = tl.load(b_ptr + r * (width - 1) + c - 1, mask=mask & (c > 0), other=0.0)
    tl.store(y_ptr + offs, tl.where(c == 0, a, b), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        assert x.dim() == 2 and self.dim in (1, -1)
        x = x.contiguous()
        rows, width = x.shape
        narrowed = x.narrow(dim=1, start=0, length=width - 1)        # a view, no kernel
        cs = torch.empty((rows, width - 1), device=x.device, dtype=x.dtype)
        cumsum_rows_kernel[(rows,)](narrowed, cs, width - 1, x.stride(0), cs.stride(0), BLOCK=BLOCK)
        zeros = torch.empty((rows, 1), device=x.device, dtype=x.dtype)
        fill_kernel[(triton.cdiv(rows, BLOCK),)](zeros, rows, 0.0, BLOCK=BLOCK)
        out = torch.empty_like(x)
        n = out.numel()
        cat_cols_kernel[(triton.cdiv(n, BLOCK),)](zeros, cs, out, n, width, BLOCK=BLOCK)
        return out
