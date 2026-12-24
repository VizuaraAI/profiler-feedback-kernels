import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def flip_cols_kernel(x_ptr, y_ptr, n, width, BLOCK: tl.constexpr):
    # y[r, c] = x[r, width - 1 - c]
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    r = offs // width
    c = offs % width
    x = tl.load(x_ptr + r * width + (width - 1 - c), mask=mask, other=0.0)
    tl.store(y_ptr + offs, x, mask=mask)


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


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        assert x.dim() == 2 and self.dim in (1, -1)
        x = x.contiguous()
        rows, width = x.shape
        n = x.numel()
        grid = (triton.cdiv(n, BLOCK),)
        flipped = torch.empty_like(x)
        flip_cols_kernel[grid](x, flipped, n, width, BLOCK=BLOCK)
        cs = torch.empty_like(x)
        cumsum_rows_kernel[(rows,)](flipped, cs, width, width, width, BLOCK=BLOCK)
        out = torch.empty_like(x)
        flip_cols_kernel[grid](cs, out, n, width, BLOCK=BLOCK)
        return out
