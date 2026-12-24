"""Seed kernel for KernelBench level 1 task 40, written by hand: one kernel for mean and variance, one to normalize."""
import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def layernorm_stats_kernel(x_ptr, mean_ptr, var_ptr, L, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * L
    s1 = 0.0
    s2 = 0.0
    for start in range(0, L, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = tl.load(base + offs, mask=offs < L, other=0.0)
        s1 += tl.sum(v)
        s2 += tl.sum(v * v)
    mean = s1 / L
    tl.store(mean_ptr + pid, mean)
    tl.store(var_ptr + pid, s2 / L - mean * mean)


@triton.jit
def layernorm_apply_kernel(x_ptr, y_ptr, gamma_ptr, beta_ptr, mean_ptr, var_ptr, L, eps, BLOCK: tl.constexpr):
    sample = tl.program_id(0)
    chunk = tl.program_id(1)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < L
    inv = 1.0 / tl.sqrt(tl.load(var_ptr + sample) + eps)
    mean = tl.load(mean_ptr + sample)
    x = tl.load(x_ptr + sample * L + offs, mask=mask, other=0.0)
    g = tl.load(gamma_ptr + offs, mask=mask, other=1.0)
    b = tl.load(beta_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + sample * L + offs, (x - mean) * inv * g + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.normalized_shape = tuple(normalized_shape)
        self.gamma = nn.Parameter(torch.ones(self.normalized_shape))
        self.beta = nn.Parameter(torch.zeros(self.normalized_shape))
        self.eps = 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = math.prod(self.normalized_shape)
        B = x.numel() // L
        block = 4096
        x = x.contiguous()
        y = torch.empty_like(x)
        mean = torch.empty(B, device=x.device, dtype=x.dtype)
        var = torch.empty(B, device=x.device, dtype=x.dtype)
        layernorm_stats_kernel[(B,)](x, mean, var, L, BLOCK=block)
        layernorm_apply_kernel[(B, triton.cdiv(L, block))](x, y, self.gamma.data, self.beta.data, mean, var, L, self.eps,
                                                           BLOCK=block)
        return y
