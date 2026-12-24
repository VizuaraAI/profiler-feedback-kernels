import torch
import torch.nn as nn
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def plane_stats_kernel(x_ptr, sum_ptr, sq_ptr, hw, BLOCK: tl.constexpr):
    # one program per (n, c) plane of hw contiguous values: sum and sum of squares
    plane = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, hw, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + plane * hw + offs, mask=offs < hw, other=0.0)
        acc += x
        acc2 += x * x
    tl.store(sum_ptr + plane, tl.sum(acc, axis=0))
    tl.store(sq_ptr + plane, tl.sum(acc2, axis=0))


@triton.jit
def channel_stats_kernel(sum_ptr, sq_ptr, w_ptr, b_ptr, rm_ptr, rv_ptr, scale_ptr, shift_ptr,
                         batch, channels, count, eps, momentum, BLOCK: tl.constexpr):
    # one program per channel: batch mean and biased variance, the affine scale and shift, running statistics
    c = tl.program_id(0)
    s = tl.zeros([BLOCK], dtype=tl.float32)
    s2 = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, batch, BLOCK):
        nn_ = start + tl.arange(0, BLOCK)
        m = nn_ < batch
        s += tl.load(sum_ptr + nn_ * channels + c, mask=m, other=0.0)
        s2 += tl.load(sq_ptr + nn_ * channels + c, mask=m, other=0.0)
    mean = tl.sum(s, axis=0) / count
    var = tl.sum(s2, axis=0) / count - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    tl.store(scale_ptr + c, w * rstd)
    tl.store(shift_ptr + c, b - mean * w * rstd)
    rm = tl.load(rm_ptr + c)
    rv = tl.load(rv_ptr + c)
    tl.store(rm_ptr + c, (1.0 - momentum) * rm + momentum * mean)
    tl.store(rv_ptr + c, (1.0 - momentum) * rv + momentum * var * count / (count - 1.0))


@triton.jit
def normalize_kernel(x_ptr, scale_ptr, shift_ptr, y_ptr, n, hw, channels, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    c = (offs // hw) % channels
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    sc = tl.load(scale_ptr + c, mask=mask, other=0.0)
    sh = tl.load(shift_ptr + c, mask=mask, other=0.0)
    tl.store(y_ptr + offs, x * sc + sh, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x):
        x = x.contiguous()
        batch, channels, h, w = x.shape
        hw = h * w
        planes = batch * channels
        sums = torch.empty(planes, device=x.device, dtype=torch.float32)
        sqs = torch.empty(planes, device=x.device, dtype=torch.float32)
        plane_stats_kernel[(planes,)](x, sums, sqs, hw, BLOCK=BLOCK)
        scale = torch.empty(channels, device=x.device, dtype=torch.float32)
        shift = torch.empty(channels, device=x.device, dtype=torch.float32)
        channel_stats_kernel[(channels,)](sums, sqs, self.bn.weight, self.bn.bias, self.bn.running_mean, self.bn.running_var,
                                          scale, shift, batch, channels, float(batch * hw), self.bn.eps, self.bn.momentum,
                                          BLOCK=BLOCK)
        out = torch.empty_like(x)
        n = x.numel()
        normalize_kernel[(triton.cdiv(n, BLOCK),)](x, scale, shift, out, n, hw, channels, BLOCK=BLOCK)
        return out
