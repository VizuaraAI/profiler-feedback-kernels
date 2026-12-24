"""A STREAM-style triad, c = a + 3 b. Used as a kernel whose memory traffic can be predicted by hand."""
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


def make(n, block=4096):
    a = torch.rand(n, device="cuda", dtype=torch.float32)
    b = torch.rand(n, device="cuda", dtype=torch.float32)
    c = torch.empty_like(a)
    grid = (triton.cdiv(n, block),)

    def fn():
        triad_kernel[grid](a, b, c, n, 3.0, BLOCK=block)
        return c
    fn.check = lambda: float((c - (a + 3.0 * b)).abs().max())
    return fn
