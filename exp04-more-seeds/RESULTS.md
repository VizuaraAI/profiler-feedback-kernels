# Profiler feedback for kernel-writing models: more seeds on the tasks with room

## The question

When a language model starts from a working Triton kernel and is asked to make it faster over four turns, does a processed Nsight Compute summary of the current kernel help it more than timing and correctness feedback alone? Our previous run tested this on four KernelBench tasks with three sampling seeds and found no effect. Its spread between seeds was larger than every difference, though, and nearly all of that spread came from a few trajectories with large gains on two tasks, HingeLoss and TripletMarginLoss. This run asks the same question on those two tasks with ten new seeds per cell.

## Setup

Three open models, Qwen3.5-4B and Qwen3.5-9B (thinking off) and Qwen3-Coder-30B-A3B, served with vLLM at temperature 0.6. Each trajectory starts from the same seed kernel, a direct op-by-op Triton translation of the PyTorch reference. It runs four refinement turns under one of two conditions: F0 (errors, correctness and speed-up only) or F2p (F0 plus a summary of at most 300 tokens of the current kernel's Nsight Compute profile). That gives 3 models x 2 conditions x 2 tasks x 10 seeds, 120 trajectories and 480 candidates. Every candidate was verified and timed on an H100 in an isolated process, and every final kernel was timed again in a fresh container. Gain is the re-timed speed-up of the final kernel over the seed, with a floor of 1.0, and G is the mean over seeds of the geometric mean over the two tasks.

The decision rule was fixed and hashed before any GPU job. It defines, for each model, the difference in G between F2p and F0, with a 95% bootstrap interval over seeds within each task. The labels are EFFECT (interval above 0), HURTS (below 0), NO_EFFECT_ABOVE_X (upper end below 0.50 in G, the effect we expected this run to be able to exclude) and UNDECIDED. One amendment, also hashed before any result was computed, re-ran eight trajectories that had stopped on a file-system error in our own logging code.

## Results

| Model | G, F0 | G, F2p | Difference | 95% interval | Label |
|-|-|-|-|-|-|
| 4B | 1.106 | 1.124 | +0.018 | -0.148 to +0.208 | NO_EFFECT_ABOVE_X |
| 9B | 1.000 | 1.144 | +0.144 | +0.0002 to +0.386 | EFFECT |
| 30B | 1.221 | 1.548 | +0.327 | -0.171 to +0.746 | UNDECIDED |
| Pooled (secondary) | 1.109 | 1.272 | +0.163 | -0.026 to +0.341 | not labelled |

The rule's overall outcome is SIZE_DEPENDENT, but the 9B result is degenerate. Under F0 the 9B model never produced a verified candidate (0 of 80), so every F0 gain is 1.0, and the interval cannot fall below zero. Its lower end is held above zero by one gain of 1.002, which is inside the timing noise. Without it the label would be NO_EFFECT_ABOVE_X. We do not read this run as evidence that the profile makes working kernels faster.

Trajectories with a gain above 1.3 were twice as common with the profile (12 of 60 against 6 of 60, Fisher p = 0.20). All controls passed: timing A/A within 0.03%, a doubled reference at 0.50x, every corrupted output rejected, ncu counters scaling as expected, and a timing difference between containers of at most 0.17%.

## What we noticed afterwards

This reading was made after the verdict and is not part of it. The clearest difference between the conditions is in correctness, not speed. With the profile, 37 of 240 candidates verified, against 16 of 240 without it, and 23 of 60 trajectories reached a verified kernel, against 9 of 60. The 4B and 9B models account for this; the 30B model verified 9 of 80 in both conditions. Once a model had a correct kernel, it found the same few kernel shapes under either condition. Fusing HingeLoss's element-wise steps gave 2.24x over the seed, and a fused row kernel for TripletMarginLoss gave about 4x, within about 10% of reading each input once at full memory bandwidth. Every seed kernel in both tasks runs at 91% to 95% of DRAM bandwidth, so both tasks are memory bound throughout, and the only gain left is reading fewer bytes.

The next test of the same question should pre-register the share of candidates that verify, with and without the profile, as its primary outcome.
