# Exp02 pivot, topic 05: lab note

Run by the Vizuara research team on 5 November 2026.

## In short

The pre-registered outcome is RUNG_NOT_REACHED. The feedback rungs still do not reach the small model often enough for this run to say anything about feedback. Only 19 of 54 F2-raw candidates (35%) and 16 of 54 F2-processed candidates (30%) at turns 1 to 3 returned counters, against a gate of 50%. That is up from 9 of 240 in Exp01, but it does not pass.

The small model is Qwen3-Coder-30B-A3B, chosen by the smoke test, and it needed a worked Triton example in the prompt. It wrote 34 verified kernels out of 216, and all 34 are on one task, Softsign. On the other five tasks it wrote none. Softsign reached 3.47x at turn 1, close to the task's memory bound of 3.9, so even that task left no room for feedback to act. G is 1.231 in all three conditions.

Because the gate failed, the rule does not need a frontier reference, so we made no calls to the frontier model.

This run cost $4.88 on Modal by its billing report.

## The TF32 decision

TF32 counts as correct where the reference does a matrix multiplication, with a fixed limit of 2e-3 in relative error against the IEEE reference. Elsewhere the limit stays KernelBench's 1e-4.

The baseline runs in TF32, so asking for IEEE accuracy makes a kernel race with a handicap. Exp01's limit, twice cuBLAS's own TF32 error, rejected Triton's TF32 kernels only because Triton's TF32 is less accurate than cuBLAS's. The classes separate cleanly at 2e-3: Triton TF32 reached 7.5e-4 to 1.1e-3 in Exp01, and a BF16 wrapper 3.6e-3 to 1.1e-2. Control C3b here confirms it on one matrix task: the TF32 wrapper reads 3.3e-4 and passes, and the BF16 wrapper reads 3.8e-3 and fails. Exp01's task 9 kernels (2.5e-3 on hidden inputs whose output is almost all zero) stay rejected.

Read this way, Exp01's Sonnet numbers become G 1.780 under F0 and 1.749 under F2-processed, with fast_1 at 0.5 in both, using the post hoc timings. Exp01's verdict does not change. The main tasks in this run have no matrix multiplication, so the decision did not affect any number below.

## What we ran

**Tasks.** The rule fixed a screen before any model output existed. From 37 KernelBench level 1 tasks with no matrix or convolution work, we timed each PyTorch reference on the H100 and divided by a memory bound, (input bytes + output bytes) / 3.35 TB/s. This ratio is what we call headroom. On Exp01's tasks it reads about 52, 10, 2.3 and 1.1 for LayerNorm, MinGPT, Softmax and GELU, in the same order as Sonnet's best speed-ups there. LayerNorm and MinGPT are excluded here on purpose.

| Task | Baseline ms | Headroom |
|-|-|-|
| HingeLoss | 10.55 | 8.2 |
| cumsum_exclusive | 12.75 | 5.0 |
| cumsum_reverse | 11.41 | 4.4 |
| TripletMarginLoss | 4.27 | 4.4 |
| Softsign | 14.89 | 3.9 |
| BatchNorm | 8.73 | 3.4 |

KLDivLoss and L1Norm ranked high enough but failed the reference wrapper control, so the rule dropped them. RMSNorm was selected seventh, and the cut rule removed it.

**Model selection.** Four Exp01 tasks, 4 samples each, one turn, on two prompts. P0 is Exp01's prompt, and P1 adds one worked Triton kernel. The floor was at least 6 of 16 running and at least 2 of 16 verified.

| Model, prompt | Ran | Verified | Passes |
|-|-|-|-|
| Qwen3-Coder-30B-A3B, P0 | 5 | 0 | no |
| Qwen3.5-9B, P0 | 1 | 0 | no |
| Qwen3-Coder-30B-A3B, P1 | 8 | 2 | yes |
| Qwen3.5-9B, P1 | 2 | 0 | no |

So the main arm used the 30B model with P1. It passed the floor at exactly the minimum, and both verified kernels were GELU at 1.0x. Both models are Apache-2.0 and not gated (checked on Hugging Face on 5 November). Qwen3.5-9B ran with thinking off, as in Exp01.

**Main arm.** vLLM 0.32.0 on one L40S, temperature 0.6, at most 8,192 tokens, three conditions, three seeds, 4 turns, 216 candidates. The evaluator is Exp01's, with its network blocked and no secrets, and with a new tolerance for matrix tasks.

**Order.** The rule was hashed at 11:53 IST (SHA-256 31ae88f2) before the screen. The amendment, the task list and the run settings were hashed at 12:22, before the first main candidate.

## Main table

G and fast_1 are over six tasks, re-timed in a fresh container, averaged over seeds, with the range over seeds in brackets. Dollars per task use list rates, with idle L40S time included.

| Condition | G (range) | fast_1 | Correct tasks | Verified | Counters, turns 1 to 3 | USD per task |
|-|-|-|-|-|-|-|
| F0 | 1.2305 (0.0006) | 0.167 | 1.0 | 11 of 72 | not applicable | 0.0273 |
| F2-raw | 1.2306 (0.0003) | 0.167 | 1.0 | 11 of 72 | 19 of 54 | 0.0369 |
| F2-processed | 1.2306 (0.0006) | 0.167 | 1.0 | 12 of 72 | 16 of 54 | 0.0364 |

All three lines are one task. Softsign re-timed at 3.47x in every condition, and the other five tasks stay at 1.0.

## The rule

| Branch | Holds | Numbers |
|-|-|-|
| NO_TASKS, FLOOR | no | 7 tasks passed; 30B passed on P1 |
| NO_BUDGET | no, after amendment 1 | see Departures |
| Controls | all pass | C1 to C8, below |
| FIX_FIRST | no | largest speed-up difference between containers 0.80%; re-time against loop 0.23% |
| RUNG_NOT_REACHED | yes | 35% and 30%, against 50% |

The rule stops here. For the record, PIVOT_AGAIN's condition also holds, because correct tasks are 1.0 in every condition.

## The controls

| Control | Result |
|-|-|
| C1, wrapper around the reference, on the six tasks | 0.9997x to 1.0003x |
| C2, reference run twice | 0.5000x to 0.5008x |
| C3, zeros, half written, 1e-2 noise, changed input rejected | 6 of 6 each |
| C3, wrapper and 1e-6 noise accepted | 6 of 6 each |
| C3b, matrix control | TF32 wrapper passes, BF16 wrapper fails |
| C4, triad at 2^26 and 2^27 | DRAM read ratio 2.0000, instructions 2.000 |
| C5, prompts | no failures |
| C6, summary size | largest 120 tokens, over 49 summaries |
| C7, identical code at turn 1 | 3 pairs, largest difference well under 1% |
| C8, re-timed wrappers | 0.9997x to 1.0004x |

Timing noise is lower than in Exp01 because these tasks run for at least 4 ms. Absolute times moved by at most 2.3% between containers. The harness also verified Softsign kernels consistently, across seeds and turns, which shows that it accepts real Triton on these tasks.

## Why the counters did not arrive (post hoc)

This section is not part of the verdict. The numbers are in `posthoc.json` and `summary.json`.

Counters by task, of the F2 candidates at turns 1 to 3, F2-raw and then F2-processed:

| Task | F2-raw | F2-processed |
|-|-|-|
| Softsign | 89% | 100% |
| TripletMarginLoss | 67% | 44% |
| BatchNorm | 56% | 22% |
| cumsum_exclusive | 0% | 11% |
| HingeLoss | 0% | 0% |
| cumsum_reverse | 0% | 0% |

The share rose with turns, from 22% and 17% at turn 1 to 44% and 39% at turn 3, so correctness feedback does help the kernel run. It did not reach the gate within four turns. Of 216 candidates, 128 hit a runtime error, 53 gave wrong output, 34 were verified and 1 timed out. None hit the token limit, and the mean was 702 output tokens.

The errors are mostly about Triton itself. `tl.shared_memory`, which does not exist, appears 36 times, even with a worked example and a line asking for real functions only. Others are calling a jit function from Python (20, on cumsum_reverse), a non-constant `tl.arange` (15), and bad pointers on HingeLoss. Ten candidates defined kernels that never launched, so ncu had nothing to report.

HingeLoss has the most headroom and the fewest working kernels: its reduction to one number is what the model cannot write.

The cumulative and loss tasks are harder than an elementwise one, so headroom and writability pull in opposite directions on this pool. The one task the model can write, it writes near the bound on the first try. We did not predict this, and it is the main thing we take from the run.

## What this means for the paper

A size ladder that starts from a blank file measures whether the model can use Triton, and this happens before feedback has anything to act on. Two models and one prompt change have now failed the same way.

The next design we would propose gives every model a working seed kernel for each task, written by us or by Sonnet, and asks it to make the kernel faster. Then the first turn has a kernel that runs, so counters arrive almost every time, and the kernel has room left, so feedback has something to do. This changes the question from "write and tune" to "tune", and a reviewer will need to see that stated. We have not run it, and it needs its own rule.

Exp01's Sonnet result still stands: no gain from feedback on Exp01's tasks, in four turns. This run adds nothing to that, because Sonnet did not run here.

## Departures

- **Amendment 1 (`decision_rule_amendment_1.json`).** The cut rule first returned NO_BUDGET, which by the rule would have stopped the run. The cause was one hung candidate, which cost 180 s in the smoke test while the other 31 of that model took 2.5 to 5.5 s, and a 3 s padding in our code that the rule did not name. Before any main candidate we set the evaluator's timeout to 45 s (60 s under ncu), removed the padding, and hashed the change. A reader who prefers the rule as first written should read this run as NO_BUDGET.
- **The prompt.** P1 differs from Exp01's prompt by one worked kernel, as the rule allowed, so the 4B and 30B numbers are not a clean size comparison.
- **The `.ncu-rep` files** are not kept, as in Exp01. The raw page is kept for each profile.

## Caveats

- **Six tasks, one that works.** G here is one task's speed-up, and the fast_1 of 0.167 is that same task.
- **Headroom is a memory bound.** It ignores compute limits and what the operation needs in order, such as cumsum's sequential scan, so a high number does not promise a reachable speed-up.
- **The selection floor was met at its minimum,** on 16 samples.
- **The figure.** We did not draw the review's figure for this run, since all three lines sit on one point.

## Files

`exp02_modal.py` holds all stages and `ctl.py` launches them. `select_tasks.py` applies the screen. `harness.py`, `summarize.py` and `common.py` are Exp01's with the changes above. `decision_rule.json`, its amendment, `selected_tasks.json` and `run_config.json` are hashed in `logs/`. `analyze.py` writes `summary.json`, and `posthoc.py` writes `posthoc.json`. Under `results/`: `screen.json` and `screen_ranked.json` for the task screen; `selection.json` and `selection_*/` for the model choice; `main_small/traj` for every prompt, reply, kernel and verdict; `probe_a.json` and `probe_b.json` for the controls and noise test; `retime.jsonl` for the re-timing; `gate.json` for the gate; and `billing.json` for Modal's rows.
