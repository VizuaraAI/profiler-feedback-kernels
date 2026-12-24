# Exp01, topic 05: lab note

Run by the Vizuara research team on 5 November 2026.

## In short

The pre-registered outcome is PIVOT. Qwen3.5-4B wrote 3 verified kernels out of 360 candidates. It solved at most one task in any seed and any condition, always the task with the shortest runtime, and its best re-timed speed-up, 1.03x, is within the noise on that task.

The feedback ladder was barely tested on this model, because feedback needs a kernel that runs. Of the 240 candidates in the two F2 conditions, only 9 returned counters. So this run says nothing about whether processed feedback helps a 4B model. It says that this model, set up this way, does not reach the point where the question applies.

The other result matters as much. The frontier API model, Sonnet 5.5, was correct on all ten tasks in both conditions, and feedback did not lift it: G was 1.758 under F0 and 1.745 under F2-processed, with fast_1 at 0.4 in both. The conditions of the RETHINK outcome also hold, although PIVOT comes first in the rule. Moving to a larger small model will not fix this part. These ten tasks, against a TF32 baseline, in four turns, do not separate the rungs for the model that can write the kernels.

The run cost $7.22 on Modal by its billing report and $1.47 on OpenRouter.

## What we ran

Everything follows Section 6 of the literature review, except for the changes listed under Departures.

**Tasks.** Ten KernelBench tasks at commit 423217d9, unchanged.

**4B arm.** `Qwen/Qwen3.5-4B` at revision 851bf6e8, Apache-2.0 and not gated (checked on Hugging Face on 5 November). vLLM 0.32.0 on one L40S, temperature 0.6, at most 8,192 new tokens per turn. Three conditions, three seeds, four turns, 360 candidates.

**Sonnet arm.** Sonnet 5.5 through OpenRouter, with Anthropic as the only provider and no fallbacks, effort medium, at most 8,192 tokens. Two conditions, one seed, four turns, 80 calls. Every one of the 81 calls, including the smoke call, was served by Anthropic with that model and logged its cost.

**Evaluation.** H100 containers with no secrets and no volume and with the network blocked. Each candidate ran in its own process with a clean environment. The baseline is PyTorch with TF32 allowed, in the same process, in ABBA order, with a 256 MB flush before each trial, 10 warm-up runs and 100 timed runs. ncu ran with clock control set to none and the six sections from the review. Torch 2.13.0, Triton 3.7.1 and the CUDA image are pinned by hash and digest, from topic 31's lock files.

**Order.** The rule was hashed at 10:16 IST before any smoke test. The amendment and the run settings were hashed at 10:38 and 10:50, before the first main candidate. The rule's SHA-256 starts 0e5b1e4f, and `analyze.py` refuses to run if it differs.

## Main table

G is the geometric mean over the ten tasks of the best verified speed-up, with an unsolved task counted as 1.0, re-timed in a fresh container and averaged over seeds. The range is max minus min over seeds, and Sonnet has one seed. Dollars per task use list rates: H100 and L40S seconds, and OpenRouter's logged cost. The L40S share includes idle time.

| Model, condition | G (range) | fast_1 (range) | Correct tasks | Verified candidates | USD per task | Gap closed |
|-|-|-|-|-|-|-|
| 4B, F0 | 1.001 (0.003) | 0.03 (0.1) | 0.33 | 2 of 120 | 0.0181 | reference |
| 4B, F2-raw | 1.000 (0) | 0 (0) | 0.33 | 1 of 120 | 0.0265 | -0.001 |
| 4B, F2-processed | 1.000 (0) | 0 (0) | 0 | 0 of 120 | 0.0267 | -0.001 |
| Sonnet, F0 | 1.758 | 0.4 | 10 | 30 of 40 | 0.0932 | reference |
| Sonnet, F2-processed | 1.745 | 0.4 | 10 | 32 of 40 | 0.1178 | not defined |

The busy-only L40S figure lowers the 4B costs to 0.0161, 0.0244 and 0.0246. The one figure the review asks for is shown with this note. Its lines are flat.

Sonnet's best re-timed speed-up by task, under F0 and F2-processed:

| Task | F0 | F2-processed |
|-|-|-|
| Level 1, LayerNorm | 25.49 | 25.13 |
| Level 1, MinGPTNewGelu | 7.50 | 7.62 |
| Level 1, Softmax | 1.33 | 1.31 |
| Level 1, Matmul with diagonal | 1.00 | 1.04 |
| Level 1, GELU | 1.00 | 1.00 |
| Level 2, Gemm BatchNorm GELU ReLU | 1.11 | 1.00 |
| Level 2, tasks 9, 12, 29, 40 | 1.00 each | 1.00 each |

Two tasks carry G. The four matrix tasks at 1.00 have verified kernels, but those run at 0.22x to 0.28x. They use IEEE precision against a cuBLAS TF32 baseline that takes about 0.4 to 2 ms.

## The rule

PIVOT fired: correct tasks are at most 1 in every 4B condition (0.33, 0.33, 0).

| Branch | Holds | Numbers |
|-|-|-|
| Controls | all pass | C7 not applicable |
| FIX_FIRST | no | largest difference in speed-up between containers 1.15%; re-time against loop 1.4% |
| PIVOT | yes | see above |
| GO | no | correct tasks 0.33 under F0, below 3; G gain -0.001, fast_1 gain -0.03 |
| STRONG_GO | no | gap closed -0.001 |
| RETHINK | conditions hold | 4B pairs within spread; Sonnet G gain -0.013 against a noise estimate of 0.088 |

The Sonnet noise estimate is one number, from two samples at turn 1, as the rule warned in advance. The difference at turn 1, before any feedback, was 0.053 in G (1.751 and 1.698 in the loop). That is larger than the difference at the end.

## The controls

All of these ran on the same H100 harness before the main arms, and the re-timing repeated the first one.

| Control | Result |
|-|-|
| C1, wrapper around the reference, 0.95x to 1.05x on ten tasks | 0.977x to 1.012x |
| C2, reference run twice, 0.40x to 0.60x | 0.500x to 0.534x |
| C3, zeros, half written, 1e-2 noise, changed input rejected | 10 of 10 each |
| C3, wrapper and 1e-6 noise accepted | 10 of 10 each |
| C4, triad at 2^26 and 2^27 | DRAM read ratio 2.0001, instructions 2.000, read 536,886,016 bytes against 536,870,912 expected |
| C4, F2-raw metrics present on the seed | 100% |
| C5, prompts carry the right text | no failures; turn 1 identical across conditions |
| C6, summary at most 300 tokens | largest 116, on only 9 summaries |
| C7, identical code at turn 1 | not applicable, no such pairs |

Zeros pass KernelBench's check on two tasks (Softmax and level 2 task 9) and our check rejects them, as Agarwal et al. warn. Sonnet's verified kernels show that the harness accepts real Triton code, which is the positive control the 4B result needs. A BF16 wrapper fails on all five tasks with an `nn.Linear`.

**Timing noise.** Ten fresh processes in each of two containers. Medians of the speed-up were 5.417 and 5.355 for the layer normalization seed, 0.9963 and 0.9958 for a GEMM wrapper, and 0.9997 and 0.9996 for a Softmax wrapper. The absolute time of the GEMM wrapper moved by 6.3% between containers (0.401 and 0.427 ms), so the review's literal wording of "timings of the same kernel" would have fired on that one kernel. The rule tests the speed-up, as written in advance, because that is the only thing reported. Re-timing 22 kernels moved them by a median of 1.4%. The diagonal matrix task runs for only 0.07 ms, and its wrapper read 0.97x to 0.98x, so differences of a few percent on that task are noise.

## Why the 4B model stops (post hoc)

This section and the next were written after the verdict and are not part of it. The numbers are in `posthoc.json`.

| Outcome of 360 candidates | Count |
|-|-|
| Runtime or Triton compile error | 218 |
| No code block | 90 |
| Load or syntax error | 31 |
| Wrong output | 16 |
| Timed out | 2 |
| Verified | 3 |

The errors are mostly invented or misused Triton calls: `tl.inf` 14 times, `tl.tanh` 11 times, `element_type` 5 times, along with shape and argument errors. Of the candidates, 98 reached the token limit and 89 of those left no code, usually because the model repeated itself. Error counts do not fall with turns under any condition. Under F2-processed, runtime errors went from 17 at turn 1 to 25 at turn 4. The share with no code does fall, from 43 of 90 at turn 1 to 12 of 90 at turn 4, since later prompts hold a kernel to edit.

All three verified kernels are on the diagonal matrix task, in seed 2. The best re-timed at 1.03x, within that task's noise.

Counted per verified kernel, the 4B arm is the expensive one, despite its low price per task: about $0.27 under F0 and $0.80 under F2-raw, with none under F2-processed. Sonnet costs about $0.03 and $0.04.

## What Sonnet did with the feedback (post hoc)

Sonnet's four-turn pattern on the matrix tasks is the same in both conditions. It writes a TF32 kernel at turn 1, the check rejects it, it writes an IEEE kernel at turn 2 that is correct and about four times slower than the baseline, it goes back to TF32 at turn 3, and returns to IEEE at turn 4. G in the loop rose by 2% under F0 and 4% under F2-processed from turn 1 to turn 4, and F2-processed costs 26% more per task, because of the profile time.

**The rejected kernels.** 8 candidates in each condition pass KernelBench's check and fail ours, an invalid rate of 21% and 20%. These numbers should not be read as evidence for the correctness rung. In 12 of the 16, Triton's TF32 result is 1.2 to 1.5 times our limit (relative error 7.5e-4 to 1.1e-3 against 6.0e-4 to 7.0e-4). The limit is twice the error of cuBLAS's own TF32, and Triton's TF32 is less accurate than that. The other 4 are task 9, where the output is almost entirely zero after ReLU, and values near the threshold differ.

We timed those 16 after the verdict to see whether the tolerance changed the Sonnet numbers. They run at 0.74x to 1.14x. If they had counted, G would be 1.783 under F0 and 1.749 under F2-processed, and fast_1 would be 0.6 and 0.5. The order of the conditions stays the same, and feedback still shows no gain.

Sonnet also wrote less than the review assumed: about 1,450 output tokens per call against 6,000, and only 3 of 81 calls reported any reasoning tokens (1,914 of 117,853). That is why the arm cost $1.47 and not $5.60.

## What this means for the paper

**The priced map still stands as a claim, but not on this task set.** Before the grid, three things need changing, and this run gives a reason for each.

1. **The small end.** The rule moves it to Qwen3.5-9B or Qwen3-Coder-30B-A3B. A floor this low means a 4B model cannot be the bottom row of the map without a working seed kernel or a training step.
2. **The tasks.** Six of the ten stay at 1.00 for Sonnet in four turns once the baseline uses TF32, and the other four move little after turn 1. The review's Rethink branch suggests the MoE decode operators or more turns. KernelPro's 3.35x and 4.00x came from 42 tasks, 30 iterations and 15 seeds in CUDA on an A100, so this run does not contradict them. It only shows that four turns on these ten tasks with this baseline do not reproduce the separation.
3. **The tolerance.** Whether Triton's TF32 counts as correct decides what the matrix tasks mean. It should be settled in the first discussion.

The harness, the controls and the cost accounting all worked, and they carry over. The evaluation is also cheap: 2.3 H100 seconds per candidate under F0 and about 4 under F2 for the 4B arm, because so many candidates fail early, and 4.8 and 10.4 for Sonnet.

## Departures from the review and from the rule

- **Amendment 1, written before any main candidate (`decision_rule_amendment_1.json`).** Control C3 caught a mistake in our own rule: the wrapper around the reference failed on three matrix tasks, because the absolute tolerance was not in the output's units. We fixed the units. The thresholds did not change.
- **4B thinking off.** With the model's default, all 8 smoke requests reached the token limit inside the reasoning and gave no answer (`results/smoke4b_thinking_on_summary.json`). We kept the 8,192 limit and turned thinking off. Sonnet kept adaptive thinking, so the arms differ here. A 4B run with thinking on and a larger limit is untested.
- **TF32 tolerance.** The review left this open. Our definition is in the rule, and literal 1e-4 is reported as `G_literal_loop`.
- **Two H100 containers, not one.** This shortens the L40S idle time. The H100 seconds per candidate are unchanged.
- **Reports.** A network-blocked container cannot return a large value, so the `.ncu-rep` files were not kept. The raw page, with every metric collected, is kept for each profile. The stall reasons come from the warp state ratios in the review's six sections. Spills come from ncu's local spilling requests.
- **Code after the freeze.** Only `ctl.py` changed, to pass the confirmation flag when stopping an app, plus the post hoc scripts and the figure.

## Ablation A1

The samples are pre-generated, so the student needs no key: `results/main4b/a1_samples/`, 4 samples for each of 10 tasks and 2 backends, 80 in all, with prompts. Of these, 26 of 40 Triton and 25 of 40 CUDA samples contain a code block. They were generated with thinking off and have not been compiled.

## Caveats

- **One seed for Sonnet.** Its noise estimate is a single difference, and its comparison rests on two tasks.
- **Four turns only.** More turns could separate the rungs.
- **Few summaries reached the 4B model.** C6 rests on 9 summaries, and we did not count Sonnet's on a tokenizer (the longest is 601 characters).
- **Turn 1 samples diverged.** The same request seed gave the same text in only 1 of 30 cases across conditions, so turn 1 is a set of independent draws and not a repeat.
- **Prices.** Dollars per task use list rates and exclude container start-up. The Modal total includes two smoke attempts that gave no usable result, and about $0.14 for the post hoc timing, including one failed start of its script.
- **Candidate code.** The 4B log shows one GPU memory fault, which we take to be a candidate's bad pointer. The run carried on, and we saw no effect on other candidates.

## Files

`exp01_modal.py` holds all stages and `ctl.py` launches them. `harness.py` is the evaluator, `summarize.py` writes both F2 presentations, and `common.py` holds the prompts and control candidates. `decision_rule.json`, its amendment and `run_config.json` are hashed in `logs/`. `analyze.py` writes `summary.json`; `posthoc.py` and `posthoc_time.py` write `posthoc.json` and `results/posthoc_time.jsonl`; `make_figure.py` draws the figure. Under `results/`: `main4b/traj` and `main_sonnet/traj` hold every prompt, reply, kernel and verdict; `probe_a.json` and `probe_b.json` the controls and noise test; `retime.jsonl` the re-timing; `openrouter_costlog.jsonl` every call's cost; `billing.json` Modal's rows.
