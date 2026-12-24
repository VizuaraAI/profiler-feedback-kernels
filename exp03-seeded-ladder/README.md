# Exp03: the seeded ladder

Paper: Exp03. Internal folder: `exp03-seeded-ladder` (topic 05), run on 11 and 12 November 2026.

## What it asks

When every model starts from the same working Triton kernel, does processed profiler feedback make its refinements faster than timing feedback alone, and does that change with model size? Each seed kernel was written by one fixed recipe, set down in the rule before any seed existed: a direct translation of the PyTorch reference into Triton, one kernel per operation, each intermediate written to memory. Of Exp02's six tasks, four seeds passed the evaluator (HingeLoss, TripletMarginLoss, Softsign, BatchNorm); the two cumsum seeds failed the pointwise check and were dropped, as the rule required. Qwen3.5-4B, Qwen3.5-9B and Qwen3-Coder-30B-A3B each ran F0 and F2-processed with three sampling seeds and four turns, 288 candidates.

The rule's outcome was NO_EFFECT. All three models were NO_DIFFERENCE: the gap between conditions was smaller than that model's spread over seeds.

## What it backs in the paper

| Paper | Numbers | File and key |
|-|-|-|
| Section III, Exp03 paragraph | verified shares 42%, 41%, 49% | `summary.json`, `per_model.*.verified_share` |
| | differences in G of +0.04, -0.25, +0.23 against spreads of 0.33, 0.89, 0.91 | `summary.json`, `per_model.*.diff` and `max_spread` |
| | Softsign fused to about 3.47x in every trajectory | `summary.json`, `gains` |
| Section III, Exp04 paragraph | F2-processed cost 1.4 to 1.9 times F0 per trajectory; gain above 1.0 per dollar higher under F0 for the 4B and 9B models | `summary.json`, `cost` |
| Section II, Feedback | summaries of at most 213 tokens in this run | `summary.json`, `controls.C6` |

Softsign's memory bound of 3.9 is in Exp02's `screen_ranked.json`.

## How to run

The setup is Exp01's: Modal, an L40S under vLLM 0.32.0 for each model and a network-blocked H100 for every candidate. Set `MODAL_PROFILE`. The model weights are read from the volumes that the `download` steps of Exp01 (`irb05-exp01`) and Exp02 (`irb05-exp02`) fill. `ctl.py` lists the steps in order: `probe all`, `probe noise` and `probe seeds` (the controls, the timing noise and the seed check), `plan` (seed admission and the cut rule, from the probe records only), `freeze`, `arms`, `guard`, `pull`, `retime-jobs` and `retime`. Then `python3 analyze.py` applies `decision_rule.json` and writes `summary.json`.

`analyze.py` reads the per-candidate records in `results/`, which hold every prompt, reply, kernel and verdict and are not in this repository. `seeds.json` holds the seed check: each seed's code, whether it was admitted and why, and the evaluator's record of it.

## Pre-registration

`decision_rule.json` was hashed at 08:47 IST on 11 November, before any seed was written (`logs/decision_rule_sha256_at_write.log`, SHA-256 starting 2eb9a723). The seeds, `seeds.json`, `run_config.json` and the code were hashed at 08:59, after the seed check and before the first model call (`logs/frozen_sha256_before_main.log`). `analyze.py` refuses to run if the rule's hash differs. Every file in the freeze log matches, except `ctl.py`.

## Changes from the code as run

- `ctl.py`: the Modal profile comes from `MODAL_PROFILE` instead of being written into the file, and `import os` was added for that. During the run, after the freeze, one other line of `ctl.py` changed: the billing query starts on 11 November instead of "today", because the run crossed a day in UTC. No threshold changed.

Nothing else differs. The task files in `tasks/` are KernelBench's, unchanged (`tasks/SOURCE.txt`, `tasks/KERNELBENCH-LICENSE.txt`).
