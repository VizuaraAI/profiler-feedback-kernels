# Exp02: a larger small model, tasks chosen by headroom

Paper: Exp02. Internal folder: `exp02-pivot` (topic 05), run on 5 November 2026.

## What it asks

The same question as Exp01, after its PIVOT outcome moved the small end up. A one-turn screen chose Qwen3-Coder-30B-A3B with one worked Triton example in the prompt. The six tasks were chosen by headroom: the PyTorch reference time divided by a memory bound, (input bytes + output bytes) / 3.35 TB/s. The model ran three conditions (F0, F2-raw, F2-processed) with three seeds and four turns, 216 candidates.

The rule's outcome was RUNG_NOT_REACHED. Counters came back for 35% of F2-raw and 30% of F2-processed candidates at turns 1 to 3, against the 50% the rule required. All 34 verified kernels were on Softsign. `RESULTS.md` is the full lab note.

## What it backs in the paper

| Paper | Numbers | File and key |
|-|-|-|
| Section II, Runs | six tasks chosen by headroom | `screen_ranked.json` (the 37-task screen), `selected_tasks.json` (RMSNorm, seventh, was removed by the cut rule) |
| Section III, first paragraph | 34 of 216 verified, all on Softsign; counters for 35% and 30% against 50% | `posthoc.json` (`verdict_total`, `verdict_by_task`), `summary.json` (`why.gate`) |
| Section III, Exp03 paragraph | Softsign's memory bound of 3.9 | `screen_ranked.json`, `headroom` 3.87 |
| Section III, Exp04 paragraph | the read-once times of 1.28 ms (HingeLoss) and 0.96 ms (TripletMarginLoss) | `screen_ranked.json`, `floor_ms` |

## How to run

The setup is Exp01's: Modal, an L40S under vLLM 0.32.0 for the model and a network-blocked H100 for every candidate. Set `MODAL_PROFILE`. `ctl.py` lists the steps in order: `download` (Qwen3.5-9B and Qwen3-Coder-30B-A3B into the volume `irb05-exp02`, which Exp03 to Exp05 read), `screen`, `select coder30` and `select qwen9`, `probe all` and `probe noise`, `choose`, `arm`, `gate`, `retime-jobs`, `retime` and `pull`. The rule did not call for the frontier arm, so `sonnet` never ran.

```
python3 select_tasks.py screen    # the ranking, from results/screen.json (a copy is screen.json here)
python3 select_tasks.py final     # drops tasks whose wrapper fails a control -> selected_tasks.json
python3 analyze.py                # applies decision_rule.json and writes summary.json
python3 posthoc.py                # the post hoc counts -> posthoc.json
```

`select_tasks.py screen` reads `results/screen.json`; to rerun the ranking from this folder, copy `screen.json` there first. `select_tasks.py final` also reads the probe record `results/probe_a.json`, and `analyze.py` and `posthoc.py` read the per-candidate records in `results/`. Those are not in this repository.

## Pre-registration

`decision_rule.json` was hashed at 11:53 IST, before the screen (`logs/decision_rule_sha256_at_write.log`, SHA-256 starting 31ae88f2). The amendment, the task list and the run settings were hashed at 12:22, before the first main candidate (`logs/decision_rule_amendment_1_sha256.log`, `logs/run_config_sha256_before_main.log`). Every file in the freeze log matches, except the two named below.

## Changes from the code as run

- `ctl.py`: the Modal profile comes from `MODAL_PROFILE` instead of being written into the file, and `import os` was added for that.
- `exp02_modal.py`: `read_key_into_env()` requires `OPENROUTER_API_KEY` in the environment instead of reading it from the local keychain. This function was never called in this run.

`screen.json` and `screen_ranked.json` were copied from `results/` without change. The task files in `tasks/` are KernelBench's, unchanged (`tasks/SOURCE.txt`, `tasks/KERNELBENCH-LICENSE.txt`).
