# Exp01: the feedback ladder from a blank file

Paper: Exp01. Internal folder: `exp01` (topic 05), run on 5 November 2026.

## What it asks

Does processed profiler feedback help a model write and tune a Triton kernel when it starts from a blank file? Qwen3.5-4B worked on ten KernelBench tasks for four turns under three conditions: F0 (timing and correctness), F2-raw (F0 plus raw Nsight Compute counters) and F2-processed (F0 plus a processed summary of six Nsight Compute sections). It ran three sampling seeds per condition, 360 candidates in all. Claude Sonnet 5.5 ran the same tasks with one seed under F0 and F2-processed.

The rule's outcome was PIVOT. The 4B model verified 3 of 360 candidates, so the run measured whether it can write Triton at all, not whether feedback helps it tune. `RESULTS.md` is the full lab note.

## What it backs in the paper

| Paper | Numbers | File and key |
|-|-|-|
| Section II, Setup | wrapper 0.977x to 1.012x, reference twice 0.500x to 0.534x, zeros accepted by KernelBench's check on two tasks, rejected by ours on all ten | `summary.json`, `controls_detail` |
| Section III, first paragraph | 3 of 360 verified, 9 of 240 profiled candidates with counters, Sonnet G 1.758 and 1.745, Sonnet correct on all ten tasks | `summary.json`, `table` and `numbers.sonnet`; error types in `posthoc.json` |

No table or figure in the paper comes from this run. `figure_speedup_vs_cost.png` is the lab note's figure.

## How to run

Everything runs on Modal: an L40S serves the model under vLLM 0.32.0, and an H100 checks and times every candidate in its own process with the network blocked. You need Python 3.11 with the Modal client. Set `MODAL_PROFILE` to your Modal profile. Set `OPENROUTER_API_KEY` for the Sonnet arm only; that arm runs from your machine, and Modal never sees the key.

`ctl.py` lists the steps in the order we ran them: `download` (the pinned Qwen3.5-4B checkpoint into the Modal volume `irb05-exp01`), `probe all` and `probe noise` (the controls and the timing-noise test), `arm4b`, `sonnet`, `retime-jobs`, `retime` and `pull`. Then:

```
python3 analyze.py        # applies decision_rule.json and writes summary.json
python3 posthoc.py        # the post hoc counts, written after the verdict -> posthoc.json
python3 make_figure.py    # figure_speedup_vs_cost.png
```

`analyze.py` and `posthoc.py` read the per-candidate records in `results/`, which `ctl.py pull` copies from the volume. Those records hold every prompt, reply, kernel and verdict, and they are not in this repository. `ctl.py hash` and `ctl.py freeze` refuse to run while `logs/` holds the hashes of our run.

## Pre-registration

`decision_rule.json` was hashed at 10:16 IST, before any smoke test (`logs/decision_rule_sha256_at_write.log`, SHA-256 starting 0e5b1e4f). `decision_rule_amendment_1.json` and `run_config.json` were hashed before the first main candidate (`logs/decision_rule_amendment_1_sha256.log`, `logs/run_config_sha256_before_main.log`). `analyze.py` refuses to give a verdict if the rule's hash differs.

The first log also records the code at the time the rule was written. Amendment 1 changed the code before the freeze, so those code hashes differ from these files by design. The freeze log is the one that counts. Every file it lists matches, except the two named below.

## Changes from the code as run

- `ctl.py`: the Modal profile comes from `MODAL_PROFILE` instead of being written into the file, and `import os` was added for that. As the lab note says, `ctl.py` had also changed once after the freeze, to pass the confirmation flag when stopping an app.
- `exp01_modal.py`: `read_key_into_env()` now requires `OPENROUTER_API_KEY` in the environment. As run, it read the key from the local keychain into the calling process. One docstring line about the profile changed too.

Nothing else differs. The task files in `tasks/` are KernelBench's, unchanged (`tasks/SOURCE.txt`, `tasks/KERNELBENCH-LICENSE.txt`).
