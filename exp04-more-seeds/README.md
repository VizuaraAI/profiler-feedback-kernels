# Exp04: ten seeds on the two tasks with room

Paper: Exp04. Internal folder: `exp04-more-seeds` (topic 05), run on 19 November 2026.

## What it asks

The same question as Exp03, with more power where Exp03's spread came from. Exp04 kept Exp03's code, seed kernels, prompts and models, and moved everything to HingeLoss and TripletMarginLoss with ten new sampling seeds (4 to 13) per model, task and condition: 120 trajectories of four turns, 480 candidates. G is the mean over seeds of the geometric mean over the two tasks of each trajectory's gain, and D = G(F2p) - G(F0) per model, with a 95% percentile bootstrap of 10,000 draws that resamples seeds within each condition and task.

The rule's outcome was SIZE_DEPENDENT: the 4B model NO_EFFECT_ABOVE_X, the 9B model EFFECT on a degenerate interval, the 30B model UNDECIDED. `RESULTS.md` is the public lab note.

## What it backs in the paper

| Paper | Numbers | File and key |
|-|-|-|
| Table I | G, SD over seeds, verified candidates, gain above 1.3 | `summary.json`, `per_model.*` (`G`, `G_sd`, `verdicts.verified`, `large`) |
| Table I | trajectories that reached a verified candidate | `posthoc.txt`, reproduced by `posthoc_check.py` |
| Table I | USD per trajectory, 0.020 to 0.023 (F0) and 0.026 to 0.028 (F2p) | `summary.json`, `cost.*.usd_per_traj` |
| Fig. 2 and Section III | D and its interval per model and pooled; large gains 12 of 60 against 6 of 60 (Fisher p = 0.20) | `summary.json`, `per_model.*.diff`, `ci95`, `pooled` |
| Section III | 37 of 240 against 16 of 240 verified (p = 0.003); 23 of 60 against 9 of 60 trajectories (p = 0.007); the 9B lower end with the 1.002 gain set to 1.0 | `posthoc.txt`; the first two also from `posthoc_check.py` |
| Section III | seed kernels at about 91% of DRAM peak, TripletMarginLoss at 0.1 FLOP per byte | `seeds.json` (hashed before the run) and `posthoc.txt` |
| Section III | best kernels against the time to read each input once | seed times in `posthoc.txt`, gains in `summary.json`, read-once times in Exp02's `screen_ranked.json` |
| Section III | profiling adds 3 to 6 H100 seconds per trajectory; F2p costs 1.15 to 1.4 times F0 | `summary.json`, `cost` |
| Section V | 8 of 120 trajectories re-run under the amendment | `AMENDMENT-1.md`, `rerun_list.json` |

## How to run

The setup is Exp03's. Set `MODAL_PROFILE`; the model weights come from the volumes `irb05-exp01` and `irb05-exp02`. `ctl.py` lists the steps in order: `hash-rule`, `spawn-probe`, `pull-probe`, `plan`, `freeze`, `spawn-arms` (with `guardloop arms` beside it), `pull`, then `python3 analyze.py retime-jobs`, `spawn-retime` and `pull` again. Then:

```
python3 analyze.py                    # applies decision_rule.json and writes summary.json
python3 make_candidate_outcomes.py    # one row per candidate -> candidate_outcomes.csv
python3 posthoc_check.py              # the correctness counts and Fisher tests of posthoc.txt
```

`analyze.py` and `make_candidate_outcomes.py` read the per-candidate records in `results/`, which are not in this repository. `candidate_outcomes.csv` is the table they give, so `posthoc_check.py` runs from this folder as it is. `ctl.py hash-rule` and `ctl.py freeze` refuse to run while `logs/` holds the hashes of our run.

## Pre-registration

`decision_rule.json` was hashed at 10:40 IST, before any GPU job (`logs/decision_rule_sha256_at_write.log`, SHA-256 starting caac0d4d). The seeds, `run_config.json` and the code were hashed at 10:45, before the first model call (`logs/frozen_sha256_before_main.log`). Eight of the 120 trajectories then crashed on a file-system race of our own making. `AMENDMENT-1.md` (SHA-256 starting d5096a13) re-ran them in full and changed `exp04_modal.py` and `ctl.py`; it was hashed at 11:01, before any gain was computed (`logs/amendment1_sha256.log`). The code as first frozen is kept in `logs/exp04_modal_as_frozen.py` and `logs/ctl_as_frozen.py`.

Against those logs, `exp04_modal.py` matches the amendment's hash and `logs/exp04_modal_as_frozen.py` matches the freeze. The two `ctl.py` files differ only by the edit below.

## What was added or changed for this repository

- `ctl.py` and `logs/ctl_as_frozen.py`: the Modal profile comes from `MODAL_PROFILE` instead of being written into the file.
- `posthoc.txt` was copied from `results/` without change. It was written after the verdict, and the script that wrote it was not kept.
- `make_candidate_outcomes.py`, `candidate_outcomes.csv` and `posthoc_check.py` were added on 24 December 2026. The check reproduces the three sections of `posthoc.txt` that the paper uses, line for line. They change no number.

The task files in `tasks/` are KernelBench's, unchanged (`tasks/SOURCE.txt`, `tasks/KERNELBENCH-LICENSE.txt`).
