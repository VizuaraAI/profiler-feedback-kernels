# AMENDMENT-1 to Exp04's decision rule (rule SHA-256 caac0d4d)

Written 19 November 2026, about 11:05 IST, after the main run ended (10:59 IST) and before analyze.py, the re-timing or any gain was computed. What the author had seen of the main run at this point: the guard log, the cost ledger, each arm's meta.json (candidate counts and the error list below), and the file list and accepted flags of the eight trajectories named here (none of them had accepted a candidate except q4 F2-processed TripletMarginLoss seed 12 at turn 3). No speed-up, gain, G or label of any trajectory had been read.

## What happened

Eight of the 120 trajectories stopped early on `PermissionError: [Errno 1] Operation not permitted: '/vol/main'`, raised while a record was being written to the volume:

| Model | Condition | Task | Seed | Turns recorded |
|-|-|-|-|-|
| q4 | F0 | HingeLoss | 12 | 3 |
| q4 | F2-processed | TripletMarginLoss | 12 | 3 |
| q9 | F0 | TripletMarginLoss | 10 | 1 |
| q9 | F2-processed | HingeLoss | 10 | 2 |
| c30 | F0 | HingeLoss | 10 | 0 |
| c30 | F0 | HingeLoss | 9 | 1 |
| c30 | F0 | TripletMarginLoss | 4 | 1 |
| c30 | F0 | TripletMarginLoss | 8 | 2 |

The cause is an operational change of this run, not a budget stop and not anything a model wrote. Exp04 moved the vLLM server log off the volume so that the in-app watchdog's `vol.reload()` would succeed (in Exp03 it always failed). It then did succeed, 52 times with no failure, and a reload that coincides with a write in another thread makes that write fail. No watchdog or guard stop fired; the in-app spend seen was at most $4.65 against $8.00.

Under the rule as written, T_common, the last turn every trajectory completed, is 0, and the outcome would be BUDGET_CUT. That branch was written for budget stops, and reading the other 112 trajectories at turn 0 would discard the whole run for a file-system race.

## The change

1. The eight trajectories above are run again in full, from turn 1, with their original request seeds (10000 x seed + 100 x task index + turn), the same model servers, settings, prompts, harness and evaluation. Their partial records from the first run are kept, unused, under `results/main_crashed/`, and the re-run records replace them under `results/main/`. Nothing else is re-run. vLLM's batching means a repeated request seed does not give byte-identical text (seen in topic 31), so these are fresh draws from the same conditions; the crash did not depend on what the model wrote, so dropping the partial records does not select on outcome.
2. The code fix: every write to the volume and every reload now take the same lock inside a container (`write_atomic`, the profile blob write and the re-timing writes in `exp04_modal.py`), and `arm_remote` takes three optional settings (`only`, a list of trajectories; `stage`, the ledger stage, here "rerun"; `root_name`, here "main_rerun"). `ctl.py` gains `spawn-rerun` and `pull-rerun`. The frozen versions are kept as `logs/exp04_modal_as_frozen.py` and `logs/ctl_as_frozen.py`.
3. Budget: the re-run is about 32 candidates on three L40S servers, projected at about $0.8 (three server starts at about 200 s, plus the candidates at Exp04's measured rates). The in-app stop for the re-run counts the spend so far (the larger of the bill and the ledger) plus the re-run's own ledger against the same $8.00; the guard stays at $9.00 and the hard stop at $10.00.
4. If a re-run trajectory fails again for a reason outside the model's output, the rule's T_common reading applies as written, and RESULTS.md reports it.

Every threshold, label, definition, X, the bootstrap and the order of outcomes are unchanged.
