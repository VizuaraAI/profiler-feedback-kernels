"""One row per candidate of the main run (480 rows): model, condition, task, sampling seed, turn and outcome.

    python3 make_candidate_outcomes.py [experiment folder]     -> candidate_outcomes.csv

Reads the per-turn records in results/main/<model>/traj/<condition>/<task>/seed<s>/turn<t>.json, the same records and the
same loop as analyze.py's trajectories(). Those records hold every prompt, reply and kernel and are not in this repository;
the table they give is candidate_outcomes.csv. The outcome is the evaluator's verdict, or no_code_length when the reply
held no code block and stopped at the token limit, or no_code_other when it held no code block for another reason.
Added on 24 Dec 2026 to publish the counts behind posthoc.txt; it does not change any number. The eight
trajectories re-run under AMENDMENT-1 are read from results/main, where the amendment's merge put them.
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent


def main():
    cfg = json.loads((HERE / "run_config.json").read_text())
    rows = []
    for m in cfg["models"]:
        for cond in cfg["conds"]:
            for task in cfg["tasks"]:
                for s in cfg["seeds"]:
                    d = HERE / "results" / "main" / m / "traj" / cond / task / f"seed{s}"
                    for t in range(1, cfg["turns"] + 1):
                        p = d / f"turn{t}.json"
                        if not p.exists():
                            break
                        r = json.loads(p.read_text())
                        if not r.get("code"):
                            outcome = "no_code_length" if r.get("finish_reason") == "length" else "no_code_other"
                        else:
                            outcome = (r.get("eval") or {}).get("verdict") or "no_verdict"
                        rows.append(dict(model=m, cond=cond, task=task, seed=s, turn=t, outcome=outcome,
                                         accepted=int(bool(r.get("accepted"))), finish_reason=r.get("finish_reason") or "",
                                         completion_tokens=r.get("completion_tokens") or 0))
    out = Path(__file__).resolve().parent / "candidate_outcomes.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out.name}")


if __name__ == "__main__":
    main()
