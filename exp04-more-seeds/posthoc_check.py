"""Reproduce the correctness counts of posthoc.txt (paper Table I, 'Reached verified', and the two post hoc Fisher tests).

    python3 posthoc_check.py      -> prints the counts; compare with the matching sections of posthoc.txt

posthoc.txt was written on 19 Nov 2026, after the verdict, and the script that wrote it was not kept. This one was
written on 24 Dec 2026 from candidate_outcomes.csv. It covers the sections the paper uses: verified candidates by task,
trajectories with any verified candidate, and the two Fisher tests (the same two-sided exact test as analyze.py's
fisher_two_sided). The seed profiles in posthoc.txt are also in seeds.json, which was hashed before the run.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS, CONDS = ("q4", "q9", "c30"), ("F0", "F2_processed")


def fisher_two_sided(a, b, c, d):
    """2x2 table [[a, b], [c, d]]; two-sided exact p by summing tables no more likely than the observed one (as analyze.py)."""
    n1, n2, k = a + b, c + d, a + c

    def p(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n1 + n2, k)
    p0 = p(a)
    lo, hi = max(0, k - n2), min(k, n1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-9)))


def main():
    rows = list(csv.DictReader(open(HERE / "candidate_outcomes.csv")))
    ver = defaultdict(int)
    for r in rows:
        ver[(r["model"], r["cond"], r["task"], r["seed"])] += r["outcome"] == "verified"
    print("== verified by task")
    for m in MODELS:
        for c in CONDS:
            by = {t[9:]: sum(v for (mm, cc, tt, s), v in ver.items() if (mm, cc, tt) == (m, c, t))
                  for t in sorted({k[2] for k in ver}, key=lambda x: "Hinge" not in x)}
            print(m, c, by)
    print()
    print("== trajectories with any verified candidate")
    for m in MODELS:
        for c in CONDS:
            tr = [v for (mm, cc, t, s), v in ver.items() if (mm, cc) == (m, c)]
            print(f"{m} {c} {sum(v > 0 for v in tr)} of {len(tr)}")
    print()
    print("== post hoc Fisher tests (not pre-registered)")
    vc = {c: sum(r["outcome"] == "verified" for r in rows if r["cond"] == c) for c in CONDS}
    nc = {c: sum(r["cond"] == c for r in rows) for c in CONDS}
    p = fisher_two_sided(vc["F2_processed"], nc["F2_processed"] - vc["F2_processed"], vc["F0"], nc["F0"] - vc["F0"])
    print(f"verified candidates pooled F2p {vc['F2_processed']}/{nc['F2_processed']} vs F0 {vc['F0']}/{nc['F0']} p={p:.4f}")
    tc = {c: sum(v > 0 for (mm, cc, t, s), v in ver.items() if cc == c) for c in CONDS}
    tn = {c: sum(1 for (mm, cc, t, s) in ver if cc == c) for c in CONDS}
    p = fisher_two_sided(tc["F2_processed"], tn["F2_processed"] - tc["F2_processed"], tc["F0"], tn["F0"] - tc["F0"])
    print(f"trajectories reaching a verified candidate F2p {tc['F2_processed']}/{tn['F2_processed']} vs F0 {tc['F0']}/{tn['F0']} p={p:.4f}")


if __name__ == "__main__":
    main()
