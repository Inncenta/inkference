#!/usr/bin/env python3
"""Compare two compare_golden.py reports position by position (e.g. fast engine vs reference engine):
mean/p95 |Δ our_logprob| and argmax agreement on the same teacher-forced positions.
    python3 tools/compare_reports.py reports/golden_report.json reports/golden_report_fast_m1.json
"""
import json
import statistics
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
cases_b = {c["name"]: c for c in b["cases"]}
deltas, agree = [], []
for case in a["cases"]:
    for pa, pb in zip(case["positions"], cases_b[case["name"]]["positions"]):
        deltas.append(abs(pa["our_logprob"] - pb["our_logprob"]))
        agree.append(pa["ours_argmax"] == pb["ours_argmax"])
deltas.sort()
print(f"positions {len(deltas)}: mean |dlogprob| {statistics.mean(deltas):.4f}, p95 {deltas[int(0.95 * (len(deltas) - 1))]:.4f}, "
      f"max {deltas[-1]:.4f}, argmax agreement {sum(agree) / len(agree):.3f}")
