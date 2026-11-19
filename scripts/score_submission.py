"""Score a submission.csv against a solution.csv with the unmodified official metric.

Usage: python scripts/score_submission.py <solution.csv> <submission.csv>
"""

import sys

import pandas as pd

from casmi import official_metric

if __name__ == "__main__":
    sol, sub = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
    if set(sol["molecule_id"]) != set(sub["molecule_id"]):
        raise SystemExit("submission and solution molecule ids differ")
    print(f"official MRR@25: {official_metric.score(sol, sub, 'molecule_id'):.4f} ({len(sol)} molecules)")
