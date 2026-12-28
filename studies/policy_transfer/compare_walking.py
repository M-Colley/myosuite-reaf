# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failed walking policies per training simulator (see PROTOCOL_WALKING.md)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import boschloo_exact
from statsmodels.stats.proportion import confint_proportions_2indep

TASK = "myoLegWalk-v0"
SEEDS = range(6, 21)
MIN_SUCCESS = 0.5
ALPHA = 0.05


def compare(scores: pd.DataFrame, seeds: range = SEEDS) -> dict:
    """Primary test on the final policies in the MyoSuite evaluator."""
    final = scores[(scores.task == TASK) & (scores.stage == "final") & scores.seed.isin(seeds)]
    success = final[final.evaluator == "myosuite"].pivot(
        index="seed", columns="trained_in", values="success"
    )
    success = success.reindex(index=seeds, columns=["reaf", "myosuite"])
    if success.isna().any(axis=None):
        raise SystemExit("Not all policies are finished. The protocol allows no test yet.")
    n = len(success)
    reaf, myosuite = (int(k) for k in (success < MIN_SUCCESS).sum())
    p = boschloo_exact([[reaf, myosuite], [n - reaf, n - myosuite]]).pvalue
    low, high = confint_proportions_2indep(reaf, n, myosuite, n, method="newcomb")
    statement = "no difference shown"
    if p < ALPHA:
        worse = "myosuite-reaf" if reaf > myosuite else "MyoSuite"
        statement = f"walking training fails more often in {worse}"
    return {
        "policies_per_simulator": n,
        "failed_reaf": reaf,
        "failed_myosuite": myosuite,
        "difference": (reaf - myosuite) / n,
        "ci_low": low,
        "ci_high": high,
        "p": p,
        "statement": statement,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="scores.csv from analyse.py.")
    args = parser.parse_args()
    result = pd.Series(compare(pd.read_csv(args.scores)))
    result.to_json(args.scores.with_name("walking_test.json"), indent=2)
    print(result.to_string())


if __name__ == "__main__":
    main()
