# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transfer gaps and verdicts of the policy transfer study (see PROTOCOL.md)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from settings import TASKS

MARGIN = 0.05  # success rate
MIN_OWN_SUCCESS = 0.5
LABEL = {"reaf": "reaf", "myosuite": "MyoSuite", "myosuite_mj4": "MyoSuite, MuJoCo 4"}


def load(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean over the episodes of every policy, and the metadata of the training runs."""
    rows = []
    for path in sorted((root / "episodes").glob("*/*/*.csv")):
        simulator, seed, stage = path.stem.split("-")
        key = {"task": path.parts[-3], "evaluator": path.parts[-2]}
        key |= {"trained_in": simulator, "seed": int(seed), "stage": stage}
        rows.append(key | pd.read_csv(path).drop(columns="episode").mean().to_dict())
    runs = []
    for path in sorted((root / "policies").glob("*/*/meta.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        returns = meta.pop("gpu_returns")
        meta.pop("versions")
        runs.append(meta | {"gpu_return": float(np.mean(returns))})
    return pd.DataFrame(rows), pd.DataFrame(runs).rename(columns={"simulator": "trained_in"})


def interval(values: np.ndarray, level: float = 0.90) -> tuple[float, float]:
    """Confidence interval of the mean over seeds (t distribution)."""
    if len(values) < 2:
        return float("nan"), float("nan")
    half = stats.t.ppf(0.5 + level / 2, len(values) - 1) * stats.sem(values)
    return float(np.mean(values) - half), float(np.mean(values) + half)


def verdict(own: float, low: float, high: float) -> str:
    """Decision rule of the protocol for one task and direction."""
    if own < MIN_OWN_SUCCESS:
        return "not learned"
    if np.isnan(low):
        return "too few seeds"
    if low >= -MARGIN and high <= MARGIN:
        return "transfers"
    if high < -MARGIN or low > MARGIN:
        return "differs"
    return "inconclusive"


def transfer_table(scores: pd.DataFrame, own: str, other: str, trained_in: str) -> pd.DataFrame:
    """Success and return in two evaluators for the policies of one simulator."""
    final = scores[(scores.stage == "final") & (scores.trained_in == trained_in)]
    out = []
    for task in TASKS:
        cells = final[final.task == task].pivot(index="seed", columns="evaluator")
        if cells.empty:
            continue
        gap = (cells["success"][other] - cells["success"][own]).to_numpy()
        low, high = interval(gap)
        own_success = cells["success"][own].mean()
        own_return, other_return = cells["return"][own], cells["return"][other]
        out.append(
            {
                "task": task,
                "trained_in": trained_in,
                "from": own,
                "to": other,
                "seeds": len(gap),
                "success_from": own_success,
                "success_to": cells["success"][other].mean(),
                "gap": gap.mean(),
                "ci_low": low,
                "ci_high": high,
                "largest_seed_gap": gap[np.argmax(np.abs(gap))],
                "return_from": own_return.mean(),
                "return_to": other_return.mean(),
                "verdict": verdict(own_success, low, high),
            }
        )
    return pd.DataFrame(out)


def markdown(table: pd.DataFrame) -> str:
    """Table for the report."""
    lines = ["| Task | From | To | Success from | Success to | Gap [90 % CI] | Verdict |"]
    lines.append("|---|---|---|---:|---:|---:|---|")
    for r in table.to_dict("records"):
        gap = f"{r['gap']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
        success = f"{r['success_from']:.3f} | {r['success_to']:.3f}"
        names = f"{LABEL[r['from']]} | {LABEL[r['to']]}"
        lines.append(f"| `{r['task']}` | {names} | {success} | {gap} | {r['verdict']} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Output folder of run.py.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scores, runs = load(args.root)
    primary = pd.concat(
        [
            transfer_table(scores, "reaf", "myosuite", "reaf"),
            transfer_table(scores, "myosuite", "reaf", "myosuite"),
        ]
    )
    causes = pd.concat(
        transfer_table(scores, own, other, trained_in)
        for trained_in in ("reaf", "myosuite")
        for own, other in (("reaf", "myosuite_mj4"), ("myosuite_mj4", "myosuite"))
    )
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / "scores.csv", index=False)
    runs.to_csv(args.out / "runs.csv", index=False)
    pd.concat([primary, causes]).to_csv(args.out / "transfer.csv", index=False)
    index = ["task", "trained_in", "stage"]
    levels = scores.pivot_table(index=index, columns="evaluator", values=["success", "return"])
    gpu = runs.groupby(["task", "trained_in"])[["gpu_return", "train_seconds"]].mean()
    report = [
        "## Transfer between the packages (primary)",
        markdown(primary),
        "## Causes: environment code (reaf to MyoSuite, MuJoCo 4) and MuJoCo version",
        markdown(causes),
        "## Means per evaluator",
        "```\n" + levels.round(3).to_string() + "\n```",
        "## Return in the training simulator on the GPU, and training time",
        "```\n" + gpu.round(1).to_string() + "\n```",
    ]
    (args.out / "tables.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")
    print((args.out / "tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
