# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Train and evaluate all policies of the study. Finished parts are skipped on a new start."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from settings import EPISODES, EVALUATORS, NUM_ENVS, SEEDS, SIMULATORS, TASKS

HERE = Path(__file__).resolve().parent
STAGES = ("untrained", "final")


def call(python: str, script: str, args: list, log: Path) -> bool:
    """Run a script of this folder in another environment and keep its output."""
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [python, str(HERE / script), *map(str, args)]
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
    if code:
        print(f"FAILED ({code}): {log}", flush=True)
    return code == 0


def train_all(args) -> bool:
    """Train seed by seed, so that an interrupted study stays balanced."""
    ok = True
    for seed in args.seeds:
        for task in args.tasks:
            for simulator in SIMULATORS:
                name = f"{simulator}-{seed}"
                out = args.out / "policies" / task / name
                if (out / "meta.json").exists():
                    continue
                options = ["--simulator", simulator, "--task", task, "--seed", seed, "--out", out]
                options += ["--num-envs", args.num_envs, "--device", args.device]
                if args.iterations:
                    options += ["--iterations", args.iterations]
                start = time.time()
                log = args.out / "logs" / f"train-{task}-{name}.log"
                ok &= call(args.python[simulator], "train.py", options, log)
                print(f"{task} {name}: {time.time() - start:.0f} s", flush=True)
    return ok


def evaluate_all(args) -> bool:
    """Run every finished policy in every evaluator, one process per policy."""
    jobs = []
    for task in args.tasks:
        starts = args.out / "starts" / f"{task}.pkl"
        if not starts.exists():
            options = ["--evaluator", "myosuite", "--task", task, "--starts", starts]
            options += ["--make-starts", args.episodes]
            log = args.out / "logs" / f"starts-{task}.log"
            if not call(args.python["myosuite"], "evaluate.py", options, log):
                return False
        for run in sorted((args.out / "policies" / task).glob("*/meta.json")):
            for evaluator in EVALUATORS:
                pairs = []
                for stage in STAGES:
                    name = f"{run.parent.name}-{stage}.csv"
                    out = args.out / "episodes" / task / evaluator / name
                    if not out.exists():
                        pairs += [run.parent / f"{stage}.pt", out]
                if not pairs:
                    continue
                options = ["--evaluator", evaluator, "--task", task, "--starts", starts]
                options += ["--pairs", *pairs]
                log = args.out / "logs" / f"evaluate-{task}-{evaluator}-{run.parent.name}.log"
                jobs.append((args.python[evaluator], "evaluate.py", options, log))
    with ThreadPoolExecutor(args.workers) as pool:
        return all(list(pool.map(lambda job: call(*job), jobs)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reaf-python", required=True)
    parser.add_argument("--myosuite-python", required=True)
    parser.add_argument("--myosuite-mj4-python", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=4, help="Evaluation processes.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, help="Only for tests and time estimates.")
    parser.add_argument("--num-envs", type=int, default=NUM_ENVS)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.python = {
        "reaf": args.reaf_python,
        "myosuite": args.myosuite_python,
        "myosuite_mj4": args.myosuite_mj4_python,
    }
    ok = True
    if args.stage != "evaluate":
        ok &= train_all(args)
    if args.stage != "train":
        ok &= evaluate_all(args)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
