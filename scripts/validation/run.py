# Copyright 2026 Mark Colley. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare every registered environment with MyoSuite (see docs/VALIDATION_PROTOCOL.md).

    python scripts/validation/run.py --reference-python ENV/bin/python --out results

The reference interpreter holds MyoSuite with the MuJoCo and myo-sim versions of this
package (docs/VALIDATION.md has the install commands). Two more interpreters are
optional and separate the effects of the myo-sim and MuJoCo versions. Writes
``results.md``, ``results.csv`` and ``details.json``. Exits 1 if the verdict of an
environment is ``fail``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

WORKER = Path(__file__).with_name("worker.py").resolve()
TOLERANCE, ALPHA = 1e-5, 0.01
ROUNDING = 5e-7  # largest control difference that counts as float32 rounding
CHECKS = ("observation", "state", "reward", "flags", "divergence", "resets")
VERDICTS = ("pass", "rounding", "fail")
FLAGS = ("terminated", "truncated", "solved")


def excess(actual, reference) -> float:
    """Largest error divided by its tolerance; at most 1 passes."""
    actual, reference = np.asarray(actual, float), np.asarray(reference, float)
    if actual.shape != reference.shape:
        return float("inf")
    if not actual.size:
        return 0.0
    ratio = np.abs(actual - reference) / (TOLERANCE * (1.0 + np.abs(reference)))
    return float(np.max(np.nan_to_num(ratio, nan=np.inf)))


def compare_step(actual: dict, reference: dict, weights: dict[str, float]) -> dict[str, float]:
    """Error of one step per quantity, in units of the tolerance."""
    terms, expected = actual["terms"], reference["terms"]
    out = {f"reward.{k}": excess(terms[k], expected[k]) for k in weights if k in terms}
    out |= {f"reward.missing.{k}": np.inf for k, w in weights.items() if w and k not in terms}
    allowed = sum(abs(w) * TOLERANCE * (1 + abs(expected[k])) for k, w in weights.items())
    out["reward.total"] = abs(actual["reward"] - reference["reward"]) / allowed
    out["observation"] = excess(actual["obs"], reference["obs"])
    for key in ("qpos", "act"):
        out[f"state.{key}"] = excess(actual["post"][key], reference["post"][key])
    out["state.ctrl"] = excess(actual["ctrl"], reference["ctrl"])
    out["state.fatigue"] = excess(actual["fatigue"], reference["fatigue"])
    return out | {f"flags.{k}": 0.0 if actual[k] == reference[k] else np.inf for k in FLAGS}


def compare_steps(actual: dict, reference: dict, episodes: dict) -> dict[str, float]:
    """Largest error of every quantity over all replayed steps."""
    worst: dict[str, float] = {}
    for ep, a_ep, r_ep in zip(
        episodes["episodes"], actual["episodes"], reference["episodes"], strict=True
    ):
        if ep["kind"] == "diverge":
            step = a_ep["steps"][0]
            ok = step["terminated"] and step["reward"] <= 0
            worst["divergence"] = 0.0 if ok else float("inf")
            continue
        errors = [{"observation.reset": excess(a_ep["reset_obs"], r_ep["reset_obs"])}]
        errors += [
            compare_step(a, r, episodes["weights"])
            for a, r in zip(a_ep["steps"], r_ep["steps"], strict=True)
        ]
        for error in errors:
            for key, value in error.items():
                worst[key] = max(worst.get(key, 0.0), float(value))
    return worst


def only_rounding(actual: dict, reference: dict, same_controls: dict, episodes: dict) -> bool:
    """Whether MyoSuite reproduces ``actual`` once it gets the same, float32-rounded controls."""
    if max(compare_resets(actual["resets"], reference["resets"]).values()) > 1:
        return False
    for ep, a_ep, r_ep in zip(
        episodes["episodes"], actual["episodes"], reference["episodes"], strict=True
    ):
        if ep["kind"] == "diverge":  # only its termination and reward are defined
            continue
        for a, r in zip(a_ep["steps"], r_ep["steps"], strict=True):
            if np.abs(a["ctrl"] - r["ctrl"]).max() > ROUNDING:
                return False
    return max(compare_steps(actual, same_controls, episodes).values()) <= 1


def compare_resets(actual: dict, reference: dict) -> dict[str, float]:
    """Constant components: error over tolerance. Random ones: 1 / corrected p over alpha."""
    out, random_a, random_r = {}, [], []
    for key, ref in reference.items():
        act = actual[key]
        if act.shape != ref.shape:
            out[f"resets.{key}"] = float("inf")
            continue
        constant = np.ptp(ref, axis=0) == 0
        out[f"resets.{key}"] = excess(act[:, constant], ref[:, constant])
        random_a.append(act[:, ~constant])
        random_r.append(ref[:, ~constant])
    if not random_a:
        return out
    a, r = np.hstack(random_a), np.hstack(random_r)
    if a.shape[1]:
        _, unique = np.unique(np.round(r, 6), axis=1, return_index=True)
        a, r = a[:, np.sort(unique)], r[:, np.sort(unique)]
        k = a.shape[1]
        pairs = np.triu_indices(k, 1)
        tests = k + pairs[0].size
        p = min(stats.ks_2samp(a[:, i], r[:, i], method="asymp").pvalue for i in range(k))
        out["resets.distribution"] = ALPHA / max(p * tests, 1e-300)
        if k > 1:
            with np.errstate(invalid="ignore", divide="ignore"):
                z = [
                    np.arctanh(np.clip(np.corrcoef(x.T)[pairs], -1 + 1e-9, 1 - 1e-9))
                    for x in (a, r)
                ]
            score = np.abs(z[0] - z[1]) / np.sqrt(2 / (len(a) - 3))
            score = np.nan_to_num(score, nan=np.inf)
            out["resets.correlation"] = ALPHA / max(2 * stats.norm.sf(score.max()) * tests, 1e-300)
    return out


def differing_constants(actual: dict, reference: dict) -> dict[str, float]:
    """Model constants that differ, with the largest absolute difference."""
    out = {}
    for key in sorted(set(actual) & set(reference)):
        a, r = np.asarray(actual[key], float), np.asarray(reference[key], float)
        if a.shape != r.shape:
            out[key] = float("inf")
        elif not np.allclose(a, r, rtol=1e-6, atol=1e-9, equal_nan=True):
            out[key] = float(np.max(np.abs(a - r)))
    return out


def compare(actual: dict, reference: dict, episodes: dict) -> dict:
    """All checks of one environment, as errors in units of the tolerance."""
    worst = compare_steps(actual, reference, episodes)
    worst |= compare_resets(actual["resets"], reference["resets"])
    if "resets_random_fatigue" in reference:
        random = compare_resets(actual["resets_random_fatigue"], reference["resets_random_fatigue"])
        worst |= {k.replace("resets.", "resets.random_fatigue."): v for k, v in random.items()}
    free_a, free_r = actual["free_qpos"], reference["free_qpos"]
    free = np.abs(free_a - free_r).max(axis=1) if free_a.shape == free_r.shape else [np.inf]
    return {
        "worst": worst,
        "checks": {c: max(v for k, v in worst.items() if k.split(".")[0] == c) for c in CHECKS},
        "free_running_qpos_error": {
            "step_20": float(np.max(free[:20])),
            "all_steps": float(np.max(free)),
            "steps": len(free),
        },
        "constants": differing_constants(actual["constants"], reference["constants"]),
    }


def coverage(reference: dict, episodes: dict) -> dict[str, int]:
    """Steps in which the reference terminated, was truncated or was solved."""
    steps = [
        s
        for ep, r in zip(episodes["episodes"], reference["episodes"], strict=True)
        if ep["kind"] != "diverge"
        for s in r["steps"]
    ]
    return {"steps": len(steps)} | {k: sum(bool(s[k]) for s in steps) for k in FLAGS}


def run_side(python: Path, side: str, name: str, env_ids: list[str], args) -> None:
    """Run one setup in parallel processes."""
    common = [str(python), str(WORKER), "--side", side, "--resets", str(args.resets)]
    common += ["--reference", str(args.out / "episodes"), "--out", str(args.out / name)]
    if name == "reference":
        common.append("--generate")
    if name == "same_controls":
        common += ["--controls", str(args.out / "reaf")]

    def run(chunk: list[str]) -> None:
        cwd = args.out / name
        cwd.mkdir(parents=True, exist_ok=True)  # MuJoCo writes its warnings to the cwd
        proc = subprocess.run([*common, *chunk], capture_output=True, text=True, cwd=cwd)
        if proc.returncode:
            raise RuntimeError(f"{name} failed for {chunk}:\n{proc.stderr[-3000:]}")

    chunks = [env_ids[i :: args.jobs] for i in range(args.jobs)]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, filter(None, chunks)))


def versions(python: Path) -> dict[str, str]:
    """Package versions of an interpreter, and the MyoSuite commit if known."""
    code = (
        "import json, importlib.metadata as m\nout = {}\n"
        "for n in ('mujoco', 'myo-sim', 'myosuite', 'reaf-sim', 'torch', 'numpy'):\n"
        "    try:\n        d = m.distribution(n); out[n] = d.version\n"
        "        u = json.loads(d.read_text('direct_url.json') or '{}')\n"
        "        if 'vcs_info' in u: out[n] += ' ' + u['vcs_info']['commit_id'][:8]\n"
        "    except m.PackageNotFoundError: pass\nprint(json.dumps(out))"
    )
    done = subprocess.run([str(python), "-c", code], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def fmt(value: float) -> str:
    return "0" if value == 0 else "differs" if np.isinf(value) else f"{value:.2g}"


def report(results: dict, info: dict) -> str:
    """Markdown report with one row per environment."""
    count = {v: sum(r["verdict"] == v for r in results.values()) for v in VERDICTS}
    lines = [
        f"{count['pass']} of {len(results)} environments pass, {count['rounding']} exceed the "
        f"tolerance through float32 rounding of the controls, {count['fail']} fail.",
        "",
    ]
    lines += [f"- `{k}`: " + ", ".join(f"{n} {v}" for n, v in i.items()) for k, i in info.items()]
    lines += ["", "Largest error in units of the tolerance (at most 1 passes).", ""]
    head = ["Environment", "Verdict", *CHECKS, "terminated / solved steps"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for env_id, r in results.items():
        c = r["coverage"]
        seen = " / ".join(str(c[k]) or "0" for k in ("terminated", "solved"))
        cells = [fmt(r["comparisons"]["porting"]["checks"][k]) for k in CHECKS]
        verdict = r["verdict"] if r["verdict"] == "pass" else f"**{r['verdict']}**"
        lines.append("| " + " | ".join([f"`{env_id}`", verdict, *cells, seen]) + " |")
    names = [n for n in next(iter(results.values()))["comparisons"] if n != "porting"]
    for name in names:
        lines += ["", f"### Effect of the version: {name}", ""]
        lines += ["| Environment | " + " | ".join(CHECKS) + " | qpos error, step 20 |"]
        lines += ["|" + "---|" * (len(CHECKS) + 2)]
        for env_id, r in results.items():
            c = r["comparisons"][name]
            cells = [fmt(c["checks"][k]) for k in CHECKS]
            free = f"{c['free_running_qpos_error']['step_20']:.1e}"
            lines.append("| " + " | ".join([f"`{env_id}`", *cells, free]) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference-python", type=Path, required=True)
    parser.add_argument("--assets-python", type=Path, help="As above, with MyoSuite's myo-sim.")
    parser.add_argument("--native-python", type=Path, help="Unmodified MyoSuite installation.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--resets", type=int, default=1000)
    parser.add_argument("--compare-only", action="store_true", help="Reuse the runs in --out.")
    parser.add_argument("--envs", nargs="*", help="Default: all registered environments.")
    args = parser.parse_args()
    args.out = args.out.resolve()

    from myosuite_reaf.tasks.registry import list_envs

    env_ids = args.envs or list(list_envs())
    # Not resolved: a resolved virtual environment interpreter loses its packages.
    setups = {
        "reference": (args.reference_python.absolute(), "myosuite"),
        "reaf": (Path(sys.executable), "reaf"),
        "ms_assets": (args.assets_python and args.assets_python.absolute(), "myosuite"),
        "ms_native": (args.native_python and args.native_python.absolute(), "myosuite"),
    }
    setups = {k: v for k, v in setups.items() if v[0]}
    for name, (python, side) in ({} if args.compare_only else setups).items():
        print(f"running {name}", flush=True)
        run_side(python, side, name, env_ids, args)

    info = {name: versions(python) for name, (python, _) in setups.items()}
    pairs = {"porting": ("reaf", "reference"), "myo-sim": ("ms_assets", "reference")}
    pairs["MuJoCo"] = ("ms_native", "ms_assets")
    # Since MyoSuite 3.2.0, both setups use the same myo-sim, so only MuJoCo differs.
    same_assets = info.get("ms_native", {}).get("myo-sim") == info["reference"].get("myo-sim")
    pairs["MuJoCo" if same_assets else "myo-sim and MuJoCo"] = ("ms_native", "reference")
    results = {}
    for env_id in env_ids:
        data = {n: pickle.loads((args.out / n / f"{env_id}.pkl").read_bytes()) for n in setups}
        episodes = pickle.loads((args.out / "episodes" / f"{env_id}.pkl").read_bytes())
        comparisons = {
            name: compare(data[a], data[b], episodes)
            for name, (a, b) in pairs.items()
            if a in data and b in data
        }
        verdict = "pass"
        if max(comparisons["porting"]["checks"].values()) > 1:
            run_side(setups["reference"][0], "myosuite", "same_controls", [env_id], args)
            same = pickle.loads((args.out / "same_controls" / f"{env_id}.pkl").read_bytes())
            rounding = only_rounding(data["reaf"], data["reference"], same, episodes)
            verdict = "rounding" if rounding else "fail"
        results[env_id] = {
            "verdict": verdict,
            "coverage": coverage(data["reference"], episodes),
            "comparisons": comparisons,
        }
    (args.out / "details.json").write_text(json.dumps({"setups": info, "results": results}))
    text = report(results, info)
    (args.out / "results.md").write_text(text, encoding="utf-8")
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["environment", "comparison", "quantity", "error_over_tolerance"])
        for env_id, r in results.items():
            for name, c in r["comparisons"].items():
                writer.writerows([env_id, name, k, v] for k, v in sorted(c["worst"].items()))
    print(text)
    return int(any(r["verdict"] == "fail" for r in results.values()))


if __name__ == "__main__":
    sys.exit(main())
