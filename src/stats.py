"""Paired significance tests between scaffolds.

Compares every scaffold against a baseline (default: cot_full) on the *same*
items, so the comparison is paired and item difficulty cancels out. Reports the
mean accuracy difference, a bootstrap 95% CI over items, and a two-sided
bootstrap p-value.

    python src/stats.py                       # main configuration, baseline cot_full
    python src/stats.py --params '{"max_steps":2}' --scaffolds react --baseline react
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from analyze import load_runs

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def paired_bootstrap(a: np.ndarray, b: np.ndarray, samples: int = 10000,
                     seed: int = 0) -> Dict[str, float]:
    """a, b are aligned per-item scores. Returns mean diff (a-b), CI, p-value."""
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    indexes = rng.integers(0, n, size=(samples, n))
    means = diff[indexes].mean(axis=1)
    observed = float(diff.mean())
    p_value = float(2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {
        "n": n,
        "mean_diff": observed,
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "p_value": min(p_value, 1.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="cot_full")
    parser.add_argument("--scaffolds", default="")
    parser.add_argument("--params", default="{}")
    parser.add_argument("--datasets", default="hotpotqa,2wiki,gsm8k")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="significance.csv")
    args = parser.parse_args()

    frame = load_runs()
    frame = frame[(~frame["error"]) & (frame["seed"] == args.seed)
                  & (frame["params"] == args.params)]
    datasets = [d for d in args.datasets.split(",") if d]
    rows: List[Dict[str, object]] = []

    for dataset in datasets:
        subset = frame[frame["dataset"] == dataset]
        if subset.empty:
            continue
        pivot = subset.pivot_table(index="id", columns="scaffold", values="primary", aggfunc="mean")
        if args.baseline not in pivot.columns:
            continue
        baseline = pivot[args.baseline]
        names = [s for s in args.scaffolds.split(",") if s] or [
            c for c in pivot.columns if c != args.baseline
        ]
        for scaffold in names:
            if scaffold not in pivot.columns:
                continue
            paired = pivot[[scaffold, args.baseline]].dropna()
            result = paired_bootstrap(paired[scaffold].to_numpy(), paired[args.baseline].to_numpy())
            rows.append({
                "dataset": dataset,
                "scaffold": scaffold,
                "baseline": args.baseline,
                "accuracy": float(paired[scaffold].mean()),
                "baseline_accuracy": float(paired[args.baseline].mean()),
                **result,
            })

    table = pd.DataFrame(rows)
    if table.empty:
        print("no comparable cells")
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / args.out, index=False)
    pd.set_option("display.width", 220)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {RESULTS_DIR / args.out}")


if __name__ == "__main__":
    main()
