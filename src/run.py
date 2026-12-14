"""Experiment runner.

    python src/run.py --datasets hotpotqa,2wiki,gsm8k --scaffolds cot_full,react \
        --limit 150 --seeds 0,1,2 --model deepseek-flash --workers 12

Each (dataset, scaffold, seed) writes results/runs/<dataset>__<scaffold>__s<seed>.jsonl,
one line per item, and is resumable: items already present in the file are skipped,
so an interrupted sweep can be restarted without re-billing (llm.py also caches every
call on disk).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import data as data_module
import scaffolds as scaffold_module
from llm import Usage, is_peak
from metrics import score

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"


def _run_item(item: Dict[str, Any], dataset: str, scaffold: str, seed: int, model: str,
              temperature: float, params: Dict[str, Any]) -> Dict[str, Any]:
    usage = Usage()
    started = time.time()
    error = None
    kwargs = dict(params)
    kwargs.setdefault("temperature", temperature)
    try:
        result = scaffold_module.SCAFFOLDS[scaffold](item, usage, model, **kwargs)
        prediction = result["prediction"]
        calls = result["calls"]
        trace = result.get("trace", [])
    except Exception as exc:  # keep the sweep alive; record the failure
        prediction, calls, trace, error = "", 0, [], f"{type(exc).__name__}: {exc}"
    primary, secondary = score(dataset, prediction, item["answer"])
    return {
        "id": item["id"],
        "dataset": dataset,
        "scaffold": scaffold,
        "seed": seed,
        "model": model,
        "temperature": kwargs["temperature"],
        "params": params,
        "prediction": prediction,
        "gold": item["answer"],
        "primary": primary,
        "secondary": secondary,
        "calls": calls,
        "wall_s": round(time.time() - started, 2),
        "usage": usage.as_dict(),
        "trace": trace,
        "error": error,
    }


def run_cell(dataset: str, scaffold: str, seed: int, limit: int, model: str,
             temperature: float, params: Dict[str, Any], workers: int, suffix: str = "") -> Dict[str, Any]:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUNS_DIR / f"{dataset}__{scaffold}__s{seed}{suffix}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            # Only successful items count as done: a failed item (e.g. a transient
            # 402 while the account was out of credit) must be retried on re-run.
            if not record.get("error"):
                done.add(record["id"])

    items = [item for item in data_module.load(dataset, limit=limit, seed=0) if item["id"] not in done]
    totals = {"n": 0, "em": 0.0, "f1": 0.0, "cost": 0.0, "tokens": 0, "calls": 0, "errors": 0}
    if not items:
        return totals

    # At temperature > 0 the repeated runs of a seed sweep must be distinct
    # requests; otherwise the on-disk cache would replay seed 0 for every seed.
    os.environ["ARIS_RUN_VARIANT"] = f"seed{seed}" if temperature > 0 else ""

    write_lock = threading.Lock()
    with out_path.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_run_item, item, dataset, scaffold, seed, model, temperature, params)
                for item in items
            ]
            for future in as_completed(futures):
                record = future.result()
                with write_lock:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                usage = record["usage"]
                totals["n"] += 1
                totals["em"] += record["primary"]
                totals["f1"] += record["secondary"]
                totals["cost"] += usage["cost_cny"]
                totals["tokens"] += usage["prompt_tokens"] + usage["completion_tokens"]
                totals["calls"] += record["calls"]
                totals["errors"] += 1 if record["error"] else 0
    return totals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="hotpotqa,2wiki,gsm8k")
    parser.add_argument("--scaffolds", default=",".join(scaffold_module.SCAFFOLDS))
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--params", default="{}", help="JSON object of scaffold kwargs")
    parser.add_argument("--tag", default="", help="suffix for the output file name")
    args = parser.parse_args()

    params = json.loads(args.params)
    suffix = ""
    if params:
        digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]
        suffix = f"__{digest}"
    if args.tag:
        suffix += f"__{args.tag}"
    datasets = [d for d in args.datasets.split(",") if d]
    scaffold_names = [s for s in args.scaffolds.split(",") if s]
    seeds = [int(s) for s in args.seeds.split(",") if s]

    print(f"model={args.model} peak={is_peak()} workers={args.workers} "
          f"datasets={datasets} scaffolds={scaffold_names} seeds={seeds} params={params}")
    grand = {"n": 0, "cost": 0.0, "tokens": 0}
    for dataset in datasets:
        for scaffold in scaffold_names:
            for seed in seeds:
                temperature = params.get(
                    "temperature", 0.7 if scaffold == "self_consistency" else args.temperature
                )
                started = time.time()
                totals = run_cell(dataset, scaffold, seed, args.limit, args.model, temperature,
                                  params, args.workers, suffix)
                if totals["n"]:
                    print(f"  {dataset:9s} {scaffold:16s} seed={seed} n={totals['n']:4d} "
                          f"acc={totals['em'] / totals['n']:.3f} f1={totals['f1'] / totals['n']:.3f} "
                          f"cost=¥{totals['cost']:.3f} tokens={totals['tokens']} "
                          f"errors={totals['errors']} {time.time() - started:.0f}s", flush=True)
                grand["n"] += totals["n"]
                grand["cost"] += totals["cost"]
                grand["tokens"] += totals["tokens"]
    print(f"TOTAL new runs={grand['n']} cost=¥{grand['cost']:.3f} tokens={grand['tokens']}")


if __name__ == "__main__":
    main()
