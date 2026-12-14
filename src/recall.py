"""Retrieval diagnostics: how often does the deterministic search actually find
the gold evidence, and what does that do to accuracy?

The scaffolds that retrieve pay a large accuracy penalty, and the claim that the
penalty comes from retrieval rather than from reasoning needs a measurement, not
an inference. This script recomputes, offline and at no API cost, exactly the
search calls that `retrieve_cot` issues (same function, same query, same k), and
splits its accuracy by whether the gold supporting paragraphs were recovered.

    python src/recall.py      # writes results/recall.csv
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd

import data as data_module
from analyze import load_runs
from scaffolds import search

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
KS = [1, 2, 4]
LIMIT = 200


def _norm(title: str) -> str:
    return title.strip().lower()


def _gold_titles(item: Dict[str, Any]) -> Set[str]:
    return {_norm(title) for title in item["meta"].get("support_titles", []) if title}


def _hits_title(hit_titles: List[str], gold: str) -> bool:
    """Mirror `scaffolds.read`: exact title first, then substring containment."""
    for title in hit_titles:
        if _norm(title) == gold:
            return True
    return any(gold and gold in _norm(title) for title in hit_titles)


def main() -> None:
    runs = load_runs()
    rows: List[Dict[str, Any]] = []
    for dataset in ["hotpotqa", "2wiki"]:
        items = data_module.load(dataset, limit=LIMIT, seed=0)
        for k in KS:
            params = "{}" if k == 2 else json.dumps({"top_k": k}, sort_keys=True)
            cell = runs[(runs["dataset"] == dataset) & (runs["scaffold"] == "retrieve_cot")
                        & (runs["params"] == params) & (runs["temperature"] == 0.0)
                        & (runs["seed"] == 0) & (~runs["error"])]
            scored = {record_id: primary for record_id, primary
                      in zip(cell["id"], cell["primary"])}
            recall_sum = 0.0
            all_gold = 0
            found_correct = found_total = missing_correct = missing_total = 0
            n = 0
            for item in items:
                gold = _gold_titles(item)
                if not gold:
                    continue
                n += 1
                hits = [paragraph["title"] for paragraph in
                        search(item["question"], item["paragraphs"], k=k)]
                recovered = sum(1 for title in gold if _hits_title(hits, title))
                recall_sum += recovered / len(gold)
                complete = recovered == len(gold)
                all_gold += int(complete)
                primary = scored.get(item["id"])
                if primary is None:
                    continue
                if complete:
                    found_total += 1
                    found_correct += int(primary == 1.0)
                else:
                    missing_total += 1
                    missing_correct += int(primary == 1.0)
            rows.append({
                "dataset": dataset,
                "k": k,
                "n": n,
                "gold_recall": round(recall_sum / max(n, 1), 4),
                "all_gold_rate": round(all_gold / max(n, 1), 4),
                "em_all": round((found_correct + missing_correct) / max(found_total + missing_total, 1), 4),
                "em_gold_found": round(found_correct / max(found_total, 1), 4),
                "n_gold_found": found_total,
                "em_gold_missing": round(missing_correct / max(missing_total, 1), 4),
                "n_gold_missing": missing_total,
            })

    frame = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS_DIR / "recall.csv", index=False)
    pd.set_option("display.width", 200)
    print(frame.to_string(index=False))
    print(f"\nwrote {RESULTS_DIR / 'recall.csv'}")


if __name__ == "__main__":
    main()
