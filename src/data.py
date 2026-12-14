"""Dataset loaders producing one common item schema.

Every item is:
    {"id", "dataset", "question", "paragraphs": [{"title", "text"}], "answer", "meta"}

`paragraphs` is the retrieval corpus the agent may read. For HotpotQA
(distractor setting) and 2WikiMultihopQA this is the per-question paragraph
set shipped with the example, so no external retriever or corpus is needed and
the retrieval step stays deterministic. GSM8K has no corpus.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _gsm8k_answer(raw: str) -> str:
    return raw.split("####")[-1].strip().replace(",", "")


def load_gsm8k(limit: int | None = None, seed: int = 0) -> List[Dict[str, Any]]:
    df = pd.read_parquet(DATA_DIR / "gsm8k_test.parquet")
    items = []
    for index, row in df.iterrows():
        items.append({
            "id": f"gsm8k-{index}",
            "dataset": "gsm8k",
            "question": row["question"],
            "paragraphs": [],
            "answer": _gsm8k_answer(row["answer"]),
            "meta": {"rationale": row["answer"]},
        })
    return _sample(items, limit, seed)


def load_hotpotqa(limit: int | None = None, seed: int = 0) -> List[Dict[str, Any]]:
    df = pd.read_parquet(DATA_DIR / "hotpotqa_dev.parquet")
    items = []
    for _, row in df.iterrows():
        context = row["context"]
        titles = list(context["title"])
        sentences = list(context["sentences"])
        paragraphs = [
            {"title": title, "text": " ".join(str(s) for s in sents)}
            for title, sents in zip(titles, sentences)
        ]
        support = list(row["supporting_facts"]["title"])
        items.append({
            "id": f"hotpot-{row['id']}",
            "dataset": "hotpotqa",
            "question": row["question"],
            "paragraphs": paragraphs,
            "answer": row["answer"],
            "meta": {"type": row["type"], "level": row["level"], "support_titles": support},
        })
    return _sample(items, limit, seed)


def load_2wiki(limit: int | None = None, seed: int = 0) -> List[Dict[str, Any]]:
    df = pd.read_parquet(DATA_DIR / "2wiki_dev.parquet")
    items = []
    for _, row in df.iterrows():
        try:
            context = json.loads(row["context"])
        except (TypeError, json.JSONDecodeError):
            continue
        paragraphs = [
            {"title": entry[0], "text": " ".join(str(s) for s in entry[1])}
            for entry in context
            if isinstance(entry, (list, tuple)) and len(entry) >= 2
        ]
        facts = row["supporting_facts"]
        if isinstance(facts, str):
            try:
                facts = json.loads(facts)
            except json.JSONDecodeError:
                facts = []
        support = [entry[0] for entry in facts if isinstance(entry, (list, tuple)) and entry]
        items.append({
            "id": f"2wiki-{row['_id']}",
            "dataset": "2wiki",
            "question": row["question"],
            "paragraphs": paragraphs,
            "answer": row["answer"],
            "meta": {"type": row["type"], "support_titles": support},
        })
    return _sample(items, limit, seed)


LOADERS = {"gsm8k": load_gsm8k, "hotpotqa": load_hotpotqa, "2wiki": load_2wiki}


def load(dataset: str, limit: int | None = None, seed: int = 0) -> List[Dict[str, Any]]:
    return LOADERS[dataset](limit=limit, seed=seed)


def _sample(items: List[Dict[str, Any]], limit: int | None, seed: int) -> List[Dict[str, Any]]:
    if limit is None or limit >= len(items):
        return items
    rng = random.Random(seed)
    return rng.sample(items, limit)
