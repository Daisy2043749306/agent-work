"""Answer scoring: SQuAD-style exact match / F1 for QA spans, numeric match for GSM8K."""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Tuple

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize(prediction) == normalize(gold))


def f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize(prediction).split()
    gold_tokens = normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _last_number(text: str) -> str:
    matches = _NUMBER.findall(text.replace(",", ""))
    return matches[-1].rstrip(".") if matches else ""


def numeric_match(prediction: str, gold: str) -> float:
    pred = _last_number(prediction)
    gold_number = _last_number(gold)
    if not pred or not gold_number:
        return 0.0
    try:
        return float(abs(float(pred) - float(gold_number)) < 1e-6)
    except ValueError:
        return 0.0


def score(dataset: str, prediction: str, gold: str) -> Tuple[float, float]:
    """Returns (primary, secondary): EM/numeric as primary, token F1 as secondary."""
    if dataset == "gsm8k":
        return numeric_match(prediction, gold), numeric_match(prediction, gold)
    return exact_match(prediction, gold), f1(prediction, gold)
