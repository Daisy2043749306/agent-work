"""DeepSeek chat client with on-disk caching and cost accounting.

Every call is cached by a hash of (model, messages, temperature, max_tokens), so
re-running an analysis or resuming an interrupted sweep never re-bills the same
request. Token usage and the estimated CNY cost are accumulated per run and
appended to results/usage.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

API_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
CACHE_DIR = Path(os.environ.get("ARIS_CACHE_DIR", "results/cache"))
USAGE_LOG = Path(os.environ.get("ARIS_USAGE_LOG", "results/usage.jsonl"))

# CNY per 1M tokens, off-peak. Peak hours cost exactly 2x (DeepSeek pricing page).
PRICES = {
    "deepseek-flash": {"in_hit": 0.02, "in_miss": 1.00, "out": 4.00},
    "deepseek-v4-pro": {"in_hit": 0.15, "in_miss": 4.50, "out": 13.50},
}
PEAK_MULTIPLIER = 2.0
BEIJING = timezone(timedelta(hours=8))
_LOG_LOCK = threading.Lock()


def is_peak(now: Optional[datetime] = None) -> bool:
    """Peak = Beijing time Mon-Fri 09:00-12:00 and 14:00-18:00."""
    moment = (now or datetime.now(timezone.utc)).astimezone(BEIJING)
    if moment.weekday() >= 5:
        return False
    minutes = moment.hour * 60 + moment.minute
    return (9 * 60 <= minutes < 12 * 60) or (14 * 60 <= minutes < 18 * 60)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    calls: int = 0
    cost_cny: float = 0.0
    latency_s: float = 0.0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_tokens += other.cached_tokens
        self.calls += other.calls
        self.cost_cny += other.cost_cny
        self.latency_s += other.latency_s

    def as_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "calls": self.calls,
            "cost_cny": round(self.cost_cny, 6),
            "latency_s": round(self.latency_s, 3),
        }


def _price(model: str, usage: Dict[str, Any], peak: bool) -> float:
    table = PRICES.get(model, PRICES["deepseek-flash"])
    multiplier = PEAK_MULTIPLIER if peak else 1.0
    prompt = int(usage.get("prompt_tokens", 0))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    miss = max(prompt - cached, 0)
    completion = int(usage.get("completion_tokens", 0))
    cost = (
        cached / 1e6 * table["in_hit"]
        + miss / 1e6 * table["in_miss"]
        + completion / 1e6 * table["out"]
    )
    return cost * multiplier


def _cache_key(model: str, messages: List[Dict[str, str]], temperature: float, max_tokens: int,
               thinking: str, variant: str) -> str:
    blob = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature,
         "max_tokens": max_tokens, "thinking": thinking, "variant": variant},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / key[:2] / f"{key}.json"


def chat(
    messages: List[Dict[str, str]],
    model: str = "deepseek-flash",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    usage: Optional[Usage] = None,
    thinking: Optional[str] = None,
    variant: str = "",
) -> str:
    """One chat completion. Returns the assistant text; accumulates into `usage`.

    `thinking` is "enabled" or "disabled" (default from ARIS_THINKING, itself
    defaulting to "disabled"). Thinking mode is off by default so that the
    scaffold under test is the only source of reasoning structure — otherwise
    the model's own chain of thought silently consumes the token budget and
    truncates the answer.
    """
    if not API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")

    thinking = thinking or os.environ.get("ARIS_THINKING", "disabled")
    run_variant = os.environ.get("ARIS_RUN_VARIANT", "")
    key = _cache_key(model, messages, temperature, max_tokens, thinking, f"{run_variant}/{variant}")
    path = _cache_path(key)
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if usage is not None:
            usage.add(Usage(**record["usage_summary"]))
        return record["text"]

    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature,
         "max_tokens": max_tokens, "thinking": {"type": thinking}},
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST",
    )

    started = time.time()
    last_error = ""
    delay = 2.0
    body: Optional[Dict[str, Any]] = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                body = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            last_error = f"HTTP {exc.code}: {detail}"
            if exc.code in (400, 401, 402, 403):
                raise RuntimeError(last_error) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    if body is None:
        raise RuntimeError(f"DeepSeek request failed: {last_error}")

    elapsed = time.time() - started
    text = (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    raw_usage = body.get("usage") or {}
    peak = is_peak()
    summary = Usage(
        prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
        completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        cached_tokens=int((raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        calls=1,
        cost_cny=_price(model, raw_usage, peak),
        latency_s=elapsed,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"text": text, "usage_summary": summary.as_dict(), "raw_usage": raw_usage},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK, USAGE_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "model": model,
            "peak": peak,
            **summary.as_dict(),
        }, ensure_ascii=False) + "\n")
    if usage is not None:
        usage.add(summary)
    return text
