"""Social sentiment from cached Threads posts.

Posts come from threads-scraper's output, pre-fetched into a local cache —
never scraped live during a run (anti-bot flakiness would wreck a demo).
Cache format: ``{cache_dir}/{symbol}.json`` = list of {"text": str, ...}.

Classification: one batched LLM call when a provider is available, falling
back to a bull/bear lexicon so the pipeline stays deterministic offline.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from stock_agent import llm
from stock_agent.graph.state import SentimentReport

POSITIVE = ("看多", "看漲", "買進", "加碼", "噴", "起飛", "創高", "強勢", "利多", "目標價上調")
NEGATIVE = ("看空", "看跌", "賣出", "出脫", "崩", "跳水", "套牢", "破底", "利空", "腰斬")


def load_cached_posts(symbol: str, cache_dir: Path | None = None) -> list[dict]:
    cache_dir = cache_dir or Path(os.environ.get("STOCK_AGENT_SENTIMENT_DIR", "data/sentiment"))
    path = cache_dir / f"{symbol}.json"
    if not path.exists():
        return []
    try:
        posts = json.loads(path.read_text(encoding="utf-8"))
        return posts if isinstance(posts, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _classify_lexicon(text: str) -> int:
    pos = sum(w in text for w in POSITIVE)
    neg = sum(w in text for w in NEGATIVE)
    return (pos > neg) - (neg > pos)


def _classify_llm(
    posts: list[dict], model_config: llm.ModelConfig | None = None
) -> tuple[list[int] | None, llm.GenerationResult | None]:
    """One batched call; returns per-post labels (1/0/-1) or None on any failure."""
    numbered = "\n".join(f"{i}. {p.get('text', '')[:200]}" for i, p in enumerate(posts))
    prompt = (
        "以下是台股相關社群貼文。逐則判斷情緒：1=看多、0=中性、-1=看空。"
        '只回傳 JSON 陣列（例：[1,0,-1]），長度必須等於貼文數，不要任何其他文字。\n\n'
        f"{numbered}"
    )
    generation = llm.generate_result(
        prompt, role="analyst", timeout=120, config=model_config
    )
    if generation is None or generation.content is None:
        return None, generation
    raw = generation.content
    match = re.search(r"\[[\d,\s\-]*\]", raw)
    if not match:
        return None, generation
    try:
        labels = json.loads(match.group())
    except json.JSONDecodeError:
        return None, generation
    if len(labels) != len(posts) or not all(v in (-1, 0, 1) for v in labels):
        return None, generation
    return labels, generation


def analyze_sentiment(
    symbol: str,
    posts: list[dict],
    use_llm: bool = True,
    model_config: llm.ModelConfig | None = None,
) -> SentimentReport:
    report, _ = analyze_sentiment_with_trace(
        symbol,
        posts,
        use_llm=use_llm,
        model_config=model_config,
    )
    return report


def analyze_sentiment_with_trace(
    symbol: str,
    posts: list[dict],
    use_llm: bool = True,
    model_config: llm.ModelConfig | None = None,
) -> tuple[SentimentReport, llm.GenerationResult | None]:
    if not posts:
        return (
            SentimentReport(
                symbol=symbol,
                n_posts=0,
                positive=0,
                negative=0,
                neutral=0,
                score=0.0,
                method="none",
            ),
            None,
        )
    labels, generation = (
        _classify_llm(posts, model_config) if use_llm else (None, None)
    )
    method = "llm" if labels is not None else "lexicon"
    if labels is None:
        labels = [_classify_lexicon(p.get("text", "")) for p in posts]
    pos, neg = labels.count(1), labels.count(-1)
    snippets = [
        p.get("text", "")[:80]
        for p, label in zip(posts, labels)
        if label != 0
    ][:3]
    return (
        SentimentReport(
            symbol=symbol,
            n_posts=len(posts),
            positive=pos,
            negative=neg,
            neutral=labels.count(0),
            score=round((pos - neg) / len(posts), 2),
            method=method,
            top_snippets=snippets,
            llm_provider=generation.provider if generation else None,
            llm_model=generation.model if generation else None,
        ),
        generation,
    )
