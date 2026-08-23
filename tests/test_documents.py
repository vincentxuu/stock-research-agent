"""M5.2 document search, RAG boundaries and verifiable citations."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from stock_agent.documents import (
    UntrustedTextError,
    build_evidence,
    build_research_document,
    verify_evidence,
)
from stock_agent.tools.search import (
    DocumentPolicyError,
    InMemoryFetchAdapter,
    InMemorySearchAdapter,
    PolicyConfig,
    SearchCandidate,
    enforce_url_policy,
    quarantine,
    research_documents,
)

RETRIEVED = datetime(2026, 1, 1, tzinfo=UTC)
PUBLISHED = datetime(2025, 12, 31, tzinfo=UTC)


def _page(url: str = "https://news.example.com/tsmc", text: str = "台積電法說會內容", **kwargs):
    return build_research_document(
        url=url,
        title="法說會報導",
        publisher="Example News",
        published_at=PUBLISHED,
        retrieved_at=RETRIEVED,
        source_type="news",
        text=text,
        **kwargs,
    )


# --- derived ids -----------------------------------------------------------


def test_document_id_is_deterministic_and_content_hash_tracks_text():
    first = _page()
    second = _page()
    assert first.document_id == second.document_id
    assert len(first.document_id) == 64

    changed = _page(text="台積電法說會內容（更新）")
    assert changed.content_hash != first.content_hash
    assert changed.document_id != first.document_id


def test_document_requires_http_url_and_tz_aware_retrieval():
    with pytest.raises(ValidationError, match="http"):
        _page(url="ftp://news.example.com/tsmc")
    with pytest.raises(ValidationError, match="timezone-aware"):
        build_research_document(
            url="https://news.example.com/tsmc",
            retrieved_at=datetime(2026, 1, 1),  # noqa: DTZ001 - intentionally naive
            text="x",
        )


def test_fetch_status_consistency_rules():
    with pytest.raises(ValidationError, match="requires fetch_error"):
        _page(fetch_status="failed")
    with pytest.raises(ValidationError, match="non-ok"):
        _page(fetch_error="boom")


def test_build_evidence_cuts_verbatim_quote_and_rejects_empty_span():
    doc = _page(text="台積電第三季營收創新高。")
    evidence = build_evidence(doc, (0, 9))
    assert evidence.quote == doc.text[0:9]
    assert evidence.document_id == doc.document_id

    with pytest.raises(UntrustedTextError):
        build_evidence(doc, (50, 60))


def test_verify_evidence_detects_span_tamper():
    doc = _page(text="台積電第三季營收創新高。")
    evidence = build_evidence(doc, (0, 9))
    assert not verify_evidence(evidence, _page(text="被改過的文件內容。"))


# --- URL policy ------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/secret",
        "http://10.0.0.1/internal",
        "https://192.168.1.1/router",
        "http://169.254.1.1/metadata",
        "http://[::1]/local",
        "http://localhost:8080/dev",
        "ftp://example.com/file",
    ],
)
def test_enforce_url_policy_blocks_private_and_non_http(url: str):
    with pytest.raises(DocumentPolicyError):
        enforce_url_policy(url, PolicyConfig())


def test_enforce_url_policy_denylist_allowlist():
    policy = PolicyConfig(denied_domains=("gossip.example",))
    with pytest.raises(DocumentPolicyError, match="denylisted"):
        enforce_url_policy("https://forum.gossip.example/post/1", policy)

    allow = PolicyConfig(allowed_domains=("news.example",))
    assert enforce_url_policy("https://www.news.example/a", allow) == "https://www.news.example/a"
    with pytest.raises(DocumentPolicyError, match="allowlisted"):
        enforce_url_policy("https://other.example/a", allow)


# --- quarantine ------------------------------------------------------------


def test_quarantine_strips_control_chars_and_caps_length():
    dirty = "好\u0000文\u0007章\r\n內容\x1f"
    cleaned = quarantine(dirty)
    assert "\u0000" not in cleaned and "\u0007" not in cleaned and "\x1f" not in cleaned
    assert "\n" in cleaned

    capped = quarantine("a" * 5_000)
    assert len(capped) <= 2_000 + len("…[quarantine-truncated]")
    assert capped.endswith("…[quarantine-truncated]")


# --- research_documents ----------------------------------------------------


def _adapters(urls_and_texts: dict[str, str], *, query: str = "台積電 法說會"):
    candidates = tuple(
        SearchCandidate(url=url, title=f"t-{i}", snippet=f"s-{i}")
        for i, url in enumerate(urls_and_texts)
    )
    return (
        InMemorySearchAdapter({query: candidates}),
        InMemoryFetchAdapter(
            {
                url: {
                    "title": f"title-{url}",
                    "publisher": "Example News",
                    "published_at": PUBLISHED,
                    "text": text,
                    "source_type": "news",
                }
                for url, text in urls_and_texts.items()
            },
            retrieved_at=RETRIEVED,
        ),
    )


def test_research_documents_records_failures_not_silent_drops():
    good = "https://news.example.com/good"
    bad = "https://news.example.com/broken"
    search, fetch = _adapters({good: "ok 內容"}, query="q")
    fetch._pages[bad] = RuntimeError("connection reset")
    search._results["q"] = (
        SearchCandidate(url=good, title="t", snippet="s"),
        SearchCandidate(url=bad, title="t", snippet="s"),
    )

    bundle = research_documents("q", PolicyConfig(), search, fetch)

    statuses = {doc.url: doc.fetch_status for doc in bundle.documents}
    assert statuses == {good: "ok", bad: "failed"}
    failed = next(doc for doc in bundle.documents if doc.url == bad)
    assert failed.fetch_error is not None and "connection reset" in failed.fetch_error
    assert bundle.candidates_rejected == ()


def test_research_documents_rejects_candidates_with_reasons():
    search, fetch = _adapters({"https://news.example.com/a": "內容"}, query="q")
    search._results["q"] = (
        SearchCandidate(url="http://10.0.0.1/internal", title="t", snippet="s"),
        SearchCandidate(url="https://news.example.com/a", title="t", snippet="s"),
    )

    bundle = research_documents("q", PolicyConfig(), search, fetch)

    assert len(bundle.documents) == 1
    assert bundle.candidates_rejected == (
        ("http://10.0.0.1/internal", "private or reserved IP blocked"),
    )


def test_research_documents_respects_max_documents():
    pages = {f"https://news.example.com/{i}": f"內容{i}" for i in range(4)}
    search, fetch = _adapters(pages, query="q")

    bundle = research_documents("q", PolicyConfig(), search, fetch, max_documents=2)

    assert len(bundle.documents) == 2
    overflow = [reason for _, reason in bundle.candidates_rejected]
    assert overflow.count("max_documents exceeded") == 2


def test_research_documents_truncates_oversized_documents():
    big = "https://big.example.com/article"
    search, fetch = _adapters({big: "x" * 500}, query="q")

    bundle = research_documents("q", PolicyConfig(max_document_bytes=100), search, fetch)

    doc = bundle.documents[0]
    assert doc.fetch_status == "truncated"
    assert len(doc.text.encode()) == 100
    assert doc.fetch_error is not None


def test_in_memory_adapters_are_deterministic():
    search, fetch = _adapters({"https://news.example.com/a": "內容"}, query="q")

    first = research_documents("q", PolicyConfig(), search, fetch)
    second = research_documents("q", PolicyConfig(), search, fetch)

    assert first == second
    assert search.search("missing", max_results=3) == ()
