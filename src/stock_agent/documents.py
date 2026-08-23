"""Verifiable research document and evidence schemas (PLAN.md M5.2).

A ``ResearchDocument`` is the full fetched content of an external source —
search snippets are candidates, never evidence. Ids are content-addressed via
the same canonical-JSON sha256 scheme as market data snapshots so artifacts
can be rebuilt byte-for-byte.

Injection boundary: document text is UNTRUSTED third-party content. It must
never be interpolated into system prompts or rendered wholesale into a
report; the only text that may cross into LLM-visible output is a verbatim
quote span verified against the document (see tools/search.build_evidence
and tools/snapshot.validate_and_render_report).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

SourceType = Literal["news", "filing", "transcript", "blog", "social", "other"]


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ResearchDocument(BaseModel):
    """One fully fetched external source with derived, content-addressed id."""

    model_config = ConfigDict(frozen=True)

    document_id: str = Field(
        description="sha256 of canonical metadata; derive via build_research_document"
    )
    url: str
    title: str = ""
    publisher: str = ""
    published_at: datetime | None = None
    retrieved_at: datetime
    content_hash: str = Field(description="sha256 of raw text; derive via build_research_document")
    source_type: SourceType = "other"
    text: str = ""
    fetch_status: Literal["ok", "failed", "truncated"] = "ok"
    fetch_error: str | None = None

    @field_validator("url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        from urllib.parse import urlparse

        if urlparse(value).scheme not in {"http", "https"}:
            raise ValueError("document url must be http(s)")
        return value

    @field_validator("retrieved_at")
    @classmethod
    def _tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("retrieved_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def _status_consistent(self) -> ResearchDocument:
        if self.fetch_status == "failed" and not self.fetch_error:
            raise ValueError("fetch_status='failed' requires fetch_error")
        if self.fetch_status == "ok" and self.fetch_error is not None:
            raise ValueError("fetch_error requires a non-ok fetch_status")
        return self


class DocumentEvidence(BaseModel):
    """A verbatim quote span inside a ResearchDocument that prose may cite."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    quote_span: tuple[int, int]
    quote: str = Field(min_length=1)
    relevance_note: str = ""

    @field_serializer("quote_span")
    def _span_as_list(self, value: tuple[int, int]) -> list[int]:
        return list(value)

    @model_validator(mode="after")
    def _sane_span(self) -> DocumentEvidence:
        start, end = self.quote_span
        if not 0 <= start <= end:
            raise ValueError("quote_span must satisfy 0 <= start <= end")
        return self


class UntrustedTextError(ValueError):
    """Raised when untrusted document text would cross a verified-quote boundary."""


class DocumentBundle(BaseModel):
    """Deterministic outcome of a research_documents() run.

    ``documents`` keeps failed/truncated fetches so gaps stay visible;
    ``evidences`` are the only quote spans citable in a report.
    """

    model_config = ConfigDict(frozen=True)

    documents: tuple[ResearchDocument, ...] = ()
    evidences: tuple[DocumentEvidence, ...] = ()
    candidates_rejected: tuple[tuple[str, str], ...] = ()


def build_research_document(
    *,
    url: str,
    title: str = "",
    publisher: str = "",
    published_at: datetime | None = None,
    retrieved_at: datetime,
    source_type: SourceType = "other",
    text: str = "",
    fetch_status: Literal["ok", "failed", "truncated"] = "ok",
    fetch_error: str | None = None,
) -> ResearchDocument:
    """Derive content_hash and document_id, then freeze the document."""
    content_hash = _sha256_text(text)
    unsigned = {
        "schema_version": 1,
        "url": url,
        "title": title,
        "publisher": publisher,
        "published_at": published_at.isoformat() if published_at else None,
        "retrieved_at": retrieved_at.isoformat(),
        "content_hash": content_hash,
        "source_type": source_type,
    }
    return ResearchDocument(
        document_id=_sha256(unsigned),
        url=url,
        title=title,
        publisher=publisher,
        published_at=published_at,
        retrieved_at=retrieved_at,
        content_hash=content_hash,
        source_type=source_type,
        text=text,
        fetch_status=fetch_status,
        fetch_error=fetch_error,
    )


def build_evidence(
    document: ResearchDocument,
    quote_span: tuple[int, int],
    *,
    relevance_note: str = "",
    evidence_id: str | None = None,
) -> DocumentEvidence:
    """Build evidence whose quote is cut verbatim from the document text.

    This is the only sanctioned construction path: it guarantees
    ``quote == document.text[quote_span]`` so the citation guard's tamper
    check can trust freshly built evidence.
    """
    quote = document.text[quote_span[0] : quote_span[1]]
    if not quote:
        raise UntrustedTextError("evidence span selects no text from document")
    fields: dict[str, Any] = {
        "document_id": document.document_id,
        "quote_span": quote_span,
        "quote": quote,
        "relevance_note": relevance_note,
    }
    if evidence_id is not None:
        fields["evidence_id"] = evidence_id
    return DocumentEvidence(**fields)


def verify_evidence(evidence: DocumentEvidence, document: ResearchDocument) -> bool:
    """Tamper check: quote must equal the document text slice at the span."""
    start, end = evidence.quote_span
    return (
        evidence.document_id == document.document_id and document.text[start:end] == evidence.quote
    )
