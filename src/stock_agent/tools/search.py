"""Document search and fetch with policy, SSRF and injection boundaries (M5.2).

Search results are CANDIDATES only: a snippet may never become evidence.
A source enters a report only after a full fetch recorded as a
``ResearchDocument`` (including failures — gaps are visible, never filled
in by the model).

Injection boundary — document text is UNTRUSTED:
- Never interpolate document text into system prompts or tool instructions.
- The only untrusted text that may reach LLM-visible output is a verbatim
  quote span verified against the fetched document (``build_evidence`` /
  ``verify_evidence``), expanded by ``validate_and_render_report``.
- When logging or otherwise surfacing raw document text outside a verified
  span, pass it through :func:`quarantine` first (control chars stripped,
  hard length cap).
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from stock_agent.documents import (
    DocumentBundle,
    ResearchDocument,
    build_research_document,
)

# Control characters stripped by quarantine; \n and \t survive for readability.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
QUARANTINE_MAX_CHARS = 2_000


class DocumentPolicyError(Exception):
    """A URL violates the fetch policy; carries a machine-readable reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class SearchCandidate(BaseModel):
    """One search hit — a candidate source, never evidence on its own."""

    model_config = ConfigDict(frozen=True)

    url: str
    title: str = ""
    snippet: str = ""


class SearchAdapter(Protocol):
    def search(self, query: str, *, max_results: int) -> tuple[SearchCandidate, ...]: ...


class FetchAdapter(Protocol):
    def fetch(self, url: str) -> ResearchDocument: ...


class PolicyConfig(BaseModel):
    """Fetch policy. Empty allowlist = allow everything except the denylist."""

    model_config = ConfigDict(frozen=True)

    allowed_domains: tuple[str, ...] = ()
    denied_domains: tuple[str, ...] = ()
    max_document_bytes: int = 200_000
    timeout_s: float = 15.0


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def enforce_url_policy(url: str, policy: PolicyConfig) -> str:
    """Validate a candidate URL against scheme, SSRF and domain policy."""
    from urllib.parse import urlparse

    if urlparse(url).scheme not in {"http", "https"}:
        raise DocumentPolicyError("non-http(s) scheme")
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    if not host:
        raise DocumentPolicyError("missing hostname")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # Not an IP literal: reject loopback names before domain matching.
        if host == "localhost" or host.endswith(".localhost"):
            raise DocumentPolicyError("loopback host blocked") from None
    else:
        # SSRF guard: private ranges cover 10/8, 172.16/12, 192.168/16,
        # plus loopback, link-local (169.254/16), unspecified and reserved.
        if (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_unspecified
            or address.is_reserved
            or address.is_multicast
        ):
            raise DocumentPolicyError("private or reserved IP blocked")
        return url
    if any(_host_matches(host, denied.lower()) for denied in policy.denied_domains):
        raise DocumentPolicyError("domain is denylisted")
    if policy.allowed_domains and not any(
        _host_matches(host, allowed.lower()) for allowed in policy.allowed_domains
    ):
        raise DocumentPolicyError("domain not allowlisted")
    return url


def quarantine(text: str, *, max_chars: int = QUARANTINE_MAX_CHARS) -> str:
    """Make untrusted document text safe to log: strip control chars, cap length.

    Quarantine makes text safe for LOGS only — it does not make it evidence.
    Report-visible text still must come from a verified quote span.
    """
    cleaned = _CONTROL_CHARS.sub("", text)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "…[quarantine-truncated]"
    return cleaned


def research_documents(
    query: str,
    policy: PolicyConfig,
    search_adapter: SearchAdapter,
    fetch_adapter: FetchAdapter,
    *,
    max_documents: int = 5,
) -> DocumentBundle:
    """Search, filter candidates by policy, then fully fetch each survivor.

    Fetch failures become documents with ``fetch_status="failed"`` so the
    gap stays auditable; rejected candidates are returned with reasons.
    """
    candidates = search_adapter.search(query, max_results=max_documents * 3)
    documents: list[ResearchDocument] = []
    rejected: list[tuple[str, str]] = []
    for candidate in candidates:
        try:
            enforce_url_policy(candidate.url, policy)
        except DocumentPolicyError as exc:
            rejected.append((candidate.url, exc.reason))
            continue
        if len(documents) >= max_documents:
            rejected.append((candidate.url, "max_documents exceeded"))
            continue
        try:
            doc = fetch_adapter.fetch(candidate.url)
        except Exception as exc:  # noqa: BLE001 - failure becomes a visible gap
            doc = build_research_document(
                url=candidate.url,
                retrieved_at=datetime.now(UTC),
                text="",
                fetch_status="failed",
                fetch_error=str(exc),
            )
        raw = doc.text.encode("utf-8")
        if len(raw) > policy.max_document_bytes and doc.fetch_status == "ok":
            clipped = raw[: policy.max_document_bytes].decode("utf-8", errors="ignore")
            doc = build_research_document(
                url=doc.url,
                title=doc.title,
                publisher=doc.publisher,
                published_at=doc.published_at,
                retrieved_at=doc.retrieved_at,
                source_type=doc.source_type,
                text=clipped,
                fetch_status="truncated",
                fetch_error=f"document exceeded {policy.max_document_bytes} bytes",
            )
        documents.append(doc)
    return DocumentBundle(
        documents=tuple(documents),
        candidates_rejected=tuple(rejected),
    )


class InMemorySearchAdapter:
    """Deterministic scripted search results for tests."""

    def __init__(self, results: Mapping[str, Sequence[SearchCandidate]]) -> None:
        self._results = {query: tuple(candidates) for query, candidates in results.items()}

    def search(self, query: str, *, max_results: int) -> tuple[SearchCandidate, ...]:
        return self._results.get(query, ())[:max_results]


class InMemoryFetchAdapter:
    """Deterministic scripted fetches.

    ``pages`` maps url → keyword template for ``build_research_document``
    (or an exception instance to script a failing fetch). ``retrieved_at``
    defaults to a fixed instant so ids are reproducible across runs.
    """

    def __init__(
        self,
        pages: Mapping[str, Mapping[str, object] | Exception],
        *,
        retrieved_at: datetime | None = None,
    ) -> None:
        self._pages = dict(pages)
        self.retrieved_at = retrieved_at or datetime(2026, 1, 1, tzinfo=UTC)

    def fetch(self, url: str) -> ResearchDocument:
        page = self._pages[url]
        if isinstance(page, Exception):
            raise page
        return build_research_document(
            url=url,
            retrieved_at=self.retrieved_at,
            **{key: value for key, value in page.items()},  # type: ignore[arg-type]
        )


class GroundlaneSearchAdapter:
    """Groundlane MCP-backed search adapter.

    Requires the Groundlane MCP server to be running and configured.
    Uses the `groundlane/web_search` tool with provider='auto'.
    """

    def __init__(
        self,
        *,
        provider: str = "auto",
        max_results: int = 10,
        timeout_ms: int = 30000,
    ) -> None:
        self._provider = provider
        self._max_results = max_results
        self._timeout_ms = timeout_ms

    def search(self, query: str, *, max_results: int | None = None) -> tuple[SearchCandidate, ...]:
        from xd import mcp__groundlane_web_search

        actual_max = max_results or self._max_results
        result = mcp__groundlane_web_search(
            query=query,
            maxResults=actual_max,
            provider=self._provider,
            timeoutMs=self._timeout_ms,
        )
        candidates: list[SearchCandidate] = []
        for item in result.get("results", []):
            candidates.append(
                SearchCandidate(
                    url=item.get("url", ""),
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                )
            )
        return tuple(candidates[:actual_max])


class GroundlaneFetchAdapter:
    """Groundlane MCP-backed fetch adapter.

    Uses the `groundlane/web_fetch` tool to retrieve full document content
    as Markdown, then builds a ResearchDocument.
    """

    def __init__(
        self,
        *,
        format: str = "markdown",
        timeout_ms: int = 30000,
        max_bytes: int = 1_000_000,
    ) -> None:
        self._format = format
        self._timeout_ms = timeout_ms
        self._max_bytes = max_bytes

    def fetch(self, url: str) -> ResearchDocument:
        from xd import mcp__groundlane_web_fetch

        from stock_agent.documents import build_research_document

        result = mcp__groundlane_web_fetch(
            url=url,
            format=self._format,
            timeoutMs=self._timeout_ms,
            maxBytes=self._max_bytes,
        )
        content = result.get("content", "") or result.get("markdown", "") or result.get("text", "")
        title = result.get("title", "") or result.get("metadata", {}).get("title", "")
        published_at = result.get("metadata", {}).get("publishedAt")
        publisher = result.get("metadata", {}).get("publisher") or result.get("metadata", {}).get(
            "siteName", ""
        )
        if isinstance(published_at, str):
            from datetime import datetime

            try:
                published_at = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            except Exception:
                published_at = None
        return build_research_document(
            url=url,
            title=title,
            content=content,
            publisher=publisher,
            published_at=published_at,
        )
