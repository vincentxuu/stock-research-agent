"""Fixed document fixtures for the M5.5 replay demo (frozen as_of 2026-08-21).

Three scripted sources — an earnings-call news brief, an AI-theme market
article, and a transcript excerpt — plus the verbatim quote spans the demo's
citation guard may expand into the report. Evidence ids are pinned (never
uuid4) so the whole demo is byte-reproducible offline.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import NamedTuple

from stock_agent.documents import DocumentBundle, build_evidence, build_research_document
from stock_agent.tools.search import InMemoryFetchAdapter, InMemorySearchAdapter, SearchCandidate

DEMO_AS_OF = datetime(2026, 8, 21, tzinfo=UTC)
RETRIEVED_AT = datetime(2026, 8, 21, 8, 0, tzinfo=UTC)

EARNINGS_NEWS_URL = "https://example.com/news/2330-earnings-call-brief"
AI_THEME_URL = "https://example.com/analysis/ai-capex-theme"
TRANSCRIPT_URL = "https://example.com/transcripts/2330-2026q2-excerpt"

EARNINGS_NEWS_TEXT = (
    "【記者綜合報導】台積電昨日舉行法人說明會，總經理表示受惠於 AI 相關需求強勁，"
    "公司上修全年美元營收成長率預估，並強調先進製程與先進封裝產能將持續滿載。"
    "財務長補充，資本支出計畫維持審慎樂觀，現金流量足以支應擴產與股利政策。"
    "外資分析師認為，這次法說會釋出的指引優於市場共識，短線股價波動仍需留意總經變數。"
)

AI_THEME_TEXT = (
    "市場主題觀察：雲端服務商資本支出進入新一輪擴張循環，帶動高階 AI 晶片與先進封裝"
    "需求上修。供應鏈調查顯示，主要代工廠的產能利用率維持高檔，市場對未來的獲利預估"
    "傾向持續調升。不過主題投資的擁擠程度已高，一旦總體流動性收緊，評價修正的速度"
    "可能又快又急，波段操作必須預設停損紀律。"
)

TRANSCRIPT_TEXT = (
    "法說會逐字節錄（節錄自公司提供之逐字稿）：經營團隊表示，第四季的能見度來自"
    "客戶的長期合約與預付款，目前看到的需求訊號仍然健康；關於市場擔憂的庫存調整，"
    "管理階層認為影響有限且可控。針對未來的資本配置，公司重申將以技術領先與客戶信任"
    "為優先，並維持穩定的現金股利政策。"
)


class DemoDocument(NamedTuple):
    url: str
    title: str
    publisher: str
    published_at: datetime
    source_type: str
    text: str
    quote_span: tuple[int, int]
    evidence_id: str
    relevance_note: str


DEMO_DOCUMENTS: tuple[DemoDocument, ...] = (
    DemoDocument(
        url=EARNINGS_NEWS_URL,
        title="台積電法說會速報：AI 需求強勁，上修全年營收成長預估",
        publisher="經濟日報（示範用固定快照）",
        published_at=datetime(2026, 8, 20, tzinfo=UTC),
        source_type="news",
        text=EARNINGS_NEWS_TEXT,
        quote_span=(24, 76),
        evidence_id="deadbeef00000001",
        relevance_note="法說會指引上修，支撐波段偏多情境",
    ),
    DemoDocument(
        url=AI_THEME_URL,
        title="AI 資本支出循環下的主題風險",
        publisher="市場主題週報（示範用固定快照）",
        published_at=datetime(2026, 8, 19, tzinfo=UTC),
        source_type="blog",
        text=AI_THEME_TEXT,
        quote_span=(118, 166),
        evidence_id="deadbeef00000002",
        relevance_note="反方論點：主題擁擠與評價修正風險",
    ),
    DemoDocument(
        url=TRANSCRIPT_URL,
        title="2026Q2 法說會逐字稿節錄",
        publisher="公開資訊觀測站轉載（示範用固定快照）",
        published_at=datetime(2026, 8, 18, tzinfo=UTC),
        source_type="transcript",
        text=TRANSCRIPT_TEXT,
        quote_span=(22, 70),
        evidence_id="deadbeef00000003",
        relevance_note="管理階層對需求能見度的原始說法",
    ),
)


def build_demo_adapters(query_key: str) -> tuple[InMemorySearchAdapter, InMemoryFetchAdapter]:
    """Deterministic search/fetch adapters seeded from the fixed documents.

    ``query_key`` is the demo objective verbatim — ``documents_node`` passes
    the request objective straight through as the search query.
    """
    candidates = {
        doc.url: SearchCandidate(
            url=doc.url,
            title=doc.title,
            publisher=doc.publisher,
            snippet=doc.text[:60],
        )
        for doc in DEMO_DOCUMENTS
    }
    search = InMemorySearchAdapter(
        {
            query_key: (
                candidates[EARNINGS_NEWS_URL],
                candidates[TRANSCRIPT_URL],
                candidates[AI_THEME_URL],
            )
        }
    )
    fetch = InMemoryFetchAdapter(
        {
            doc.url: {
                "title": doc.title,
                "publisher": doc.publisher,
                "published_at": doc.published_at,
                "source_type": doc.source_type,
                "text": doc.text,
            }
            for doc in DEMO_DOCUMENTS
        },
        retrieved_at=RETRIEVED_AT,
    )
    return search, fetch


def attach_fixture_evidence(bundle: DocumentBundle) -> DocumentBundle:
    """Attach the pinned quote spans to whatever the pipeline actually fetched.

    ``research_documents`` returns documents only — evidence spans are attached
    by this replay-side step so the citation guard has exactly the scripted
    quotes to enforce. Spans whose document failed to fetch stay absent:
    gaps remain visible, never filled in.
    """
    by_url = {doc.url: doc for doc in bundle.documents}
    evidences = []
    for spec in DEMO_DOCUMENTS:
        doc = by_url.get(spec.url)
        if doc is None or doc.fetch_status != "ok" or not doc.text:
            continue
        start, end = spec.quote_span
        end = min(end, len(doc.text))
        if start >= end:
            continue
        evidences.append(
            build_evidence(
                doc,
                (start, end),
                relevance_note=spec.relevance_note,
                evidence_id=spec.evidence_id,
            )
        )
    return DocumentBundle(
        documents=bundle.documents,
        evidences=tuple(evidences),
        candidates_rejected=bundle.candidates_rejected,
    )


__all__ = [
    "DEMO_AS_OF",
    "DEMO_DOCUMENTS",
    "attach_fixture_evidence",
    "build_demo_adapters",
    "build_research_document",
]
