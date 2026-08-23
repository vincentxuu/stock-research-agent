"""Append-only human review layer for research runs (M5.3).

Reviews never overwrite the original run artifact. Feedback text is stored
here only; downstream prompts consume :func:`sanitize_review_summary`
(structured aggregates), never free-text comments.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

REASON_CODES = (
    "unsupported_claim",
    "missing_evidence",
    "pit_violation",
    "cost_unrealistic",
    "sample_too_small",
    "bad_routing",
    "style",
    "other",
)

SCORE_KEYS = (
    "citation_correctness",
    "usefulness",
    "economic_sense",
    "risk_awareness",
)

VERDICTS = ("accept", "revise", "reject")

DEFAULT_STORE_DIR = Path("runs") / "reviews"


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


class ResearchReview(BaseModel):
    """A frozen, append-only human review of one research run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    review_id: str = Field(default_factory=lambda: str(uuid.uuid4()), min_length=1)
    run_id: str = Field(min_length=1)
    parent_run_id: str | None = Field(default=None, min_length=1)
    reviewer: str = Field(min_length=1, max_length=200)
    verdict: Literal["accept", "revise", "reject"]
    reason_codes: tuple[str, ...] = ()
    comment: str = Field(default="", max_length=8_000)
    invalid_fact_ids: tuple[str, ...] = ()
    missing_evidence: tuple[str, ...] = ()
    next_action: str | None = None
    scores: Mapping[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utc_now)

    @field_validator("reason_codes")
    @classmethod
    def _check_reason_codes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - set(REASON_CODES))
        if unknown:
            raise ValueError(f"reason codes outside vocabulary: {unknown}")
        return tuple(value)

    @field_validator("scores")
    @classmethod
    def _check_scores(cls, value: Mapping[str, float]) -> Mapping[str, float]:
        unknown = sorted(set(value) - set(SCORE_KEYS))
        if unknown:
            raise ValueError(f"score keys outside vocabulary: {unknown}")
        for key, score in value.items():
            if not 0.0 <= float(score) <= 1.0:
                raise ValueError(f"score {key}={score} outside [0, 1]")
        return {key: float(score) for key, score in value.items()}

    @field_validator("created_at")
    @classmethod
    def _check_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value.astimezone(UTC)


def _safe_run_id(run_id: str) -> str:
    """Reject run ids that could escape the store directory as a filename."""
    if not run_id or run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
        raise ValueError(f"unsafe run id: {run_id!r}")
    return run_id


class ReviewStore:
    """Append-only JSONL store: one file per reviewed run id."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else DEFAULT_STORE_DIR
        self.warnings: list[str] = []

    def _path_for(self, run_id: str) -> Path:
        return self.root / f"{_safe_run_id(run_id)}.jsonl"

    def append(self, review: ResearchReview) -> ResearchReview:
        """Persist one review; duplicate review_id is rejected."""
        path = self._path_for(review.run_id)
        for existing in self._read_file(path):
            if existing.review_id == review.review_id:
                raise ValueError(f"duplicate review_id: {review.review_id}")
        self.root.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(review.model_dump(mode="json"), ensure_ascii=False) + "\n")
        return review

    def list_for_run(self, run_id: str) -> list[ResearchReview]:
        """Reviews whose run_id or parent_run_id matches, in file order."""
        _safe_run_id(run_id)
        found: list[ResearchReview] = []
        for path in sorted(self.root.glob("*.jsonl")):
            for review in self._read_file(path):
                if review.run_id == run_id or review.parent_run_id == run_id:
                    found.append(review)
        return found

    def get(self, review_id: str) -> ResearchReview:
        for path in sorted(self.root.glob("*.jsonl")):
            for review in self._read_file(path):
                if review.review_id == review_id:
                    return review
        raise KeyError(f"review not found: {review_id}")

    def _read_file(self, path: Path) -> list[ResearchReview]:
        if not path.exists():
            return []
        reviews: list[ResearchReview] = []
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                reviews.append(ResearchReview.model_validate(json.loads(line)))
            except Exception:  # noqa: BLE001 - corrupt lines must not break lineage queries.
                warning = f"{path.name}:{lineno}: skipped corrupt review line"
                self.warnings.append(warning)
        return reviews


def sanitize_review_summary(reviews: list[ResearchReview]) -> str:
    """Deterministic structured aggregate; never contains comment text."""
    verdict_counts = Counter(review.verdict for review in reviews)
    reason_counts = Counter(code for review in reviews for code in review.reason_codes)
    score_sums: dict[str, list[float]] = {}
    for review in reviews:
        for key, value in review.scores.items():
            score_sums.setdefault(key, []).append(float(value))

    verdicts = " ".join(f"{verdict}={verdict_counts[verdict]}" for verdict in VERDICTS)
    lines = [f"reviews={len(reviews)} verdicts: {verdicts}"]
    if reason_counts:
        reasons = " ".join(f"{code}={count}" for code, count in sorted(reason_counts.items()))
        lines.append(f"reason_codes: {reasons}")
    if score_sums:
        scores = " ".join(
            f"{key}={round(sum(values) / len(values), 2):.2f}"
            for key, values in sorted(score_sums.items())
        )
        lines.append(f"scores: {scores}")
    return "\n".join(lines)


DEFAULT_RUNS_DIR = Path("runs")

_REVISION_SUFFIX = re.compile(r"-r(\d+)$")


def create_revision_run(
    parent_run_json: Mapping,
    review: ResearchReview,
    *,
    runs_dir: Path | None = None,
) -> dict:
    """Create a fresh revision run artifact seeded with lineage (M5.3).

    A revision is a NEW research request, not an edited copy of the parent:
    the parent payload is copied only to carry request context (snapshot,
    llm_config, observability, ...) forward, while the mutable research
    outputs — ``report``, ``decision`` and ``evaluation`` — are cleared so the
    graph must re-research from scratch. The parent artifact on disk is never
    modified; the revision lands in its own ``<new_run_id>.json`` file.
    No LLM calls are made here.

    ``parent_run_json`` MUST carry the parent's run id under ``"run_id"`` (the
    CLI writes that id as the artifact filename stem, not as a JSON field, so
    callers loading an artifact from disk must inject it). ``review.verdict``
    must be ``"revise"`` and ``review.run_id`` must equal the parent run id.

    The new run id is ``f"{parent_run_id}-r{N}"``: N is the parent's own
    ``-rN`` suffix plus one when present (chained revisions keep incrementing),
    otherwise a microsecond-timestamp fallback guarantees uniqueness without
    any coordination.

    Returns the new run record (also written to disk).
    """
    parent_run_id = str(parent_run_json.get("run_id") or "")
    if not parent_run_id:
        raise ValueError(
            "parent run json missing 'run_id' (the CLI artifact filename stem); "
            "inject it before calling create_revision_run"
        )
    _safe_run_id(parent_run_id)
    if review.verdict != "revise":
        raise ValueError(f"revision requires verdict 'revise', got {review.verdict!r}")
    if review.run_id != parent_run_id:
        raise ValueError(
            f"review {review.review_id} targets run {review.run_id!r}, "
            f"not parent run {parent_run_id!r}"
        )
    match = _REVISION_SUFFIX.search(parent_run_id)
    n = int(match.group(1)) + 1 if match else int(_utc_now().strftime("%Y%m%d%H%M%S%f"))
    new_run_id = f"{parent_run_id}-r{n}"

    record = dict(parent_run_json)
    record["run_id"] = new_run_id
    record["parent_run_id"] = parent_run_id
    record["review_id"] = review.review_id
    record["revision_of"] = parent_run_id
    # Mutable outputs cleared: the revision re-runs research instead of
    # inheriting the report the reviewer asked to revise.
    record["report"] = None
    record["decision"] = None
    record["evaluation"] = None

    target_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / f"{_safe_run_id(new_run_id)}.json"
    out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record
