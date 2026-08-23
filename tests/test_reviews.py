import json
from datetime import datetime

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from stock_agent import api, observability
from stock_agent.cli import app as cli_app
from stock_agent.reviews import (
    REASON_CODES,
    ResearchReview,
    ReviewStore,
    sanitize_review_summary,
)

runner = CliRunner()


def make_review(**overrides) -> ResearchReview:
    payload = {
        "run_id": "run-001",
        "reviewer": "quant",
        "verdict": "reject",
        "reason_codes": ("unsupported_claim",),
        "scores": {"citation_correctness": 0.25},
    }
    payload.update(overrides)
    return ResearchReview(**payload)


# --- validation -----------------------------------------------------------


def test_rejects_unknown_verdict():
    with pytest.raises(ValidationError):
        make_review(verdict="maybe")


def test_rejects_reason_code_outside_vocabulary():
    assert "unsupported_claim" in REASON_CODES
    with pytest.raises(ValidationError) as excinfo:
        make_review(reason_codes=("made_up_reason",))
    assert "outside vocabulary" in str(excinfo.value)


def test_rejects_score_out_of_range():
    with pytest.raises(ValueError):
        make_review(scores={"usefulness": 1.5})
    with pytest.raises(ValueError):
        make_review(scores={"usefulness": -0.1})


def test_rejects_unknown_score_key():
    with pytest.raises(ValidationError):
        make_review(scores={"gut_feeling": 0.5})


def test_rejects_naive_datetime():
    with pytest.raises(ValidationError):
        make_review(created_at=datetime(2026, 8, 23, 12, 0, 0))  # noqa: DTZ001 - intentionally naive


def test_created_at_normalized_to_utc():
    review = make_review()
    assert review.created_at.tzinfo is not None
    assert review.created_at.utcoffset().total_seconds() == 0


def test_frozen_and_forbids_extra_fields():
    review = make_review()
    with pytest.raises(ValidationError):
        review.verdict = "accept"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        make_review(surprise_field=1)


# --- store ----------------------------------------------------------------


def test_store_round_trip(tmp_path):
    store = ReviewStore(tmp_path / "reviews")
    review = store.append(make_review(comment="原始報告引用不足"))
    loaded = store.get(review.review_id)
    assert loaded == review
    assert loaded.comment == "原始報告引用不足"


def test_store_lineage_query_parent_and_child(tmp_path):
    store = ReviewStore(tmp_path / "reviews")
    parent_review = store.append(make_review(run_id="parent-run"))
    child_review = store.append(make_review(run_id="child-run", parent_run_id="parent-run"))
    unrelated = store.append(make_review(run_id="other-run"))
    found = store.list_for_run("parent-run")
    ids = {review.review_id for review in found}
    assert parent_review.review_id in ids
    assert child_review.review_id in ids
    assert unrelated.review_id not in ids


def test_store_rejects_duplicate_review_id(tmp_path):
    store = ReviewStore(tmp_path)
    review = store.append(make_review())
    with pytest.raises(ValueError, match="duplicate review_id"):
        store.append(review)


def test_store_skips_corrupt_lines_with_warning(tmp_path):
    path = tmp_path / "run-corrupt.jsonl"
    good = make_review(run_id="run-corrupt")
    path.write_text(
        "{not json\n"
        + json.dumps(good.model_dump(mode="json"))
        + "\n"
        + json.dumps({"run_id": "x"})
        + "\n",
        encoding="utf-8",
    )
    store = ReviewStore(tmp_path)
    found = store.list_for_run("run-corrupt")
    assert [review.review_id for review in found] == [good.review_id]
    assert any("corrupt" in warning for warning in store.warnings)


def test_store_rejects_unsafe_run_id(tmp_path):
    store = ReviewStore(tmp_path)
    with pytest.raises(ValueError, match="unsafe run id"):
        store.append(make_review(run_id="../escape"))


# --- sanitizer ------------------------------------------------------------


def test_summary_contains_aggregates_but_never_comment_text():
    reviews = [
        ResearchReview(
            run_id="r1",
            reviewer="a",
            verdict="reject",
            reason_codes=("unsupported_claim", "sample_too_small"),
            comment="SECRET-MARKER 機密回饋文字請勿外流",
            scores={"citation_correctness": 0.2, "usefulness": 0.4},
        ),
        ResearchReview(
            run_id="r2",
            reviewer="b",
            verdict="accept",
            scores={"citation_correctness": 0.8},
        ),
    ]
    summary = sanitize_review_summary(reviews)
    assert "reviews=2" in summary
    assert "accept=1" in summary and "reject=1" in summary
    assert "unsupported_claim=1" in summary
    # mean citation_correctness = (0.2 + 0.8) / 2 = 0.50
    assert "citation_correctness=0.50" in summary
    assert "usefulness=0.40" in summary
    assert "SECRET-MARKER" not in summary
    assert "機密回饋文字" not in summary


def test_summary_is_deterministic():
    def build():
        return sanitize_review_summary([make_review(), make_review()])

    assert build() == build()


def test_summary_empty():
    assert sanitize_review_summary([]).startswith("reviews=0")


# --- CLI ------------------------------------------------------------------


def _write_run_fixture(tmp_path):
    run_file = tmp_path / "runs" / "2330-2026-08-22-runfixture.json"
    run_file.parent.mkdir(parents=True, exist_ok=True)
    run_file.write_text(json.dumps({"schema_version": 3, "report": "# 報告"}), encoding="utf-8")
    return run_file


def test_cli_review_then_reviews_round_trip(tmp_path):
    run_file = _write_run_fixture(tmp_path)
    store_dir = tmp_path / "reviews"
    result = runner.invoke(
        cli_app,
        [
            "review",
            str(run_file),
            "--reviewer",
            "quant",
            "--verdict",
            "revise",
            "--reason",
            "missing_evidence",
            "--comment",
            "補上法說資料後重跑",
            "--invalid-fact",
            "fact-1",
            "--missing-evidence",
            "2026Q2 法說逐字稿",
            "--score",
            "usefulness=0.6",
            "--store-dir",
            str(store_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "review_id=" in result.output

    listed = runner.invoke(
        cli_app, ["reviews", "2330-2026-08-22-runfixture", "--store-dir", str(store_dir)]
    )
    assert listed.exit_code == 0, listed.output
    assert "revise" in listed.output
    assert "missing_evidence=1" in listed.output
    assert "usefulness=0.60" in listed.output
    assert "補上法說資料後重跑" in listed.output  # full listing includes comments


def test_cli_review_with_parent_run_prints_lineage(tmp_path):
    run_file = _write_run_fixture(tmp_path)
    result = runner.invoke(
        cli_app,
        [
            "review",
            str(run_file),
            "--reviewer",
            "quant",
            "--verdict",
            "revise",
            "--parent-run",
            "2330-parent",
            "--store-dir",
            str(tmp_path / "reviews"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "2330-parent" in result.output


def test_cli_review_bad_verdict_exits_nonzero(tmp_path):
    run_file = _write_run_fixture(tmp_path)
    result = runner.invoke(
        cli_app,
        [
            "review",
            str(run_file),
            "--reviewer",
            "quant",
            "--verdict",
            "nonsense",
            "--store-dir",
            str(tmp_path / "reviews"),
        ],
    )
    assert result.exit_code == 1


def test_cli_review_malformed_json_clean_error(tmp_path):
    bad = tmp_path / "broken.json"
    bad.write_text("{oops", encoding="utf-8")
    result = runner.invoke(
        cli_app,
        ["review", str(bad), "--reviewer", "q", "--verdict", "accept"],
    )
    assert result.exit_code != 0
    assert "JSON" in result.output


# --- API ------------------------------------------------------------------


def _post(path, payload):
    import asyncio

    import httpx

    async def request():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, json=payload)

    return asyncio.run(request())


def _get(path):
    import asyncio

    import httpx

    async def request():
        transport = httpx.ASGITransport(app=api.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get(path)

    return asyncio.run(request())


def test_api_post_creates_review_and_get_returns_summary(monkeypatch, tmp_path):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    # 隔離專案 .env：否則 load_project_env() 會把本機真實 Langfuse credentials
    # 載回 os.environ，讓這個「無 credentials」分支測試變成不確定。
    monkeypatch.setattr(api, "load_project_env", lambda: False)
    monkeypatch.setattr(api, "REVIEW_STORE_DIR", tmp_path)
    posted = _post(
        "/research/run-api-1/reviews",
        {
            "reviewer": "quant",
            "verdict": "reject",
            "reason_codes": ["unsupported_claim"],
            "scores": {"risk_awareness": 0.3},
        },
    )
    assert posted.status_code == 201, posted.text
    body = posted.json()
    assert body["langfuse"]["enabled"] is False
    stored = ReviewStore(tmp_path).get(body["review"]["review_id"])
    assert stored.run_id == "run-api-1"

    got = _get("/research/run-api-1/reviews")
    assert got.status_code == 200
    payload = got.json()
    assert len(payload["reviews"]) == 1
    restored = [ResearchReview.model_validate(item) for item in payload["reviews"]]
    assert payload["summary"] == sanitize_review_summary(restored)


def test_api_post_invalid_verdict_returns_422(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "REVIEW_STORE_DIR", tmp_path)
    response = _post(
        "/research/run-api-2/reviews",
        {"reviewer": "quant", "verdict": "sort-of-fine"},
    )
    assert response.status_code == 422
    assert not list(tmp_path.glob("*"))


def test_api_post_out_of_vocab_reason_returns_422(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "REVIEW_STORE_DIR", tmp_path)
    response = _post(
        "/research/run-api-3/reviews",
        {"reviewer": "quant", "verdict": "accept", "reason_codes": ["vibes"]},
    )
    assert response.status_code == 422


def test_api_get_includes_lineage_children(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "REVIEW_STORE_DIR", tmp_path)
    store = ReviewStore(tmp_path)
    store.append(make_review(run_id="child-lineage", parent_run_id="lineage-root"))

    got = _get("/research/lineage-root/reviews")
    assert got.status_code == 200
    assert len(got.json()["reviews"]) == 1


# --- observability --------------------------------------------------------


def test_export_review_scores_noop_when_disabled(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    result = observability.export_review_scores(None, make_review())
    assert result == {"enabled": False, "status": "credentials_missing"}
