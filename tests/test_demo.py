"""M5.5 fixed interview demo: offline completion, determinism, lineage, hygiene."""

from __future__ import annotations

import json
import time

from typer.testing import CliRunner

from stock_agent import cli as cli_module
from stock_agent.demo import (
    PARENT_RUN_ID,
    REVIEW_COMMENT_MARKER,
    run_demo,
)

runner = CliRunner()

EXPECTED_STEPS = (
    "需求",
    "plan",
    "人工批准",
    "graph_run",
    "report",
    "quant_review",
    "revision",
    "review_summary",
)


def _normalize_ids(transcript, replacements: dict[str, str]) -> tuple:
    """Blank out run/review ids so two transcripts compare equal."""
    replacements = dict(sorted(replacements.items(), key=lambda item: -len(item[0])))
    steps = []
    for name, summary in transcript.steps:
        for old, new in replacements.items():
            summary = summary.replace(old, new)
        steps.append((name, summary))
    return tuple(steps)


def test_run_demo_completes_offline_under_30s(tmp_path):
    started = time.perf_counter()
    transcript = run_demo(store_dir=tmp_path / "runs")
    assert time.perf_counter() - started < 30

    assert tuple(name for name, _ in transcript.steps) == EXPECTED_STEPS
    # Both reports passed the real citation guard against the fixture bundle.
    assert transcript.citation_status_first == "verified"
    assert transcript.citation_status_revision == "verified"
    assert transcript.artifact_id is not None


def test_two_runs_produce_identical_transcripts_modulo_ids(tmp_path):
    first = run_demo(store_dir=tmp_path / "a")
    second = run_demo(store_dir=tmp_path / "b")

    normalized_first = _normalize_ids(
        first,
        {
            first.run_id: "<run>",
            first.revision_run_id: "<revision>",
            first.review_id: "<review>",
            str(first.artifact_id): "<artifact>",
        },
    )
    normalized_second = _normalize_ids(
        second,
        {
            second.run_id: "<run>",
            second.revision_run_id: "<revision>",
            second.review_id: "<review>",
            str(second.artifact_id): "<artifact>",
        },
    )
    assert normalized_first == normalized_second
    assert first.evaluation_passed == second.evaluation_passed
    assert first.hard_failures == second.hard_failures


def test_revision_lineage_present_on_disk_and_in_transcript(tmp_path):
    runs_dir = tmp_path / "runs"
    transcript = run_demo(store_dir=runs_dir)

    parent = json.loads((runs_dir / f"{PARENT_RUN_ID}.json").read_text(encoding="utf-8"))
    revision = json.loads(
        (runs_dir / f"{transcript.revision_run_id}.json").read_text(encoding="utf-8")
    )

    assert parent["run_id"] == PARENT_RUN_ID
    assert revision["parent_run_id"] == PARENT_RUN_ID
    assert revision["review_id"] == transcript.review_id
    assert revision["revision_of"] == PARENT_RUN_ID
    assert transcript.run_id == PARENT_RUN_ID
    assert transcript.revision_run_id.startswith(PARENT_RUN_ID + "-r")
    revision_step = dict(transcript.steps)["revision"]
    assert transcript.review_id in revision_step


def test_planted_comment_stays_in_store_never_reaches_transcript(tmp_path):
    runs_dir = tmp_path / "runs"
    transcript = run_demo(store_dir=runs_dir)

    summaries = "\n".join(summary for _, summary in transcript.steps)
    # The sanitized aggregate is shown...
    assert "verdicts: accept=0 revise=1 reject=0" in summaries
    assert "reason_codes: missing_evidence=1 sample_too_small=1" in summaries
    # ...while the planted free-text comment never leaks anywhere.
    assert REVIEW_COMMENT_MARKER not in summaries
    for path in runs_dir.rglob("*.json"):
        assert REVIEW_COMMENT_MARKER not in path.read_text(encoding="utf-8")
    # The comment did land in the append-only review store, as designed.
    review_file = runs_dir / "reviews" / f"{PARENT_RUN_ID}.jsonl"
    assert REVIEW_COMMENT_MARKER in review_file.read_text(encoding="utf-8")


def test_report_on_disk_carries_verified_document_citations(tmp_path):
    runs_dir = tmp_path / "runs"
    transcript = run_demo(store_dir=runs_dir)

    revision = json.loads(
        (runs_dir / f"{transcript.revision_run_id}.json").read_text(encoding="utf-8")
    )
    validation = revision["report_validation"]
    assert validation["status"] == "verified"
    assert len(validation["cited_document_ids"]) == 3
    assert "[doc:" in revision["report"]


def test_cli_demo_command_prints_step_headers(tmp_path):
    result = runner.invoke(cli_module.app, ["demo", "--store-dir", str(tmp_path / "cli-runs")])

    assert result.exit_code == 0
    output = result.output
    for name in EXPECTED_STEPS:
        assert f"== {name} ==" in output
    assert "evaluation gate" in output
    assert "citation：verified" in output
