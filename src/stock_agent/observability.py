"""Always-on local cost summary plus optional, sanitized Langfuse export."""

from __future__ import annotations

import os
from typing import Any

from stock_agent.graph.state import LLMCall
from stock_agent.reviews import ResearchReview


def summarize_cost(calls: list[LLMCall]) -> dict[str, Any]:
    successful = [call for call in calls if call.status == "success"]
    known = [call.cost_usd for call in successful if call.cost_usd is not None]
    unknown = [call for call in successful if call.cost_usd is None]
    if not successful:
        completeness = "not_applicable"
    elif known and unknown:
        completeness = "partial"
    elif unknown:
        completeness = "unknown"
    else:
        completeness = "complete"
    return {
        "completeness": completeness,
        "known_cost_usd": round(sum(known), 8),
        "total_cost_usd": round(sum(known), 8) if completeness == "complete" else None,
        "successful_calls": len(successful),
        "unknown_cost_calls": len(unknown),
        "source": "provider_reported",
    }


def export_langfuse(
    *,
    symbol: str,
    direction: str,
    calls: list[LLMCall],
    cost_summary: dict[str, Any],
) -> dict[str, Any]:
    """Export a post-hoc trace without prompts, reports, credentials, or errors."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        return {"enabled": False, "status": "credentials_missing"}
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST"),
        )
        if not client.auth_check():
            return {"enabled": True, "status": "auth_failed"}
        trace_id = client.create_trace_id()
        with client.start_as_current_observation(
            trace_context={"trace_id": trace_id},
            name="stock-research",
            as_type="agent",
            input={"symbol": symbol},
            output={"direction": direction},
            metadata={"cost_completeness": cost_summary["completeness"]},
        ):
            for call in calls:
                usage = {
                    key: value
                    for key, value in {
                        "input": call.input_tokens,
                        "output": call.output_tokens,
                        "cache_read_input_tokens": call.cache_read_input_tokens,
                        "cache_creation_input_tokens": call.cache_creation_input_tokens,
                    }.items()
                    if value is not None
                }
                cost = {"total": call.cost_usd} if call.cost_usd is not None else None
                with client.start_as_current_observation(
                    name=call.purpose,
                    as_type="generation",
                    model=call.reported_model or call.model,
                    metadata={
                        "role": call.role,
                        "provider": call.provider,
                        "status": call.status,
                        "latency_ms": call.latency_ms,
                    },
                    usage_details=usage or None,
                    cost_details=cost,
                ):
                    pass
        client.flush()
        trace_url = client.get_trace_url(trace_id=trace_id)
    except Exception as exc:  # noqa: BLE001 - observability must never break research.
        return {"enabled": True, "status": "export_error", "error_type": type(exc).__name__}
    return {
        "enabled": True,
        "status": "exported",
        "trace_id": trace_id,
        "trace_url": trace_url,
    }


def export_review_scores(trace_id: str | None, review: ResearchReview) -> dict[str, Any]:
    """Export structured human-review scores onto a Langfuse trace.

    Only numeric scores and the verdict count are exported; comment text and
    reason prose never leave the local review store. Mirrors
    :func:`export_langfuse`: no-op with a status payload when disabled.
    """
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        return {"enabled": False, "status": "credentials_missing"}
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST"),
        )
        if not client.auth_check():
            return {"enabled": True, "status": "auth_failed"}
        resolved_trace_id = trace_id or client.create_trace_id()
        for key in sorted(review.scores):
            client.create_score(
                trace_id=resolved_trace_id,
                name=f"review.{key}",
                value=float(review.scores[key]),
            )
        client.create_score(
            trace_id=resolved_trace_id,
            name=f"review.verdict.{review.verdict}",
            value=1.0,
            data_type="CATEGORICAL",
        )
        client.flush()
    except Exception as exc:  # noqa: BLE001 - observability must never break reviews.
        return {"enabled": True, "status": "export_error", "error_type": type(exc).__name__}
    return {"enabled": True, "status": "exported", "trace_id": resolved_trace_id}
