import json
from typing import ClassVar

import langfuse

from stock_agent import llm
from stock_agent.graph.state import LLMCall
from stock_agent.observability import export_langfuse, summarize_cost


class FakeMessage:
    content = "ok"
    usage_metadata: ClassVar[dict] = {
        "input_tokens": 140,
        "output_tokens": 20,
        "input_token_details": {"cache_read": 30, "cache_creation": 10},
    }
    response_metadata: ClassVar[dict] = {"model_name": "canonical-model"}


def test_api_usage_metadata_is_normalized_without_double_counting_cache():
    usage = llm._usage_from_message(FakeMessage())
    assert usage == llm.Usage(
        input_tokens=140,
        output_tokens=20,
        cache_read_input_tokens=30,
        cache_creation_input_tokens=10,
    )


def test_legacy_api_usage_adds_cache_to_regular_input():
    message = type(
        "LegacyMessage",
        (),
        {
            "usage_metadata": None,
            "response_metadata": {
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 7,
                    "cache_read_input_tokens": 30,
                    "cache_creation_input_tokens": 10,
                }
            },
        },
    )()
    usage = llm._usage_from_message(message)
    assert usage.input_tokens == 140
    assert usage.output_tokens == 7


def test_cli_json_extracts_provider_reported_usage_and_cost():
    raw = json.dumps(
        [
            {"type": "system", "subtype": "init"},
            {
                "type": "result",
                "result": "report",
                "total_cost_usd": 0.0123,
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 25,
                    "cache_read_input_tokens": 5,
                    "cache_creation_input_tokens": 2,
                },
                "modelUsage": {"claude-haiku-4-5": {"costUSD": 0.0123}},
            },
        ]
    )
    output = llm._parse_cli_output(raw, requested_model="claude-haiku-4-5")
    assert output.content == "report"
    assert output.cost_usd == 0.0123
    assert output.usage.input_tokens == 50
    assert output.reported_model == "claude-haiku-4-5"


def _call(cost, status="success") -> LLMCall:
    return LLMCall(
        role="synthesis",
        purpose="research_synthesis",
        provider="claude_cli" if status == "success" else None,
        model="deep",
        status=status,
        cost_usd=cost,
    )


def test_cost_summary_distinguishes_complete_partial_and_not_applicable():
    complete = summarize_cost([_call(0.01), _call(0.02)])
    assert complete["completeness"] == "complete"
    assert complete["total_cost_usd"] == 0.03

    partial = summarize_cost([_call(0.01), _call(None)])
    assert partial["completeness"] == "partial"
    assert partial["known_cost_usd"] == 0.01
    assert partial["total_cost_usd"] is None

    disabled = summarize_cost([_call(None, status="disabled")])
    assert disabled["completeness"] == "not_applicable"
    assert disabled["total_cost_usd"] is None


def test_langfuse_without_credentials_is_explicitly_disabled(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    result = export_langfuse(
        symbol="2330",
        direction="watch",
        calls=[],
        cost_summary=summarize_cost([]),
    )
    assert result == {"enabled": False, "status": "credentials_missing"}


class _Observation:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


class _FakeLangfuse:
    auth_result = True

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def auth_check(self):
        return self.auth_result

    def create_trace_id(self):
        return "a" * 32

    def start_as_current_observation(self, **kwargs):
        return _Observation()

    def flush(self):
        return None

    def get_trace_url(self, *, trace_id):
        return f"https://langfuse.test/trace/{trace_id}"


def test_langfuse_export_authenticates_and_returns_direct_trace_url(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret")
    monkeypatch.setattr(langfuse, "Langfuse", _FakeLangfuse)
    result = export_langfuse(
        symbol="2330",
        direction="watch",
        calls=[_call(0.01)],
        cost_summary=summarize_cost([_call(0.01)]),
    )
    assert result == {
        "enabled": True,
        "status": "exported",
        "trace_id": "a" * 32,
        "trace_url": "https://langfuse.test/trace/" + "a" * 32,
    }


def test_langfuse_rejects_wrong_project_credentials(monkeypatch):
    class RejectingLangfuse(_FakeLangfuse):
        auth_result = False

    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "wrong-public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "wrong-secret")
    monkeypatch.setattr(langfuse, "Langfuse", RejectingLangfuse)
    result = export_langfuse(
        symbol="2330",
        direction="watch",
        calls=[],
        cost_summary=summarize_cost([]),
    )
    assert result == {"enabled": True, "status": "auth_failed"}
