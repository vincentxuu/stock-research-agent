import pytest

from stock_agent import llm
from stock_agent.graph import build as build_module
from stock_agent.graph.state import ResearchState
from stock_agent.tools.sentiment import analyze_sentiment

MODEL_ENV_KEYS = [
    "STOCK_AGENT_ANALYST_MODEL",
    "STOCK_AGENT_SYNTHESIS_MODEL",
    "STOCK_AGENT_MODEL",
]


def _clear_model_env(monkeypatch):
    for key in MODEL_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_role_defaults_are_distinct(monkeypatch):
    _clear_model_env(monkeypatch)
    config = llm.ModelConfig.from_env()
    assert config.analyst_model == llm.DEFAULT_ANALYST_MODEL
    assert config.synthesis_model == llm.DEFAULT_SYNTHESIS_MODEL
    assert config.analyst_model != config.synthesis_model


def test_role_env_overrides_legacy_without_polluting_other_role(monkeypatch):
    _clear_model_env(monkeypatch)
    monkeypatch.setenv("STOCK_AGENT_MODEL", "legacy")
    monkeypatch.setenv("STOCK_AGENT_ANALYST_MODEL", "cheap")
    config = llm.ModelConfig.from_env()
    assert config.analyst_model == "cheap"
    assert config.synthesis_model == "legacy"
    assert llm.resolve_model("analyst", explicit_model="request", config=config) == "request"


def test_api_success_short_circuits_cli_and_preserves_metadata(monkeypatch):
    monkeypatch.delenv("STOCK_AGENT_NO_LLM", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(llm, "_api", lambda prompt, model: "api result")
    monkeypatch.setattr(
        llm,
        "_cli",
        lambda *args: pytest.fail("CLI must not run after API success"),
    )
    result = llm.generate_result("prompt", role="analyst", explicit_model="cheap")
    assert result.content == "api result"
    assert (result.provider, result.model, result.role) == ("anthropic_api", "cheap", "analyst")


def test_api_error_falls_back_to_cli_with_same_role_model(monkeypatch):
    monkeypatch.delenv("STOCK_AGENT_NO_LLM", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(llm.shutil, "which", lambda command: "/usr/bin/claude")

    def fail_api(prompt, model):
        raise RuntimeError("provider down")

    observed = []

    def cli(prompt, timeout, model):
        observed.append((timeout, model))
        return "cli result"

    monkeypatch.setattr(llm, "_api", fail_api)
    monkeypatch.setattr(llm, "_cli", cli)
    result = llm.generate_result(
        "prompt", role="synthesis", timeout=12, explicit_model="deep"
    )
    assert observed == [(12, "deep")]
    assert result.content == "cli result"
    assert (result.provider, result.model, result.role) == ("claude_cli", "deep", "synthesis")
    assert [attempt.status for attempt in result.attempts] == ["error", "success"]


@pytest.mark.parametrize(("flag", "disabled"), [("1", True), ("true", True), ("0", False)])
def test_no_llm_requires_explicit_truthy_value(monkeypatch, flag, disabled):
    monkeypatch.setenv("STOCK_AGENT_NO_LLM", flag)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []
    monkeypatch.setattr(llm, "_api", lambda prompt, model: calls.append("api"))
    monkeypatch.setattr(llm, "_cli", lambda prompt, timeout, model: calls.append("cli"))
    monkeypatch.setattr(llm.shutil, "which", lambda command: "/usr/bin/claude")
    result = llm.generate_result("prompt")
    assert result.status == ("disabled" if disabled else "unavailable")
    assert calls == ([] if disabled else ["api", "cli"])


def test_analyst_failure_uses_lexicon_but_synthesis_still_uses_deep(monkeypatch):
    roles = []

    def generate(prompt, *, role="synthesis", **kwargs):
        roles.append(role)
        if role == "analyst":
            return llm.GenerationResult(None, None, "cheap", role, status="unavailable")
        return llm.GenerationResult("deep report", "claude_cli", "deep", role)

    monkeypatch.setattr(llm, "generate_result", generate)
    sentiment = analyze_sentiment("2330", [{"text": "看多"}])
    synthesis = build_module.synthesis(ResearchState(symbol="2330", sentiment=sentiment))
    assert sentiment.method == "lexicon"
    assert synthesis["report"] == "deep report"
    assert synthesis["llm_calls"][0].model == "deep"
    assert roles == ["analyst", "synthesis"]


def test_sentiment_records_successful_analyst_model(monkeypatch):
    monkeypatch.setattr(
        llm,
        "generate_result",
        lambda *args, **kwargs: llm.GenerationResult(
            "[1]", "anthropic_api", "cheap", "analyst"
        ),
    )
    report = analyze_sentiment("2330", [{"text": "text"}])
    assert report.method == "llm"
    assert report.llm_provider == "anthropic_api"
    assert report.llm_model == "cheap"
