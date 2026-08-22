"""Role-aware LLM chain with local attempt, usage, latency, and cost tracing."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Literal

LLMRole = Literal["analyst", "synthesis"]
Provider = Literal["anthropic_api", "claude_cli"]

DEFAULT_ANALYST_MODEL = "claude-haiku-4-5"
DEFAULT_SYNTHESIS_MODEL = "claude-sonnet-5"


@dataclass(frozen=True)
class ModelConfig:
    analyst_model: str
    synthesis_model: str

    @classmethod
    def from_env(cls) -> ModelConfig:
        legacy = os.environ.get("STOCK_AGENT_MODEL")
        return cls(
            analyst_model=os.environ.get("STOCK_AGENT_ANALYST_MODEL")
            or legacy
            or DEFAULT_ANALYST_MODEL,
            synthesis_model=os.environ.get("STOCK_AGENT_SYNTHESIS_MODEL")
            or legacy
            or DEFAULT_SYNTHESIS_MODEL,
        )

    def model_for(self, role: LLMRole) -> str:
        return self.analyst_model if role == "analyst" else self.synthesis_model


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


@dataclass(frozen=True)
class ProviderOutput:
    content: str
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    reported_model: str | None = None


@dataclass(frozen=True)
class ProviderAttempt:
    provider: Provider
    status: Literal["success", "skipped", "empty", "error", "timeout"]
    latency_ms: int
    reason: str | None = None
    error_type: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    content: str | None
    provider: Provider | None
    model: str
    role: LLMRole
    status: Literal["success", "disabled", "unavailable"] = "success"
    latency_ms: int = 0
    usage: Usage = field(default_factory=Usage)
    cost_usd: float | None = None
    reported_model: str | None = None
    attempts: tuple[ProviderAttempt, ...] = ()


def resolve_model(
    role: LLMRole,
    *,
    explicit_model: str | None = None,
    config: ModelConfig | None = None,
) -> str:
    if explicit_model:
        return explicit_model
    return (config or ModelConfig.from_env()).model_for(role)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def llm_disabled() -> bool:
    return _env_truthy("STOCK_AGENT_NO_LLM")


def _nonnegative_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _usage_from_message(message: object) -> Usage:
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        details = usage.get("input_token_details") or {}
        return Usage(
            input_tokens=_nonnegative_int(usage.get("input_tokens")),
            output_tokens=_nonnegative_int(usage.get("output_tokens")),
            cache_read_input_tokens=_nonnegative_int(details.get("cache_read")),
            cache_creation_input_tokens=_nonnegative_int(details.get("cache_creation")),
        )
    metadata = getattr(message, "response_metadata", None) or {}
    raw = metadata.get("usage") or metadata.get("token_usage") or {}
    regular = _nonnegative_int(raw.get("input_tokens"))
    cache_read = _nonnegative_int(raw.get("cache_read_input_tokens"))
    cache_creation = _nonnegative_int(raw.get("cache_creation_input_tokens"))
    input_tokens = (
        regular + (cache_read or 0) + (cache_creation or 0)
        if regular is not None
        else None
    )
    return Usage(
        input_tokens=input_tokens,
        output_tokens=_nonnegative_int(raw.get("output_tokens")),
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_creation,
    )


def _api(prompt: str, model_name: str) -> ProviderOutput:
    from langchain_anthropic import ChatAnthropic

    message = ChatAnthropic(model=model_name).invoke(prompt)
    content = message.content if isinstance(message.content, str) else ""
    metadata = getattr(message, "response_metadata", None) or {}
    return ProviderOutput(
        content=content,
        usage=_usage_from_message(message),
        reported_model=metadata.get("model_name") or metadata.get("model"),
    )


def _parse_cli_output(raw: str, requested_model: str | None = None) -> ProviderOutput:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return ProviderOutput(content=raw.strip())
    candidates = payload if isinstance(payload, list) else [payload]
    result = next(
        (
            item
            for item in reversed(candidates)
            if isinstance(item, dict) and item.get("type") == "result"
        ),
        None,
    )
    if result is None:
        return ProviderOutput(content="")
    usage = result.get("usage") or {}
    model_usage = result.get("modelUsage") or {}
    reported_model = None
    if requested_model:
        if requested_model in model_usage:
            reported_model = requested_model
        else:
            reported_model = next(
                (
                    name
                    for name, details in model_usage.items()
                    if details.get("canonicalModel") == requested_model
                ),
                None,
            )
    if reported_model is None and model_usage:
        reported_model = max(
            model_usage,
            key=lambda name: float(model_usage[name].get("costUSD") or 0),
        )
    return ProviderOutput(
        content=result.get("result", "") if isinstance(result.get("result"), str) else "",
        usage=Usage(
            input_tokens=_nonnegative_int(usage.get("input_tokens")),
            output_tokens=_nonnegative_int(usage.get("output_tokens")),
            cache_read_input_tokens=_nonnegative_int(usage.get("cache_read_input_tokens")),
            cache_creation_input_tokens=_nonnegative_int(
                usage.get("cache_creation_input_tokens")
            ),
        ),
        cost_usd=float(result["total_cost_usd"])
        if isinstance(result.get("total_cost_usd"), int | float)
        else None,
        reported_model=reported_model,
    )


def _cli(prompt: str, timeout: int, model_name: str) -> ProviderOutput:
    argv = [
        "claude",
        "--print",
        "--tools=",
        "--no-session-persistence",
        "--output-format",
        "json",
        "--setting-sources",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--system-prompt",
        "You are a text generator. Follow the supplied prompt without using tools.",
        "--model",
        model_name,
    ]
    with tempfile.TemporaryDirectory(prefix="stock-agent-llm-") as workdir:
        proc = subprocess.run(
            argv,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            cwd=workdir,
        )
    if proc.returncode != 0:
        raise RuntimeError("claude_cli_nonzero_exit")
    return _parse_cli_output(proc.stdout, requested_model=model_name)


def _attempt(
    provider: Provider,
    call,
) -> tuple[ProviderOutput | None, ProviderAttempt]:
    started = time.perf_counter()
    try:
        output = call()
    except subprocess.TimeoutExpired:
        status, output, error_type = "timeout", None, "TimeoutExpired"
    except Exception as exc:  # noqa: BLE001 - stable sanitized trace at provider boundary.
        status, output, error_type = "error", None, type(exc).__name__
    else:
        if isinstance(output, str):
            output = ProviderOutput(content=output)
        status = "success" if output and output.content.strip() else "empty"
        error_type = None
    latency_ms = round((time.perf_counter() - started) * 1000)
    return output, ProviderAttempt(provider, status, latency_ms, error_type=error_type)


def generate_result(
    prompt: str,
    *,
    role: LLMRole = "synthesis",
    timeout: int = 180,
    explicit_model: str | None = None,
    config: ModelConfig | None = None,
) -> GenerationResult:
    model_name = resolve_model(role, explicit_model=explicit_model, config=config)
    if llm_disabled():
        return GenerationResult(None, None, model_name, role, status="disabled")

    attempts: list[ProviderAttempt] = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        output, attempt = _attempt("anthropic_api", lambda: _api(prompt, model_name))
        attempts.append(attempt)
        if output and attempt.status == "success":
            return GenerationResult(
                output.content,
                "anthropic_api",
                model_name,
                role,
                latency_ms=sum(item.latency_ms for item in attempts),
                usage=output.usage,
                cost_usd=output.cost_usd,
                reported_model=output.reported_model,
                attempts=tuple(attempts),
            )
    else:
        attempts.append(ProviderAttempt("anthropic_api", "skipped", 0, reason="no_credentials"))

    if shutil.which("claude") is not None:
        output, attempt = _attempt("claude_cli", lambda: _cli(prompt, timeout, model_name))
        attempts.append(attempt)
        if output and attempt.status == "success":
            return GenerationResult(
                output.content,
                "claude_cli",
                model_name,
                role,
                latency_ms=sum(item.latency_ms for item in attempts),
                usage=output.usage,
                cost_usd=output.cost_usd,
                reported_model=output.reported_model,
                attempts=tuple(attempts),
            )
    else:
        attempts.append(ProviderAttempt("claude_cli", "skipped", 0, reason="not_installed"))
    return GenerationResult(
        None,
        None,
        model_name,
        role,
        status="unavailable",
        latency_ms=sum(item.latency_ms for item in attempts),
        attempts=tuple(attempts),
    )


def generate(
    prompt: str,
    timeout: int = 180,
    *,
    role: LLMRole = "synthesis",
    explicit_model: str | None = None,
    config: ModelConfig | None = None,
) -> str | None:
    result = generate_result(
        prompt,
        role=role,
        timeout=timeout,
        explicit_model=explicit_model,
        config=config,
    )
    return result.content
