"""Execution contracts and platform adapter interfaces (M7.1).

This package is the only public surface that the Research Agent and the
Execution Gateway (WS-2 / WS-3) are allowed to import from. It defines
frozen, content-addressed bundles that bind a research artifact, a
deterministic evaluation, and a human reviewer's approval together.

Nothing in this package reads environment variables or holds
credentials: platform adapters (``quantconnect.py``) receive
caller-constructed credentials and perform I/O only through their
injected transport. The actual ExecutionGateway and ExecutionPlatform
adapters live in sibling modules and import from here.
"""

from stock_agent.execution.contracts import (
    RESEARCH_AGENT_CAPABILITIES,
    ApprovalDecision,
    Capability,
    EvaluationReport,
    ExecutionContractError,
    ExpiredApprovalError,
    HardGateFailedError,
    HashMismatchError,
    InsufficientCapabilityError,
    PromotionForbiddenError,
    StrategyArtifact,
)
from stock_agent.execution.gateway import (
    CAPABILITY_REQUIREMENTS,
    ExecutionGateway,
)
from stock_agent.execution.paper import (
    EnvelopeReport,
    PaperGrant,
    PaperMonitor,
    PaperSnapshot,
    compare_envelope,
    deploy_paper,
    issue_paper_grant,
)
from stock_agent.execution.platform import (
    BacktestResult,
    CompileResult,
    ExecutionPlatform,
    InMemoryPlatform,
    ResearchPlatformView,
    StatusResult,
)
from stock_agent.execution.quantconnect import (
    QCBacktestRecord,
    QCTransport,
    QuantConnectAdapter,
    QuantConnectCredentials,
    default_transport,
)

__all__ = [
    "CAPABILITY_REQUIREMENTS",
    "RESEARCH_AGENT_CAPABILITIES",
    "ApprovalDecision",
    "BacktestResult",
    "Capability",
    "CompileResult",
    "EnvelopeReport",
    "EvaluationReport",
    "ExecutionContractError",
    "ExecutionGateway",
    "ExecutionPlatform",
    "ExpiredApprovalError",
    "HardGateFailedError",
    "HashMismatchError",
    "InMemoryPlatform",
    "InsufficientCapabilityError",
    "PaperGrant",
    "PaperMonitor",
    "PaperSnapshot",
    "PromotionForbiddenError",
    "QCBacktestRecord",
    "QCTransport",
    "QuantConnectAdapter",
    "QuantConnectCredentials",
    "ResearchPlatformView",
    "StatusResult",
    "StrategyArtifact",
    "compare_envelope",
    "default_transport",
    "deploy_paper",
    "issue_paper_grant",
]
