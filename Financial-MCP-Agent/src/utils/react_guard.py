"""Safety guards shared by the tool-calling analysis agents."""

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage


class DataSourceUnavailableError(RuntimeError):
    """Raised when retrying tools cannot recover from a data-source outage."""


class IncompleteAnalysisError(RuntimeError):
    """Raised when a ReAct run ends without a usable analyst response."""


_FATAL_DATA_SOURCE_MARKERS = (
    "could not connect to data source",
    "baostock login failed",
    "data source unavailable",
    "not logged in",
    "connection refused",
    "network is unreachable",
)

_INCOMPLETE_ANALYSIS_MARKERS = (
    "no analysis generated",
    "sorry, need more steps",
    "need more steps to process",
)


def validate_analysis_output(output: Any, agent_name: str) -> str:
    """Reject LangGraph recursion placeholders instead of logging success."""

    text = str(output or "").strip()
    lowered = text.lower()
    if not text or any(marker in lowered for marker in _INCOMPLETE_ANALYSIS_MARKERS):
        raise IncompleteAnalysisError(
            f"{agent_name} 未生成完整分析，已拒绝将占位回复标记为成功"
        )
    return text


def fail_fast_react_prompt(state: dict[str, Any]):
    """Stop ReAct before another LLM call after a fatal tool response.

    MCP tools return provider failures as normal ``ToolMessage`` content.  If
    those messages are passed back to the model unchanged, the model can spend
    many rounds trying equivalent tools.  A login or connection failure is not
    recoverable by changing tool arguments, so stop immediately instead.
    """

    messages = state.get("messages", [])
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            break
        if not isinstance(message, ToolMessage):
            continue

        text = str(message.content)
        lowered = text.lower()
        if (
            "用户未登录" in text
            or "服务器连接失败" in text
            or "网络接收错误" in text
            or any(marker in lowered for marker in _FATAL_DATA_SOURCE_MARKERS)
        ):
            raise DataSourceUnavailableError(
                "Baostock 数据源不可用，已停止后续工具调用"
            )

    return messages
