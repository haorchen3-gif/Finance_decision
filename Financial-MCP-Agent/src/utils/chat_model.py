"""Helpers for OpenAI-compatible LangChain chat models."""

from typing import Any

from langchain_openai import ChatOpenAI


def create_chat_model(
    *,
    model: str,
    api_key: str,
    base_url: str,
    **kwargs: Any,
) -> ChatOpenAI:
    """Create a chat model with provider-specific compatibility settings.

    DeepSeek V4 enables thinking by default.  This project uses multi-turn tool
    calls, while the pinned LangChain version does not preserve DeepSeek's
    ``reasoning_content`` field across every tool-call turn.  Disabling thinking
    keeps the OpenAI-compatible ReAct workflow stable.
    """

    if "api.deepseek.com" in base_url.lower():
        extra_body = dict(kwargs.pop("extra_body", {}) or {})
        extra_body.setdefault("thinking", {"type": "disabled"})
        kwargs["extra_body"] = extra_body

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        **kwargs,
    )
