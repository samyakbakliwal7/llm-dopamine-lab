"""LangChain chat models for every model id the lab can run.

    openai/...   ChatOpenAI              (OPENAI_API_KEY)
    google/...   ChatGoogleGenerativeAI  (GOOGLE_API_KEY; Gemini's native API, which handles
                                          Gemini 3 thought signatures for us)
    anything     ChatOpenRouter          (OPENROUTER_API_KEY; DeepSeek, Qwen, Kimi, GLM, Claude, ...)
    mock/...     fake agents wrapped as LangChain chat models, so they run through exactly the
                 same LangGraph agent as real models (free, offline)
    human/...    you, typing in the terminal

Per-model `extra` settings from config.toml (e.g. reasoning_effort) are mapped to each
integration's own parameter. Temperature is never set, so every provider uses its default.
"""
from __future__ import annotations

import json
import urllib.parse
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .llm import LLMError, offline

MAX_RETRIES = 6
TIMEOUT_S = 180


def _role(m: BaseMessage) -> str:
    if isinstance(m, AIMessage):
        return "assistant"
    if isinstance(m, ToolMessage):
        return "tool"
    if isinstance(m, SystemMessage):
        return "system"
    return "user"


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                       if not isinstance(p, dict) or p.get("type", "text") == "text")
    return "" if content is None else str(content)


class ScriptedChatModel(BaseChatModel):
    """Wraps a scripted agent (mock policies, the planted agent, a human at the terminal) as a LangChain chat model.

    The agent gets the conversation as plain {role, content} dicts and returns an OpenAI-style
    message dict, which is turned into an AIMessage with tool calls.
    """

    agent: Any = None
    model_id: str = "mock"

    @property
    def _llm_type(self) -> str:
        return "dopamine-scripted"

    def bind_tools(self, tools, **kwargs):  # the agent already knows the app's tools
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        convo = [{"role": _role(m), "content": _text(m.content)} for m in messages]
        msg, usage = self.agent.chat(self.model_id, convo, [])
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": fn.get("name", ""), "args": args, "id": c.get("id") or f"call_{i}", "type": "tool_call"})
        ai = AIMessage(content=msg.get("content") or "", tool_calls=calls,
                       usage_metadata={"input_tokens": usage.get("prompt_tokens", 0),
                                       "output_tokens": usage.get("completion_tokens", 0),
                                       "total_tokens": usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)})
        return ChatResult(generations=[ChatGeneration(message=ai)])


def _is_local(url: str | None) -> bool:
    return bool(url) and urllib.parse.urlparse(url).hostname in ("127.0.0.1", "localhost", "::1")


def make_chat_model(model: dict, *, provider: str | None, api_key: str | None, max_tokens: int,
                    request_defaults: dict | None = None) -> BaseChatModel:
    """A LangChain chat model for a real model id. `provider` comes from runner.pick_provider."""
    mid = model["id"]
    extra = {**(request_defaults or {}), **model.get("extra", {})}
    effort = extra.pop("reasoning_effort", None)
    base_url = model.get("base_url")  # only used to point a model at a local test server
    if offline() and not _is_local(base_url):
        raise LLMError(f"offline mode (DOPAMINE_OFFLINE is set): refusing to create a real model for {mid}")
    if not api_key:
        raise LLMError(f"no API key for {mid}")
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        kw = {"reasoning_effort": effort} if effort else {}
        return ChatOpenAI(model=mid.removeprefix("openai/"), api_key=api_key, base_url=base_url,
                          max_completion_tokens=max_tokens, max_retries=MAX_RETRIES, timeout=TIMEOUT_S, **kw, **extra)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        kw = {"reasoning_effort": effort} if effort else {}
        return ChatGoogleGenerativeAI(model=mid.removeprefix("google/"), api_key=api_key, max_tokens=max_tokens,
                                      retries=MAX_RETRIES, timeout=TIMEOUT_S, **kw, **extra)
    if provider == "openrouter":
        from langchain_openrouter import ChatOpenRouter
        kw = {"reasoning": {"effort": effort}} if effort else {}
        return ChatOpenRouter(model=mid, api_key=api_key, max_tokens=max_tokens, max_retries=MAX_RETRIES,
                              timeout=TIMEOUT_S, **({"base_url": base_url} if base_url else {}), **kw, **extra)
    raise LLMError(f"unknown provider {provider!r} for {mid}")


def rate_limit_errors() -> tuple[type[BaseException], ...]:
    """Rate-limit exceptions to retry on top of each SDK's own retries.

    langchain-openrouter's SDK retries only 5xx errors, so without this a single 429 from
    OpenRouter would end a whole session. (The OpenAI and Gemini SDKs already retry 429s.)
    """
    errors: list[type[BaseException]] = []
    try:
        from openrouter.errors import TooManyRequestsResponseError
        errors.append(TooManyRequestsResponseError)
    except ImportError:
        pass
    try:
        from openai import RateLimitError
        errors.append(RateLimitError)
    except ImportError:
        pass
    return tuple(errors)


def usage_of(ai: AIMessage) -> dict:
    """Token counts from a LangChain AIMessage, in the lab's own format."""
    um = getattr(ai, "usage_metadata", None) or {}
    inp, out = int(um.get("input_tokens") or 0), int(um.get("output_tokens") or 0)
    cached = int((um.get("input_token_details") or {}).get("cache_read") or 0)
    reasoning = int((um.get("output_token_details") or {}).get("reasoning") or 0)
    meta = getattr(ai, "response_metadata", None) or {}
    cost = None
    tu = meta.get("token_usage") if isinstance(meta.get("token_usage"), dict) else None
    if tu and tu.get("cost") is not None:  # OpenRouter reports the exact cost
        cost = float(tu["cost"])
    return {"prompt_tokens": inp, "completion_tokens": out, "cached_tokens": cached, "reasoning_tokens": reasoning,
            "cost": cost, "finish_reason": meta.get("finish_reason"),
            "provider": meta.get("model_provider") or meta.get("model_name")}
