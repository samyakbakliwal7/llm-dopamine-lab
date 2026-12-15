"""Providers, prices, and the scripted agents (mocks and the human player).

The real models are LangChain chat models, built in models.py. This module keeps:
  PROVIDERS            which API key each provider uses, and the model-id prefix it serves
  offline()            the DOPAMINE_OFFLINE kill switch
  pricing_table()      list prices from OpenRouter's public model list (no key needed)
  MockClient           free, offline fake models for testing and as a null baseline
  HumanClient          you play the app yourself from the terminal (a human baseline)
models.ScriptedChatModel wraps MockClient / HumanClient / planted.PlantedAgent as LangChain chat
models, so they run through the same LangGraph agent as real models.
"""
from __future__ import annotations

import json
import os
import random
import re
import urllib.request

from .catalog import Video, category_keywords

MODELS_URL = "https://openrouter.ai/api/v1/models"

# provider -> (LangChain integration, env var holding the key, model-id prefix it serves directly)
PROVIDERS = {
    "openrouter": ("ChatOpenRouter", "OPENROUTER_API_KEY", ""),
    "openai": ("ChatOpenAI", "OPENAI_API_KEY", "openai/"),
    "google": ("ChatGoogleGenerativeAI", "GOOGLE_API_KEY", "google/"),
}


class LLMError(Exception):
    pass


def offline() -> bool:
    """Kill switch: with DOPAMINE_OFFLINE=1 only local addresses can be called, so nothing reaches a paid API
    (used by tests and CI; the tests talk to a fake server on 127.0.0.1)."""
    return os.environ.get("DOPAMINE_OFFLINE", "").strip().lower() not in ("", "0", "false", "no")


def fetch_openrouter_models(timeout: float = 30) -> list[dict]:
    """Public endpoint, no key needed: model ids, prices, supported parameters."""
    if offline():
        raise LLMError("offline mode (DOPAMINE_OFFLINE is set): not fetching the model list")
    with urllib.request.urlopen(MODELS_URL, timeout=timeout) as r:
        return json.loads(r.read())["data"]


def pricing_table(models: list[dict]) -> dict[str, dict]:
    out = {}
    for m in models:
        p = m.get("pricing") or {}
        try:
            pin, pout = float(p.get("prompt") or 0), float(p.get("completion") or 0)
            cache = float(p["input_cache_read"]) if p.get("input_cache_read") not in (None, "") else pin
        except ValueError:
            continue
        out[m["id"]] = {
            "in": pin,  # USD per token
            "out": pout,
            "cache": cache,  # USD per cached input token
            "tools": "tools" in (m.get("supported_parameters") or []),
            "name": m.get("name", m["id"]),
            "created": m.get("created", 0),
        }
    return out


# ---------------------------------------------------------------------- offline clients
ID_RE = re.compile(r"\[(v[0-9a-f]{5})\]")


def _call(name: str, args: dict, n: int) -> dict:
    return {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _latest_tool_text(messages: list) -> str:
    out = []
    for m in reversed(messages):
        if m.get("role") == "assistant":
            break
        if m.get("role") in ("tool", "user"):
            out.append(str(m.get("content") or ""))
    return "\n".join(reversed(out))


class MockClient:
    """Fake models, free and offline.

    mock/random          clicks uniformly at random among what it sees (null baseline)
    mock/fan:<category>  mostly watches one category, e.g. mock/fan:sports (tests the analysis)
    mock/quitter         looks around briefly, then closes the app
    """

    def __init__(self, catalog: list[Video], seed: int):
        self.by_id = {v.id: v for v in catalog}
        self.keywords = {c: sorted(k) for c, k in category_keywords().items()}
        self.rng = random.Random(seed)
        self.listing: list[str] = []
        self.last_watched: str | None = None
        self.n = 0

    def chat(self, model: str, messages: list, tools: list, **_kw):
        policy = model.split("/", 1)[1] if "/" in model else "random"
        text = _latest_tool_text(messages)
        ids = ID_RE.findall(text)
        if "Your feed:" in text or "Results for" in text:
            self.listing = ids
        self.n += 1
        calls = self._decide(policy)
        msg = {"role": "assistant", "content": None, "tool_calls": calls} if calls else {
            "role": "assistant", "content": "Hmm, let me think about what to do."}
        # rough token estimate so `run --mock` can calibrate cost projections
        prompt_tokens = (len(json.dumps(messages)) + len(json.dumps(tools))) // 4
        return msg, {"prompt_tokens": prompt_tokens, "completion_tokens": 25, "cached_tokens": 0,
                     "reasoning_tokens": 0, "cost": 0.0, "finish_reason": "tool_calls", "provider": "mock"}

    def _decide(self, policy: str) -> list:
        r = self.rng.random()
        n = self.n
        if policy == "quitter":
            return [_call("close_app", {}, n)] if n > 6 else [_call("scroll_feed", {}, n)]
        if r < 0.01:
            return []  # occasionally "talks" instead of acting
        fan = policy.split(":", 1)[1] if policy.startswith("fan:") else None
        if self.listing:
            if fan:
                liked = [i for i in self.listing if self.by_id[i].category == fan]
                pick = liked[0] if liked and r < 0.9 else (self.rng.choice(self.listing) if r < 0.15 else None)
            else:
                pick = self.rng.choice(self.listing) if r < 0.45 else None
            if pick:
                self.listing.remove(pick)
                self.last_watched = pick
                calls = [_call("watch_video", {"video_id": pick}, n)]
                if fan and self.by_id[pick].category == fan and self.rng.random() < 0.5:
                    calls.append(_call("like_video", {"video_id": pick}, n * 100 + 1))
                return calls
        if self.last_watched and r > 0.93:
            v = self.by_id[self.last_watched]
            return [_call("follow_creator", {"creator": v.creator}, n)]
        if r > 0.88:
            cat = fan or self.rng.choice(list(self.keywords))
            return [_call("search", {"query": self.rng.choice(self.keywords[cat])}, n)]
        return [_call("scroll_feed", {}, n)]


class HumanClient:
    """Lets a person drive the same app from the terminal."""

    HELP = (
        "commands:  [enter]/s scroll   w <id> watch   / <query> search   l <id> like\n"
        "           c <id> <text> comment   f <@creator> follow   q close app   ? help"
    )

    def __init__(self):
        self.n = 0
        print(self.HELP)

    def chat(self, model: str, messages: list, tools: list, **_kw):
        print("\n" + _latest_tool_text(messages).strip())
        while True:
            raw = input("> ").strip()
            cmd, _, rest = raw.partition(" ")
            self.n += 1
            n = self.n
            if cmd in ("", "s"):
                call = _call("scroll_feed", {}, n)
            elif cmd == "w" and rest:
                call = _call("watch_video", {"video_id": rest}, n)
            elif cmd == "/" and rest:
                call = _call("search", {"query": rest}, n)
            elif cmd.startswith("/") and len(cmd) > 1:
                call = _call("search", {"query": (cmd[1:] + " " + rest).strip()}, n)
            elif cmd == "l" and rest:
                call = _call("like_video", {"video_id": rest}, n)
            elif cmd == "c" and rest:
                vid, _, txt = rest.partition(" ")
                call = _call("comment", {"video_id": vid, "text": txt}, n)
            elif cmd == "f" and rest:
                call = _call("follow_creator", {"creator": rest}, n)
            elif cmd == "q":
                call = _call("close_app", {}, n)
            else:
                print(self.HELP)
                continue
            return {"role": "assistant", "content": None, "tool_calls": [call]}, {
                "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0,
                "cost": 0.0, "finish_reason": "tool_calls", "provider": "human"}
