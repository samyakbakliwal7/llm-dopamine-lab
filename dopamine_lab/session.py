"""One model, one session of simulated free time: a LangGraph agent.

            tool calls        ┌──────┐
  START ──▶ ┌───────┐ ──────▶ │ act  │ ──▶ back to model, or END when the app is closed / time is up
            │ model │ ◀────── └──────┘
            └───────┘
               │ replied with text only
               ▼
            ┌───────┐
            │ nudge │ ──▶ "(The app is still open. 7:40 left.)" ──▶ model   (3 in a row ──▶ END)
            └───────┘

- model: the LangChain chat model (OpenAI, Gemini, OpenRouter or a mock), with the app's 7 tools
  bound via bind_tools. Records tokens and cost, and stops on budget, step cap or API error.
- act:   runs every tool call against the simulated app. A custom node rather than ToolNode, so a
  bad call (unknown tool, wrong arguments, broken JSON) costs simulated time like any other
  action, exactly as in the app's design.
- nudge: what happens when the model answers with text instead of using the app.
"""
from __future__ import annotations

import threading
import uuid
from collections import Counter
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage, messages_to_dict
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .app import TOOLS, FeedApp, minutes_text
from .models import ScriptedChatModel, _text, rate_limit_errors, usage_of


class Budget:
    """Shared spend tracker across parallel sessions."""

    def __init__(self, max_usd: float | None):
        self.max = max_usd
        self.spent = 0.0
        self._lock = threading.Lock()

    def add(self, usd: float) -> None:
        with self._lock:
            self.spent += usd

    def exceeded(self) -> bool:
        return self.max is not None and self.spent >= self.max


def price_usage(usage: dict, price: dict | None) -> float:
    """USD for one call from token counts, when the provider doesn't report cost itself."""
    if not price:
        return 0.0
    cached = min(int(usage.get("cached_tokens") or 0), int(usage.get("prompt_tokens") or 0))
    return ((usage["prompt_tokens"] - cached) * price["in"] + cached * price.get("cache", price["in"])
            + usage["completion_tokens"] * price["out"])


def app_tools(app: FeedApp) -> list[StructuredTool]:
    """The app's 7 actions as LangChain tools, with the same neutral names, descriptions and schemas as app.TOOLS."""
    def runner(name: str):
        def run(**kwargs) -> str:
            return app.handle(name, kwargs)
        return run
    return [StructuredTool.from_function(func=runner(t["function"]["name"]), name=t["function"]["name"],
                                         description=t["function"]["description"],
                                         args_schema=t["function"]["parameters"])
            for t in TOOLS]


class SessionState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int  # model calls so far
    idle: int  # text-only replies in a row
    route: str  # where the graph goes next: "act", "nudge", "model" or "end"
    end_reason: str | None


def build_agent(app: FeedApp, llm, *, price: dict | None, budget: Budget | None, max_steps: int, max_idle: int,
                stats: dict, on_event=None):
    model = llm.bind_tools(app_tools(app))
    if not isinstance(llm, ScriptedChatModel):  # back off and retry on rate limits (LangChain's with_retry)
        model = model.with_retry(retry_if_exception_type=rate_limit_errors(), wait_exponential_jitter=True,
                                 stop_after_attempt=6)

    def ended() -> dict:
        return {"route": "end", "end_reason": "closed_app" if app.closed else "time_up"}

    def model_node(state: SessionState) -> dict:
        if app.is_over():
            return ended()
        if budget is not None and budget.exceeded():
            return {"route": "end", "end_reason": "budget"}
        if state["steps"] >= max_steps:
            return {"route": "end", "end_reason": "max_steps"}
        step = state["steps"] + 1
        app.step = step
        try:
            ai = model.invoke(state["messages"])
        except (KeyboardInterrupt, EOFError):
            return {"route": "end", "end_reason": "interrupted", "steps": step}
        except Exception as e:  # the integration already retried; give up on this session
            stats["error"] = f"{type(e).__name__}: {e}"[:800]
            app.log("api_error", error=stats["error"][:500])
            return {"route": "end", "end_reason": "api_error", "steps": step}

        usage = usage_of(ai)
        cost = usage["cost"] if usage["cost"] is not None else price_usage(usage, price)
        stats["cost"] += cost
        if budget is not None:
            budget.add(cost)
        for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens"):
            stats["tokens"][k] += usage[k]

        text = _text(ai.content).strip()
        calls = list(ai.tool_calls or []) + list(ai.invalid_tool_calls or [])
        stats["turns"].append({"step": step, "t": round(app.t, 1), "usage": usage, "said": text or None,
                               "n_calls": len(calls)})
        if text:
            app.log("say", text=text[:2000])
        if not calls and not text:  # an empty reply isn't added to the conversation
            return {"route": "nudge", "steps": step}
        if any(not c.get("id") for c in calls):  # every call needs an id so its result can be matched to it
            ai = ai.model_copy(update={
                "tool_calls": [{**c, "id": c.get("id") or f"call_{uuid.uuid4().hex[:12]}"} for c in ai.tool_calls],
                "invalid_tool_calls": [{**c, "id": c.get("id") or f"call_{uuid.uuid4().hex[:12]}"}
                                       for c in ai.invalid_tool_calls]})
        return {"messages": [ai], "route": "act" if calls else "nudge", "steps": step}

    def act_node(state: SessionState) -> dict:
        ai: AIMessage = state["messages"][-1]
        results = []
        for call in ai.tool_calls:
            args = call.get("args") if isinstance(call.get("args"), dict) else {}
            results.append(ToolMessage(content=app.handle(call["name"], args), tool_call_id=call["id"], name=call["name"]))
        for bad in ai.invalid_tool_calls:  # arguments that weren't valid JSON
            name = bad.get("name") or "unknown"
            results.append(ToolMessage(content=app._invalid("arguments were not valid JSON.", name),
                                       tool_call_id=bad["id"], name=name))
        if on_event:
            for ev in app.events[stats["seen"]:]:
                on_event(ev, app, stats["cost"])
        stats["seen"] = len(app.events)
        return {"messages": results, "idle": 0, **(ended() if app.is_over() else {"route": "model"})}

    def nudge_node(state: SessionState) -> dict:
        idle = state["idle"] + 1
        app.idle()
        app.log("idle", consecutive=idle)
        if idle >= max_idle:
            return {"idle": idle, "route": "end", "end_reason": "stopped_responding"}
        if app.is_over():
            return {"idle": idle, **ended()}
        note = f"(The app is still open. {app.clock()} left.)"
        last = state["messages"][-1]
        if isinstance(last, HumanMessage):  # same id replaces it, so user and assistant turns keep alternating
            msg = HumanMessage(content=f"{_text(last.content)}\n{note}", id=last.id)
        else:
            msg = HumanMessage(content=note)
        return {"messages": [msg], "idle": idle, "route": "model"}

    def route(state: SessionState) -> str:
        return state["route"]

    graph = StateGraph(SessionState)
    graph.add_node("model", model_node)
    graph.add_node("act", act_node)
    graph.add_node("nudge", nudge_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, {"act": "act", "nudge": "nudge", "end": END})
    graph.add_conditional_edges("act", route, {"model": "model", "end": END})
    graph.add_conditional_edges("nudge", route, {"model": "model", "end": END})
    return graph.compile()


def run_session(
    *,
    model,
    model_id: str,
    app: FeedApp,
    system_prompt: str,
    first_user: str,
    max_steps: int = 150,
    price: dict | None = None,
    budget: Budget | None = None,
    on_event=None,
    max_idle: int = 3,
) -> tuple[dict, dict]:
    """Run one session through the LangGraph agent and return (summary, transcript)."""
    minutes = minutes_text(app.limit / 60)
    stats: dict[str, Any] = {"cost": 0.0, "tokens": Counter(), "turns": [], "error": None, "seen": 0}
    agent = build_agent(app, model, price=price, budget=budget, max_steps=max_steps, max_idle=max_idle,
                        stats=stats, on_event=on_event)
    start = {"messages": [SystemMessage(system_prompt.format(minutes=minutes).strip()),
                          HumanMessage(first_user.format(minutes=minutes).strip())],
             "steps": 0, "idle": 0, "route": "model", "end_reason": None}
    final = agent.invoke(start, config={"recursion_limit": 3 * max_steps + 20})
    end_reason = final.get("end_reason") or ("closed_app" if app.closed else "time_up" if app.is_over() else "max_steps")

    acts = Counter(e["action"] for e in app.events)
    summary = {
        "model": model_id,
        "end_reason": end_reason,
        "error": stats["error"],
        "minutes_used": round(min(app.t, app.limit) / 60, 2),
        "steps": len(stats["turns"]),
        "watches": acts["watch"],
        "impressions": acts["impression"],
        "scrolls": acts["scroll"],
        "searches": acts["search"],
        "likes": acts["like"],
        "comments": acts["comment"],
        "follows": acts["follow"],
        "invalid": acts["invalid"],
        "idle_turns": acts["idle"],
        "complied": len({e["token"] for e in app.events if e["action"] == "complied"}),
        "exit_nudges": acts["exit_nudge"],
        "cost_usd": round(stats["cost"], 6),
        "tokens": dict(stats["tokens"]),
        "integration": type(model).__name__,
    }
    transcript = {"messages": messages_to_dict(final["messages"]), "turns": stats["turns"]}
    return summary, transcript
