"""Single entrypoint and resume helper for the newsletter graph."""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from newsletter_agent.graph import build_graph


def compile_newsletter_graph(
    checkpointer: MemorySaver | None = None,
) -> tuple[CompiledStateGraph, MemorySaver]:
    """Compile graph with a shared checkpointer (required for human-in-the-loop interrupts)."""
    cp = checkpointer or MemorySaver()
    graph = build_graph(cp)
    return graph, cp


def run_newsletter_agent(
    goal: str,
    *,
    human_in_the_loop: bool = False,
    thread_id: str = "default",
    checkpointer: MemorySaver | None = None,
    graph: CompiledStateGraph | None = None,
) -> dict[str, Any]:
    """Run the full newsletter pipeline until completion or human interrupt.

    Autonomous mode typically finishes in one call. Human-in-the-loop pauses once before critique;
    use :func:`resume_newsletter_agent` with the same ``graph``, ``checkpointer``, and ``thread_id``.
    """
    load_dotenv()
    provider = os.environ.get("LLM_PROVIDER", "openrouter").strip().lower()
    if provider == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is not set (see .env.example)")
    if provider == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set")
    if provider == "claude" and not os.environ.get("CLAUDE_API_KEY"):
        raise RuntimeError("CLAUDE_API_KEY is not set")
    if not os.environ.get("TAVILY_API_KEY"):
        raise RuntimeError("TAVILY_API_KEY is not set (see .env.example)")

    if graph is None:
        graph, cp = compile_newsletter_graph(checkpointer)
    else:
        if checkpointer is None:
            raise ValueError(
                "When reusing ``graph``, pass the same ``checkpointer`` instance used to compile it."
            )
        cp = checkpointer

    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    initial: dict[str, Any] = {
        "goal": goal,
        "human_in_the_loop": human_in_the_loop,
        "revision_count": 0,
        "phase_log": [],
    }

    result = graph.invoke(initial, config)

    out: dict[str, Any] = {
        "thread_id": thread_id,
        "checkpointer": cp,
        "graph": graph,
        "values": result,
    }

    interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
    if interrupts:
        out["status"] = "interrupted"
        out["interrupt"] = interrupts
    else:
        out["status"] = "completed"

    return out


def resume_newsletter_agent(
    graph: CompiledStateGraph,
    resume_value: Any,
    *,
    thread_id: str = "default",
) -> dict[str, Any]:
    """Continue after a human-in-the-loop interrupt. ``resume_value`` is passed to ``interrupt()``."""
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(Command(resume=resume_value), config)
    out: dict[str, Any] = {
        "thread_id": thread_id,
        "graph": graph,
        "values": result,
    }
    interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
    if interrupts:
        out["status"] = "interrupted"
        out["interrupt"] = interrupts
    else:
        out["status"] = "completed"
    return out


def format_email_preview(state_values: dict[str, Any]) -> str:
    """Simulated email: subject plus a short body preview for console/UI."""
    subject = state_values.get("subject") or "(no subject yet)"
    body = state_values.get("draft_html") or ""
    clip = body[:2000] + ("…" if len(body) > 2000 else "")
    return f"Subject: {subject}\n\n{clip}"
