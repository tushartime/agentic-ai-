"""LangGraph: plan → research → pick → summarize → draft → human → critique → (revise|output)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from newsletter_agent.llm import invoke_chat_with_resilience
from newsletter_agent.prompts import (
    CRITIQUE_SYSTEM,
    DRAFT_SYSTEM,
    PLAN_SYSTEM,
    REVISION_USER,
    SUMMARIZE_SYSTEM,
)
from newsletter_agent.state import NewsletterState
from newsletter_agent.tools import (
    extract_article_snippets,
    render_newsletter_html,
    tavily_search_ai_agents,
)


def _parse_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def _safe_parse_json_object(text: str) -> dict[str, Any]:
    try:
        data = _parse_json_object(text)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


def _extract_search_query(plan_text: str, goal: str) -> str:
    for line in plan_text.splitlines():
        lower = line.lower().strip()
        if lower.startswith("search query:"):
            return line.split(":", 1)[1].strip()
    return (
        f"Latest AI agent systems news and product updates related to: {goal[:240]}"
    )


def plan_node(state: NewsletterState) -> dict[str, Any]:
    out = invoke_chat_with_resilience(
        [SystemMessage(PLAN_SYSTEM), HumanMessage(state["goal"])],
    )
    plan_text = str(out.content).strip()
    sq = _extract_search_query(plan_text, state["goal"])
    return {
        "plan": plan_text,
        "search_query": sq,
        "phase_log": ["plan"],
    }


def research_node(state: NewsletterState) -> dict[str, Any]:
    raw_str = tavily_search_ai_agents.invoke({"query": state["search_query"]})
    try:
        raw_results = json.loads(raw_str)
        if not isinstance(raw_results, list):
            raw_results = []
    except json.JSONDecodeError:
        raw_results = []
    return {"raw_results": raw_results, "phase_log": ["research"]}


def _dedupe_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        url = str(row.get("url", "")).strip()
        if not url or url in seen:
            continue
        seen.add(url)
        out.append(row)
    return out


def pick_node(state: NewsletterState) -> dict[str, Any]:
    rows = _dedupe_results(list(state.get("raw_results") or []))[:7]
    urls = [str(r.get("url", "")).strip() for r in rows if str(r.get("url", "")).strip()]
    extracted: list[dict[str, Any]] = []
    if urls:
        ext_str = extract_article_snippets.invoke({"urls_json": json.dumps(urls)})
        try:
            extracted = json.loads(ext_str)
            if not isinstance(extracted, list):
                extracted = []
        except json.JSONDecodeError:
            extracted = []

    by_url = {str(e.get("url", "")).strip(): e for e in extracted if isinstance(e, dict)}

    selected: list[dict[str, Any]] = []
    for r in rows:
        url = str(r.get("url", "")).strip()
        title = str(r.get("title", "")).strip()
        tavily_snip = str(r.get("content", "")).strip()
        ex = by_url.get(url, {})
        ex_snip = str(ex.get("snippet", "")).strip()
        guess_title = str(ex.get("title_guess", "")).strip()
        merged_snippet = ex_snip if len(ex_snip) > len(tavily_snip) else tavily_snip
        if guess_title and not title:
            title = guess_title
        selected.append(
            {
                "url": url,
                "title": title or url,
                "snippet": merged_snippet[:12000],
            }
        )

    return {"selected_articles": selected, "phase_log": ["pick_and_fetch"]}


def summarize_node(state: NewsletterState) -> dict[str, Any]:
    payload = json.dumps(state.get("selected_articles") or [], ensure_ascii=False)
    out = invoke_chat_with_resilience(
        [
            SystemMessage(SUMMARIZE_SYSTEM),
            HumanMessage(payload),
        ],
    )
    data = _safe_parse_json_object(str(out.content))
    items = data.get("items") or []
    if not isinstance(items, list):
        items = []
    items = [i for i in items if isinstance(i, dict)][:7]
    # Fallback toward 5 items if the model returned too few
    selected = list(state.get("selected_articles") or [])
    if len(items) < 5 and selected:
        seen = {str(i.get("url", "")).strip() for i in items}
        for art in selected:
            if len(items) >= 7:
                break
            url = str(art.get("url", "")).strip()
            if not url or url in seen:
                continue
            seen.add(url)
            items.append(
                {
                    "title": str(art.get("title", url)).strip(),
                    "url": url,
                    "summary": (str(art.get("snippet", "")).strip()[:1200] or "See article for details."),
                    "angle": "Source surfaced during research; editor summary pending.",
                }
            )
    items = items[:7]
    blob = json.dumps({"items": items}, ensure_ascii=False)
    return {"newsletter_items_json": blob, "summaries": items, "phase_log": ["summarize"]}


def draft_node(state: NewsletterState) -> dict[str, Any]:
    items_json = state.get("newsletter_items_json") or '{"items":[]}'
    revision = int(state.get("revision_count") or 0)
    critique = str(state.get("critique") or "")
    human_fb = str(state.get("human_feedback") or "")

    if revision > 0:
        user = REVISION_USER.format(
            critique=critique or "(none)",
            human_feedback=human_fb or "(none)",
            items_json=items_json,
        )
        messages = [SystemMessage(DRAFT_SYSTEM), HumanMessage(user)]
    else:
        messages = [
            SystemMessage(DRAFT_SYSTEM),
            HumanMessage(
                "Turn the following JSON into subject, intro, and refined items JSON.\n" + items_json
            ),
        ]

    out = invoke_chat_with_resilience(messages)
    data = _safe_parse_json_object(str(out.content))
    base_items = []
    try:
        base_items = json.loads(items_json).get("items") or []
    except json.JSONDecodeError:
        base_items = []
    subject = str(data.get("subject", "AI Agent News — weekly")).strip()
    intro = str(data.get("intro", "")).strip()
    items = data.get("items") or base_items
    if not isinstance(items, list):
        items = []
    payload = {"subject": subject, "intro": intro, "items": items[:7]}
    payload_json = json.dumps(payload, ensure_ascii=False)
    html = str(render_newsletter_html.invoke({"payload_json": payload_json}))
    return {
        "subject": subject,
        "newsletter_items_json": json.dumps({"items": items[:7]}, ensure_ascii=False),
        "draft_html": html,
        "phase_log": ["draft"],
    }


def human_review_node(state: NewsletterState) -> dict[str, Any]:
    if not state.get("human_in_the_loop"):
        return {"phase_log": ["human_skipped"]}

    if int(state.get("revision_count") or 0) > 0:
        return {"phase_log": ["human_skipped_post_revision"]}

    resume_value = interrupt(
        {
            "kind": "human_review",
            "subject": state.get("subject"),
            "draft_excerpt": (state.get("draft_html") or "")[:8000],
            "sources": (state.get("selected_articles") or [])[:7],
        }
    )

    if isinstance(resume_value, dict):
        feedback = str(resume_value.get("feedback", resume_value)).strip()
    else:
        feedback = str(resume_value).strip()

    return {"human_feedback": feedback, "phase_log": ["human_reviewed"]}


def critique_node(state: NewsletterState) -> dict[str, Any]:
    draft = state.get("draft_html") or ""
    preview = draft[:14000]
    out = invoke_chat_with_resilience(
        [
            SystemMessage(CRITIQUE_SYSTEM),
            HumanMessage(
                json.dumps(
                    {
                        "subject": state.get("subject"),
                        "draft_html_excerpt": preview,
                    },
                    ensure_ascii=False,
                )
            ),
        ],
    )
    data = _safe_parse_json_object(str(out.content))
    if not data:
        data = {
            "approved": False,
            "issues": ["Could not parse critique JSON; forcing one revision pass."],
            "suggested_fixes": "Tighten wording and verify links match summaries.",
        }
    approved = bool(data.get("approved"))
    issues = data.get("issues") or []
    if not isinstance(issues, list):
        issues = [str(issues)]
    suggested = str(data.get("suggested_fixes", "")).strip()
    critique_text = json.dumps(
        {"approved": approved, "issues": issues, "suggested_fixes": suggested},
        ensure_ascii=False,
    )
    return {
        "critique": critique_text,
        "needs_revision": not approved,
        "phase_log": ["critique"],
    }


def revise_node(state: NewsletterState) -> dict[str, Any]:
    return {
        "revision_count": int(state.get("revision_count") or 0) + 1,
        "phase_log": ["revise"],
    }


def output_node(state: NewsletterState) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"newsletter_{ts}.html"
    path.write_text(state.get("draft_html") or "<!-- empty -->", encoding="utf-8")
    subject = state.get("subject") or "Newsletter"
    meta_path = out_dir / f"newsletter_{ts}.meta.txt"
    meta_path.write_text(
        f"Subject: {subject}\n",
        encoding="utf-8",
    )
    return {"final_path": str(path), "phase_log": ["output_written"]}


def route_after_critique(state: NewsletterState) -> Literal["revise", "output"]:
    if state.get("needs_revision") and int(state.get("revision_count") or 0) < 2:
        return "revise"
    return "output"


def build_graph(checkpointer: BaseCheckpointSaver | None) -> Any:
    g = StateGraph(NewsletterState)
    g.add_node("plan", plan_node)
    g.add_node("research", research_node)
    g.add_node("pick", pick_node)
    g.add_node("summarize", summarize_node)
    g.add_node("draft", draft_node)
    g.add_node("human_review", human_review_node)
    g.add_node("critique", critique_node)
    g.add_node("revise", revise_node)
    g.add_node("output", output_node)

    g.add_edge(START, "plan")
    g.add_edge("plan", "research")
    g.add_edge("research", "pick")
    g.add_edge("pick", "summarize")
    g.add_edge("summarize", "draft")
    g.add_edge("draft", "human_review")
    g.add_edge("human_review", "critique")
    g.add_conditional_edges("critique", route_after_critique, {"revise": "revise", "output": "output"})
    g.add_edge("revise", "draft")
    g.add_edge("output", END)

    return g.compile(checkpointer=checkpointer)
