"""Streamlit UI for the newsletter LangGraph agent."""

from __future__ import annotations

import os
import uuid

import streamlit as st
from dotenv import load_dotenv
import streamlit.components.v1 as components

from newsletter_agent.agent import (
    compile_newsletter_graph,
    format_email_preview,
    resume_newsletter_agent,
    run_newsletter_agent,
)

load_dotenv()

st.set_page_config(page_title="Newsletter Agent", layout="wide")
st.title("Newsletter Agent")
st.caption("LangGraph orchestration · OpenRouter LLM · Tavily research · explicit tools")

with st.sidebar:
    st.header("LLM settings")
    provider = st.selectbox("Provider", options=["openrouter", "gemini", "claude"], index=0)
    if provider == "openrouter":
        default_model = os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.2-3b-instruct:free")
        model_name = st.text_input("OpenRouter model", value=default_model)
        openrouter_key = st.text_input(
            "OpenRouter API key",
            value=os.environ.get("OPENROUTER_API_KEY", ""),
            type="password",
            help="Use your own key or keep .env value.",
        )
    elif provider == "gemini":
        default_model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
        model_name = st.text_input("Gemini model", value=default_model)
        gemini_key = st.text_input(
            "Gemini API key",
            value=os.environ.get("GEMINI_API_KEY", ""),
            type="password",
            help="Your Google AI Studio API key.",
        )
    else:
        default_model = os.environ.get("CLAUDE_MODEL", "claude-3-5-sonnet-latest")
        model_name = st.text_input("Claude model", value=default_model)
        claude_key = st.text_input(
            "Claude API key",
            value=os.environ.get("CLAUDE_API_KEY", ""),
            type="password",
            help="Your Anthropic API key.",
        )

    tavily_key = st.text_input(
        "Tavily API key",
        value=os.environ.get("TAVILY_API_KEY", ""),
        type="password",
    )

if "graph" not in st.session_state:
    graph, cp = compile_newsletter_graph()
    st.session_state.graph = graph
    st.session_state.cp = cp

default_goal = (
    "Create a weekly newsletter on latest AI agent news and send it to our subscribers."
)
goal = st.text_area("Goal (plain English)", value=default_goal, height=110)

col_a, col_b = st.columns(2)
with col_a:
    fully_autonomous = st.toggle(
        "Fully autonomous mode",
        value=True,
        help="When off, the agent pauses once after drafting so you can add notes before self-critique and send simulation.",
    )
with col_b:
    run_clicked = st.button("Run newsletter agent", type="primary")

human_in_the_loop = not fully_autonomous

if run_clicked:
    os.environ["LLM_PROVIDER"] = provider
    os.environ["TAVILY_API_KEY"] = tavily_key.strip()
    if provider == "openrouter":
        os.environ["OPENROUTER_API_KEY"] = openrouter_key.strip()
        os.environ["OPENROUTER_MODEL"] = model_name.strip()
    elif provider == "gemini":
        os.environ["GEMINI_API_KEY"] = gemini_key.strip()
        os.environ["GEMINI_MODEL"] = model_name.strip()
    else:
        os.environ["CLAUDE_API_KEY"] = claude_key.strip()
        os.environ["CLAUDE_MODEL"] = model_name.strip()

    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.pop("hitl_feedback", None)
    with st.status("Running pipeline…", expanded=True) as status:
        try:
            result = run_newsletter_agent(
                goal.strip() or default_goal,
                human_in_the_loop=human_in_the_loop,
                thread_id=st.session_state.thread_id,
                graph=st.session_state.graph,
                checkpointer=st.session_state.cp,
            )
            st.session_state.last_result = result
            vals = result.get("values") or {}
            for line in vals.get("phase_log") or []:
                status.write(line)
            if result.get("status") == "interrupted":
                status.update(label="Paused — human review", state="complete")
            else:
                status.update(label="Completed", state="complete")
        except Exception as exc:  # noqa: BLE001 — surface to user in UI
            st.session_state.last_result = None
            st.error(f"Run failed: {exc}")

last = st.session_state.get("last_result")
if last and last.get("status") == "interrupted":
    st.divider()
    st.subheader("Human-in-the-loop")
    ints = last.get("interrupt") or ()
    payload = None
    if ints:
        first = ints[0]
        payload = getattr(first, "value", None) or getattr(first, "args", None) or first
    if payload is not None:
        with st.expander("Interrupt payload (sources + draft excerpt)", expanded=False):
            st.json(payload)

    if "hitl_feedback" not in st.session_state:
        st.session_state.hitl_feedback = (
            "Looks good — proceed with critique and finalize."
        )
    feedback = st.text_area(
        "Your notes (passed to the graph as `Command(resume=…)`)",
        key="hitl_feedback",
        height=120,
    )
    if st.button("Continue agent", type="primary"):
        with st.status("Resuming after human review…", expanded=True) as status:
            try:
                r2 = resume_newsletter_agent(
                    st.session_state.graph,
                    feedback,
                    thread_id=st.session_state.thread_id,
                )
                st.session_state.last_result = r2
                vals = r2.get("values") or {}
                for line in vals.get("phase_log") or []:
                    status.write(line)
                status.update(
                    label="Paused again" if r2.get("status") == "interrupted" else "Completed",
                    state="complete",
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Resume failed: {exc}")
        st.rerun()

last = st.session_state.get("last_result")
if last and last.get("status") == "completed":
    st.divider()
    st.subheader("Output")
    vals = last.get("values") or {}
    phases = vals.get("phase_log") or []
    with st.expander("Phase log", expanded=False):
        for p in phases:
            st.write(f"- {p}")

    subject = vals.get("subject") or "(no subject)"
    st.markdown(f"**Simulated email subject:** `{subject}`")

    with st.expander("Simulated email (text preview)", expanded=False):
        st.text(format_email_preview(vals))

    path = vals.get("final_path")
    if path:
        st.success(f"Newsletter HTML saved to: `{path}`")

    html = vals.get("draft_html") or ""
    if html:
        st.markdown("**Rendered newsletter (sandboxed HTML)**")
        components.html(html, height=720, scrolling=True)
