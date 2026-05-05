"""Explicit tools: Tavily search, snippet extraction, HTML rendering."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx
from jinja2 import Environment, StrictUndefined, select_autoescape
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from langchain_core.tools import tool

# Caps (assignment: predictable, safe demo)
MAX_TAVILY_RESULTS = 10
MAX_ARTICLES = 7
MIN_ARTICLES = 5
MAX_URL_FETCH_BYTES = 500_000
FETCH_TIMEOUT_S = 12.0
MAX_SNIPPET_CHARS = 8000


def _html_to_text(html: str) -> str:
    text = re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=re.DOTALL | re.I)
    text = re.sub(r"<style[^>]*>.*?</style>", " ", text, flags=re.DOTALL | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_SNIPPET_CHARS]


@tool("tavily_search_ai_agents")
def tavily_search_ai_agents(query: str) -> str:
    """Search the public web for recent AI agent news. Pass a focused English query.

    Returns a JSON string: list of objects with keys title, url, content (snippet).
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is not set")

    wrapper = TavilySearchAPIWrapper(tavily_api_key=api_key)
    raw = wrapper.raw_results(
        query,
        MAX_TAVILY_RESULTS,
        "advanced",
        [],
        [],
        include_answer=False,
        include_raw_content=True,
        include_images=False,
    )
    rows = raw.get("results") or []
    normalized: list[dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "title": str(item.get("title", "")).strip(),
                "url": str(item.get("url", "")).strip(),
                "content": str(
                    item.get("content", "") or item.get("raw_content", "") or ""
                ).strip(),
            }
        )
    return json.dumps(normalized, ensure_ascii=False)


@tool("extract_article_snippets")
def extract_article_snippets(urls_json: str) -> str:
    """Fetch readable text snippets for newsletter sourcing.

    Args:
        urls_json: JSON array of URL strings, maximum 7 entries.

    Returns:
        JSON array of objects: url, title_guess, snippet (plain text, truncated).
    """
    try:
        urls = json.loads(urls_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"invalid urls_json: {e}"})
    if not isinstance(urls, list):
        return json.dumps({"error": "urls_json must be a JSON array"})
    urls = [str(u).strip() for u in urls if str(u).strip()][:MAX_ARTICLES]

    results: list[dict[str, Any]] = []
    headers = {
        "User-Agent": "NewsletterAgent/0.1 (assignment demo; +https://openrouter.ai)",
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    }
    with httpx.Client(follow_redirects=True, timeout=FETCH_TIMEOUT_S, headers=headers) as client:
        for url in urls:
            title_guess = ""
            snippet = ""
            try:
                resp = client.get(url)
                resp.raise_for_status()
                body = resp.text
                if len(body.encode("utf-8", errors="ignore")) > MAX_URL_FETCH_BYTES:
                    body = body[:MAX_URL_FETCH_BYTES]
                m = re.search(r"<title[^>]*>([^<]+)</title>", body, re.I)
                if m:
                    title_guess = _html_to_text(m.group(1))[:200]
                snippet = _html_to_text(body)
            except Exception as exc:  # noqa: BLE001 — tool boundary; return partial errors
                snippet = f"(fetch failed: {type(exc).__name__}: {exc})"
            results.append({"url": url, "title_guess": title_guess, "snippet": snippet})
    return json.dumps(results, ensure_ascii=False)


_NEWSLETTER_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{{ subject }}</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; line-height: 1.5; color: #111; max-width: 720px; margin: 0 auto; padding: 24px; }
    h1 { font-size: 1.35rem; margin: 0 0 8px; }
    .meta { color: #555; font-size: 0.9rem; margin-bottom: 24px; }
    .intro { margin-bottom: 28px; }
    article { border-top: 1px solid #e5e5e5; padding: 18px 0; }
    article h2 { font-size: 1.05rem; margin: 0 0 8px; }
    .angle { color: #444; font-size: 0.92rem; margin: 8px 0 0; }
    a { color: #0b57d0; }
  </style>
</head>
<body>
  <h1>{{ subject }}</h1>
  <p class="meta">Weekly digest &mdash; AI agents</p>
  <div class="intro">{{ intro_html }}</div>
  {% for it in items %}
  <article>
    <h2><a href="{{ it.url }}">{{ it.title }}</a></h2>
    <p>{{ it.summary_html }}</p>
    <p class="angle"><em>Why it matters:</em> {{ it.angle_html }}</p>
  </article>
  {% endfor %}
</body>
</html>
"""


@tool("render_newsletter_html")
def render_newsletter_html(payload_json: str) -> str:
    """Render a complete newsletter HTML document from structured JSON.

    Args:
        payload_json: JSON object with keys: subject (str), intro (str),
            items (array of {title, url, summary, angle}).

    Returns:
        Full HTML document as a string.
    """
    try:
        payload = json.loads(payload_json)
    except json.JSONDecodeError as e:
        return f"<!-- render error: invalid JSON: {e} -->"
    subject = str(payload.get("subject", "AI Agent News")).strip() or "AI Agent News"
    intro = str(payload.get("intro", "")).strip()
    items_raw = payload.get("items") or []
    if not isinstance(items_raw, list):
        items_raw = []

    def esc_paragraphs(text: str) -> str:
        env = Environment(autoescape=select_autoescape(["html"]), undefined=StrictUndefined)
        paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        if not paras:
            paras = [text.strip()] if text.strip() else []
        return "".join(f"<p>{env.from_string('{{ t | e }}').render(t=p)}</p>" for p in paras)

    intro_html = esc_paragraphs(intro)

    env = Environment(autoescape=select_autoescape(["html"]), undefined=StrictUndefined)
    items: list[dict[str, str]] = []
    for it in items_raw[:MAX_ARTICLES]:
        if not isinstance(it, dict):
            continue
        items.append(
            {
                "title": str(it.get("title", "")).strip(),
                "url": str(it.get("url", "#")).strip(),
                "summary_html": env.from_string("{{ t | e }}").render(t=str(it.get("summary", "")).strip()),
                "angle_html": env.from_string("{{ t | e }}").render(t=str(it.get("angle", "")).strip()),
            }
        )

    tpl = Environment(autoescape=select_autoescape(["html"]), undefined=StrictUndefined).from_string(
        _NEWSLETTER_TEMPLATE
    )
    return tpl.render(subject=subject, intro_html=intro_html, items=items)


TOOLS = [tavily_search_ai_agents, extract_article_snippets, render_newsletter_html]
