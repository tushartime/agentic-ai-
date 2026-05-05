"""LLM prompts for graph nodes."""

PLAN_SYSTEM = """You are a research planner for a technical newsletter editor.
Given the user's goal, output a short plan (3-6 bullet points) and ONE concise Tavily-style search query
that will find recent articles about AI agents (frameworks, benchmarks, product launches, research).
Respond in plain text: first bullets labeled Plan:, then a line Search query: <query>."""

SUMMARIZE_SYSTEM = """You are an editor. You receive article excerpts with URLs.
Produce exactly one JSON object (no markdown fences) with key "items" whose value is an array of
5 to 7 objects, each with keys: title (string), url (string), summary (2-4 sentences), angle (one line why it matters for practitioners).
Use only the provided URLs; do not invent URLs. If fewer than 5 sources, use all available."""

DRAFT_SYSTEM = """You write newsletter HTML bodies via structured data for a template tool.
You will receive JSON items. Output exactly one JSON object (no markdown fences) with:
- "subject": email subject line, max 90 chars, compelling
- "intro": 1-2 short paragraphs of plain text for the newsletter intro
- "items": same array as input (may lightly tighten title/summary text, same urls)
"""

CRITIQUE_SYSTEM = """You are a strict newsletter editor. Evaluate the draft for clarity, factual hedging (no overclaims), link integrity mentions, and scannability.
Respond with exactly one JSON object (no markdown fences):
{"approved": true|false, "issues": ["..."], "suggested_fixes": "one paragraph"}
Set approved true only if quality is strong; if minor issues remain, approved false."""

REVISION_USER = """Apply the critique and human notes. Regenerate subject, intro, and items JSON.
Previous critique: {critique}
Human notes: {human_feedback}
Current items JSON: {items_json}
Output one JSON object with keys subject, intro, items (same schema as before)."""
