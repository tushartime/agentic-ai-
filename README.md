# Newsletter Agent

A small **LangGraph** agent that plans, researches (Tavily), fetches snippets, summarizes, drafts HTML, runs a **self-critique** loop (bounded revisions), and **simulates sending** by writing `outputs/newsletter_<timestamp>.html`. The LLM defaults to **OpenRouter free models** (with fallback on rate-limit/quota issues), and also supports **Gemini** and **Claude** with your own keys via the Streamlit sidebar.

## Requirements

- Python 3.10+
- API keys: [Tavily](https://tavily.com/) and one of OpenRouter / Gemini / Claude

## Setup

```bash
cd "assignment ware"
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Copy `.env.example` to `.env` and set:

- `TAVILY_API_KEY`
- Plus at least one provider key:
  - `OPENROUTER_API_KEY` (+ optional `OPENROUTER_MODEL`)
  - `GEMINI_API_KEY` (+ optional `GEMINI_MODEL`)
  - `CLAUDE_API_KEY` (+ optional `CLAUDE_MODEL`)

## Run the UI

```bash
streamlit run app.py
```

## Run the React frontend

```bash
cd frontend
npm install
npm run dev
```

Then open the local Vite URL (usually `http://localhost:5173`).

Use the **Fully autonomous mode** toggle:

- **On (default):** one run goes plan → research → pick → summarize → draft → critique → (optional revise) → file output with no pause.
- **Off (human-in-the-loop):** after **draft**, the graph **interrupts** once. Add notes in the UI, click **Continue agent**; the same `thread_id` and compiled graph/checkpointer resume with `Command(resume=…)`, then critique and finalize.

Use the sidebar **LLM settings** to:

- Choose provider (`openrouter`, `gemini`, `claude`)
- Set model name
- Paste your own API key (not persisted unless you also save it to `.env`)

When using OpenRouter free models, the agent automatically retries with alternate free models if it hits free-tier rate limits/quota.

## Programmatic API

```python
from newsletter_agent import run_newsletter_agent, resume_newsletter_agent
from newsletter_agent.agent import compile_newsletter_graph

graph, cp = compile_newsletter_graph()
out = run_newsletter_agent(
    "Create a weekly newsletter on latest AI agent news and send it to our subscribers.",
    human_in_the_loop=False,
    thread_id="demo-1",
    graph=graph,
    checkpointer=cp,
)
# If out["status"] == "interrupted", pass user input:
# out2 = resume_newsletter_agent(graph, "Please shorten the intro.", thread_id="demo-1")
```

## Tools (explicit)

1. `tavily_search_ai_agents` — Tavily web search, returns JSON list of `{title, url, content}`.
2. `extract_article_snippets` — HTTP fetch + light HTML stripping for up to seven URLs (timeouts and size caps).
3. `render_newsletter_html` — Jinja2 template → full HTML document from structured JSON.

## Layout

- `src/newsletter_agent/` — state, prompts, tools, graph, LLM helper, agent entrypoints
- `app.py` — Streamlit
- `outputs/` — generated newsletters (gitignored)
