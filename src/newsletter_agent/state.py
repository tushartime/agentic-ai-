"""Graph state schema."""

from operator import add
from typing import Annotated, Any, TypedDict


class NewsletterState(TypedDict, total=False):
    """State for the newsletter LangGraph. Values should be JSON-serializable for checkpointing."""

    goal: str
    human_in_the_loop: bool

    plan: str
    search_query: str
    raw_results: list[dict[str, Any]]

    selected_articles: list[dict[str, Any]]
    summaries: list[dict[str, Any]]

    subject: str
    newsletter_items_json: str
    draft_html: str

    human_feedback: str
    critique: str
    needs_revision: bool
    revision_count: int

    final_path: str
    phase_log: Annotated[list[str], add]
