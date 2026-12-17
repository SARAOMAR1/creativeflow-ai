"""Pure workflow routing helpers (kept separate for easy unit testing)."""

from __future__ import annotations

from typing import Any


def route_after_review(state: dict[str, Any]) -> str:
    """Choose the next graph node based on the user's review decision."""
    action = state.get("review_action")
    if action == "refine":
        return "refine_prompts"
    if action == "generate":
        return "generate_images"
    return "end"
