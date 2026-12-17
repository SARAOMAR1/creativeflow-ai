"""LangGraph orchestration for CreativeFlow AI.

The graph owns prompt creation, human review, iterative refinement, and image
generation. Gradio is only the user interface that starts/resumes graph runs.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agents.prompt_agent import create_prompt, refine_prompt, validate_refinement_input
from image_engine.generator import generate_images
from workflow.routing import route_after_review as _route_after_review


class CreativeFlowState(TypedDict, total=False):
    """State shared by every node in the CreativeFlow graph."""

    answers: dict[str, Any]
    creative_brief: str
    positive_prompt: str
    negative_prompt: str
    user_feedback: str
    review_action: str
    generation_settings: dict[str, Any]
    image_paths: list[str]
    metadata: dict[str, Any]
    status: str


def validate_brief_node(state: CreativeFlowState) -> dict[str, Any]:
    answers = state.get("answers") or {}
    if not str(answers.get("subject", "")).strip():
        raise ValueError("Please enter the main subject of your image.")
    return {"status": "Questionnaire answers validated."}


def create_prompts_node(state: CreativeFlowState) -> dict[str, Any]:
    result = create_prompt(state["answers"])
    return {
        "creative_brief": result["creative_brief"],
        "positive_prompt": result["positive_prompt"],
        "negative_prompt": result["negative_prompt"],
        "status": "Prompt created. Review or edit it, then refine it or approve generation.",
        "review_action": "",
        "user_feedback": "",
    }


def human_review_node(state: CreativeFlowState) -> dict[str, Any]:
    """Pause the graph until the user requests refinement or approves generation."""
    decision = interrupt(
        {
            "kind": "prompt_review",
            "message": "Review the prompts. Choose 'refine' with a change request, or 'generate' to approve.",
            "creative_brief": state.get("creative_brief", ""),
            "positive_prompt": state.get("positive_prompt", ""),
            "negative_prompt": state.get("negative_prompt", ""),
            "available_actions": ["refine", "generate"],
        }
    )

    if not isinstance(decision, dict):
        raise ValueError("The review response must be an object.")

    action = str(decision.get("action", "")).strip().lower()
    if action not in {"refine", "generate"}:
        raise ValueError("Choose either refine or generate.")

    positive_prompt = str(decision.get("positive_prompt", state.get("positive_prompt", ""))).strip()
    negative_prompt = str(decision.get("negative_prompt", state.get("negative_prompt", ""))).strip()
    if not positive_prompt:
        raise ValueError("The positive prompt cannot be empty.")

    updates: dict[str, Any] = {
        "positive_prompt": positive_prompt,
        "negative_prompt": negative_prompt,
        "review_action": action,
    }

    if action == "refine":
        feedback = str(decision.get("feedback", "")).strip()
        validate_refinement_input(positive_prompt, feedback)
        updates["user_feedback"] = feedback
        updates["status"] = "Applying your requested changes..."
    else:
        settings = decision.get("generation_settings") or {}
        updates["generation_settings"] = settings
        updates["user_feedback"] = ""
        updates["status"] = "Prompt approved. Generating images..."

    return updates


def refine_prompts_node(state: CreativeFlowState) -> dict[str, Any]:
    feedback = state.get("user_feedback", "")
    validate_refinement_input(state.get("positive_prompt", ""), feedback)

    result = refine_prompt(
        positive_prompt=state["positive_prompt"],
        negative_prompt=state.get("negative_prompt", ""),
        user_feedback=feedback,
    )
    return {
        "creative_brief": result["creative_brief"],
        "positive_prompt": result["positive_prompt"],
        "negative_prompt": result["negative_prompt"],
        "user_feedback": "",
        "review_action": "",
        "status": "Prompts refined. Review the updated prompts before generating.",
    }


def generate_images_node(state: CreativeFlowState) -> dict[str, Any]:
    settings = state.get("generation_settings") or {}
    paths, metadata = generate_images(
        positive_prompt=state.get("positive_prompt", ""),
        negative_prompt=state.get("negative_prompt", ""),
        aspect_ratio=settings.get("aspect_ratio", "4:5"),
        steps=int(settings.get("steps", 25)),
        guidance_scale=float(settings.get("guidance_scale", 7.5)),
        num_images=int(settings.get("num_images", 2)),
        seed=int(settings.get("seed", 42)),
    )
    return {
        "image_paths": paths,
        "metadata": metadata,
        "status": f"Generated {len(paths)} image(s).",
    }


def _build_graph():
    builder = StateGraph(CreativeFlowState)
    builder.add_node("validate_brief", validate_brief_node)
    builder.add_node("create_prompts", create_prompts_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("refine_prompts", refine_prompts_node)
    builder.add_node("generate_images", generate_images_node)

    builder.add_edge(START, "validate_brief")
    builder.add_edge("validate_brief", "create_prompts")
    builder.add_edge("create_prompts", "human_review")
    builder.add_conditional_edges(
        "human_review",
        _route_after_review,
        {
            "refine_prompts": "refine_prompts",
            "generate_images": "generate_images",
            "end": END,
        },
    )
    builder.add_edge("refine_prompts", "human_review")
    builder.add_edge("generate_images", END)

    # InMemorySaver is suitable for a Colab/demo session. It is not durable
    # across process restarts; use SQLite/Postgres checkpointing in production.
    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)


creativeflow_graph = _build_graph()


def _config(thread_id: str) -> dict[str, Any]:
    if not thread_id:
        raise ValueError("Workflow session is missing. Please build the prompt again.")
    return {"configurable": {"thread_id": thread_id}}


def get_workflow_state(thread_id: str) -> dict[str, Any]:
    """Return the latest persisted graph state for a Gradio session."""
    snapshot = creativeflow_graph.get_state(_config(thread_id))
    return dict(snapshot.values or {})


def start_prompt_workflow(answers: dict[str, Any], thread_id: str) -> dict[str, Any]:
    """Start a new graph run; it pauses at the human prompt-review node."""
    creativeflow_graph.invoke({"answers": answers}, config=_config(thread_id))
    return get_workflow_state(thread_id)


def resume_with_refinement(
    thread_id: str,
    positive_prompt: str,
    negative_prompt: str,
    feedback: str,
) -> dict[str, Any]:
    """Resume the paused graph with user edits and a non-empty change request."""
    validate_refinement_input(positive_prompt, feedback)
    creativeflow_graph.invoke(
        Command(
            resume={
                "action": "refine",
                "positive_prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "feedback": feedback,
            }
        ),
        config=_config(thread_id),
    )
    return get_workflow_state(thread_id)


def approve_and_generate(
    thread_id: str,
    positive_prompt: str,
    negative_prompt: str,
    generation_settings: dict[str, Any],
) -> dict[str, Any]:
    """Resume the paused graph with approval and run the image-generation node."""
    if not positive_prompt or not positive_prompt.strip():
        raise ValueError("Build or enter a positive prompt before generating images.")

    creativeflow_graph.invoke(
        Command(
            resume={
                "action": "generate",
                "positive_prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "generation_settings": generation_settings,
            }
        ),
        config=_config(thread_id),
    )
    return get_workflow_state(thread_id)
