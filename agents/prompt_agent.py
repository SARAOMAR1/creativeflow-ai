"""Create and refine Stable Diffusion prompts using Groq structured output."""

from __future__ import annotations

import json
import os
from typing import Any


DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

PROMPT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "creative_brief": {"type": "string"},
        "positive_prompt": {"type": "string"},
        "negative_prompt": {"type": "string"},
    },
    "required": ["creative_brief", "positive_prompt", "negative_prompt"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are CreativeFlow, an expert visual art director and Stable Diffusion prompt engineer.
Your job is to convert a user's creative questionnaire into a clear visual brief and a high-quality
image-generation prompt.

Rules:
- Respect the user's requested subject, purpose, style, setting, mood, colors, and composition.
- Expand vague descriptions into concrete visual details without changing the user's intent.
- Write the positive prompt in English because the selected Stable Diffusion checkpoint is primarily
  optimized for English prompts. The user may provide answers in Arabic or English.
- Describe visible objects, materials, camera angle, lighting, textures, and composition.
- Do not ask Stable Diffusion to render words, logos, captions, or readable typography. Mention
  clean negative space when the design needs room for later text overlay.
- Do not add conflicting styles or irrelevant objects.
- The negative prompt should target common visual defects and anything the user explicitly wants to avoid.
- Return only the fields required by the JSON schema. Do not wrap the JSON in Markdown.
"""

REFINE_SYSTEM_PROMPT = """You are CreativeFlow, an expert Stable Diffusion prompt editor.
Revise the existing creative brief and prompts according to the user's change request.
Rules:
- Apply the requested change clearly and specifically.
- Preserve every existing requirement that the user did not ask to change.
- Do not remove the main subject, purpose, visual style, setting, or composition unless requested.
- Keep the positive prompt visually concrete and suitable for the selected image model.
- Keep the negative prompt focused on unwanted elements and visual defects.
- Return only the fields required by the JSON schema. Do not wrap the JSON in Markdown.
"""


def validate_refinement_input(positive_prompt: str | None, user_feedback: str | None) -> None:
    """Raise a clear validation error before making an LLM request."""
    if not positive_prompt or not positive_prompt.strip():
        raise ValueError("Build a prompt first before trying to refine it.")
    if not user_feedback or not user_feedback.strip():
        raise ValueError("Describe what you want to change before refining the prompt.")


def _client():
    # Lazy import keeps lightweight validation tests independent of the Groq SDK.
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to Colab Secrets or your local .env file."
        )
    return Groq(api_key=api_key)


def _request_structured_prompt(
    user_message: str, system_prompt: str = SYSTEM_PROMPT
) -> dict[str, str]:
    client = _client()
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "creativeflow_prompt",
                "strict": True,
                "schema": PROMPT_SCHEMA,
            },
        },
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("The prompt agent returned an empty response.")

    result = json.loads(content)
    for key in ("creative_brief", "positive_prompt", "negative_prompt"):
        if not isinstance(result.get(key), str) or not result[key].strip():
            raise RuntimeError(f"The prompt agent returned an invalid '{key}' field.")
    return result


def create_prompt(answers: dict[str, Any]) -> dict[str, str]:
    """Turn the questionnaire answers into an approved-format creative prompt."""
    user_message = (
        "Create a visual brief and Stable Diffusion prompt from these questionnaire answers.\n\n"
        + json.dumps(answers, ensure_ascii=False, indent=2)
    )
    return _request_structured_prompt(user_message)


def refine_prompt(
    positive_prompt: str,
    negative_prompt: str,
    user_feedback: str,
) -> dict[str, str]:
    """Revise the current prompts while preserving all details not mentioned in feedback."""
    validate_refinement_input(positive_prompt, user_feedback)

    user_message = f"""Refine the current Stable Diffusion prompts using the user's feedback.
Preserve all existing requirements that the feedback does not change.

CURRENT POSITIVE PROMPT:
{positive_prompt}

CURRENT NEGATIVE PROMPT:
{negative_prompt}

USER FEEDBACK:
{user_feedback}

Return an updated creative brief, positive prompt, and negative prompt."""
    return _request_structured_prompt(user_message, system_prompt=REFINE_SYSTEM_PROMPT)
