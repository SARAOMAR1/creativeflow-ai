"""Integration test for graph pause -> refine loop -> approved generation.

The test uses mocked LLM and diffusion functions, so it does not call APIs or
load a model. It is skipped when the optional runtime dependencies are absent.
"""

from __future__ import annotations

import uuid

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("torch")
pytest.importorskip("diffusers")

import workflow.graph as workflow_module  # noqa: E402


def test_graph_pauses_refines_and_generates(monkeypatch):
    monkeypatch.setattr(
        workflow_module,
        "create_prompt",
        lambda answers: {
            "creative_brief": "A premium iced latte advertisement.",
            "positive_prompt": "A realistic iced latte in a glass.",
            "negative_prompt": "blurry, watermark",
        },
    )
    monkeypatch.setattr(
        workflow_module,
        "refine_prompt",
        lambda positive_prompt, negative_prompt, user_feedback: {
            "creative_brief": "A premium iced latte with dramatic lighting.",
            "positive_prompt": positive_prompt + " Dramatic warm side lighting.",
            "negative_prompt": negative_prompt,
        },
    )
    monkeypatch.setattr(
        workflow_module,
        "generate_images",
        lambda **kwargs: (
            ["outputs/fake_image.png"],
            {
                "metadata_file": "outputs/fake_metadata.json",
                "model_id": "test-model",
                "seed": kwargs["seed"],
                "width": 512,
                "height": 640,
            },
        ),
    )

    thread_id = uuid.uuid4().hex
    answers = {"subject": "Iced Spanish latte", "purpose": "Advertisement"}

    state = workflow_module.start_prompt_workflow(answers, thread_id)
    assert state["positive_prompt"] == "A realistic iced latte in a glass."
    assert state["review_action"] == ""

    state = workflow_module.resume_with_refinement(
        thread_id=thread_id,
        positive_prompt=state["positive_prompt"],
        negative_prompt=state["negative_prompt"],
        feedback="Make the lighting more dramatic.",
    )
    assert "Dramatic warm side lighting" in state["positive_prompt"]

    state = workflow_module.approve_and_generate(
        thread_id=thread_id,
        positive_prompt=state["positive_prompt"],
        negative_prompt=state["negative_prompt"],
        generation_settings={
            "aspect_ratio": "4:5",
            "steps": 20,
            "guidance_scale": 7.5,
            "num_images": 1,
            "seed": 17,
        },
    )
    assert state["image_paths"] == ["outputs/fake_image.png"]
    assert state["metadata"]["model_id"] == "test-model"
