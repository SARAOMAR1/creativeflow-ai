"""Gradio UI for CreativeFlow AI; LangGraph owns the application workflow."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from agents.prompt_agent import validate_refinement_input
from workflow.graph import (
    approve_and_generate,
    resume_with_refinement,
    start_prompt_workflow,
)

load_dotenv()

PURPOSES = [
    "Social media advertisement",
    "Product photography",
    "Interior design concept",
    "Character illustration",
    "Poster or banner",
    "Wallpaper",
    "Other",
]
STYLES = [
    "Photorealistic", "Cinematic", "3D render", "Digital illustration",
    "Anime", "Minimalist", "Vintage", "Watercolor",
]
MOODS = [
    "Warm and elegant", "Luxury and premium", "Energetic and colorful",
    "Calm and peaceful", "Dark and mysterious", "Professional and clean",
    "Playful and cheerful",
]
COMPOSITIONS = [
    "Centered subject", "Close-up", "Wide-angle scene", "Top-down view",
    "Subject on the left with empty space for text",
    "Subject on the right with empty space for text", "Let the AI decide",
]
ASPECT_RATIOS = ["1:1", "4:5", "9:16", "16:9", "3:2"]


def build_prompt(
    purpose: str,
    subject: str,
    key_details: str,
    style: str,
    setting: str,
    mood: str,
    colors: str,
    composition: str,
    aspect_ratio: str,
    avoid: str,
    additional_instructions: str,
):
    """Collect questionnaire answers and start a LangGraph execution."""
    if not subject or not subject.strip():
        raise gr.Error("Please enter the main subject of your image.")

    answers = {
        "purpose": purpose,
        "subject": subject.strip(),
        "key_details": (key_details or "").strip(),
        "visual_style": style,
        "setting": (setting or "").strip(),
        "mood": mood,
        "color_palette": (colors or "").strip(),
        "composition": composition,
        "aspect_ratio": aspect_ratio,
        "avoid": (avoid or "").strip(),
        "additional_instructions": (additional_instructions or "").strip(),
    }

    thread_id = uuid.uuid4().hex
    try:
        state = start_prompt_workflow(answers, thread_id)
    except Exception as exc:
        raise gr.Error(f"Could not build the prompt workflow: {exc}") from exc

    return (
        state.get("creative_brief", ""),
        state.get("positive_prompt", ""),
        state.get("negative_prompt", ""),
        "**LangGraph paused for your review.** Edit the prompts if needed, then refine or approve image generation.",
        thread_id,
        "",
        gr.update(interactive=False),
        "Enter a change request to enable refinement.",
        gr.update(interactive=True),
    )


def update_refine_controls(feedback: str, positive_prompt: str, thread_id: str):
    has_prompt = bool(positive_prompt and positive_prompt.strip())
    has_feedback = bool(feedback and feedback.strip())
    has_session = bool(thread_id)

    if not has_session or not has_prompt:
        hint = "Build a prompt first. Refinement becomes available after the graph creates prompts."
    elif not has_feedback:
        hint = "Enter the change you want (required) to enable refinement."
    else:
        hint = "Ready to refine. LangGraph will resume at the human-review node."

    return gr.update(interactive=has_session and has_prompt and has_feedback), hint


def refine_prompts(
    thread_id: str,
    positive_prompt: str,
    negative_prompt: str,
    feedback: str,
):
    """Resume LangGraph at the human-review interrupt and loop through refinement."""
    try:
        validate_refinement_input(positive_prompt, feedback)
        if not thread_id:
            raise ValueError("Build a prompt first before refining it.")
        state = resume_with_refinement(
            thread_id=thread_id,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt or "",
            feedback=feedback,
        )
    except Exception as exc:
        raise gr.Error(f"Could not refine the prompt: {exc}") from exc

    return (
        state.get("creative_brief", ""),
        state.get("positive_prompt", ""),
        state.get("negative_prompt", ""),
        "**Prompts refined.** The LangGraph workflow is paused again for your review.",
        "",
        gr.update(interactive=False),
        "Refinement complete. Enter a new change request to refine again.",
        gr.update(interactive=True),
    )


def run_generation(
    thread_id: str,
    positive_prompt: str,
    negative_prompt: str,
    aspect_ratio: str,
    steps: int,
    guidance_scale: float,
    num_images: int,
    seed: int,
):
    """Approve the reviewed prompt and let the LangGraph generation node run."""
    if not thread_id:
        raise gr.Error("Build a prompt first. The LangGraph workflow session is missing.")
    if not positive_prompt or not positive_prompt.strip():
        raise gr.Error("Build or enter a positive prompt before generating images.")

    generation_settings = {
        "aspect_ratio": aspect_ratio,
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
        "num_images": int(num_images),
        "seed": int(seed),
    }

    try:
        state = approve_and_generate(
            thread_id=thread_id,
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt or "",
            generation_settings=generation_settings,
        )
    except Exception as exc:
        raise gr.Error(f"LangGraph image-generation step failed: {exc}") from exc

    paths = state.get("image_paths", [])
    metadata = state.get("metadata", {})
    gallery_items = [(path, Path(path).name) for path in paths]
    download_files = paths + ([metadata["metadata_file"]] if metadata.get("metadata_file") else [])
    status = (
        f"**LangGraph completed.** Generated {len(paths)} image(s). "
        f"Model: {metadata.get('model_id', 'unknown')} | "
        f"Seed: {metadata.get('seed', seed)} | "
        f"Size: {metadata.get('width', '?')}×{metadata.get('height', '?')}"
    )
    return (
        gallery_items,
        download_files,
        status,
        gr.update(interactive=False),
        gr.update(interactive=False),
        "",  # Clear the completed thread so refinement cannot resume a finished graph.
    )


with gr.Blocks(title="CreativeFlow AI") as demo:
    gr.Markdown(
        """# 🎨 CreativeFlow AI
### Agentic text-to-image studio powered by LangGraph.
Answer the creative questionnaire. LangGraph coordinates prompt creation, human review, iterative refinement, and Stable Diffusion generation."""
    )

    workflow_thread_id = gr.State("")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## 1. Tell us what you want to create")
            purpose = gr.Dropdown(PURPOSES, value=PURPOSES[0], label="What are you creating?")
            subject = gr.Textbox(label="Main subject", placeholder="Example: iced Spanish latte", lines=1)
            key_details = gr.Textbox(
                label="Important details",
                placeholder="Describe the object, person, product, clothing, materials, or features...",
                lines=3,
            )
            style = gr.Dropdown(STYLES, value="Photorealistic", label="Visual style")
            setting = gr.Textbox(label="Setting / background", placeholder="Example: modern coffee shop")
            mood = gr.Dropdown(MOODS, value=MOODS[0], label="Mood")
            colors = gr.Textbox(label="Color palette", placeholder="Example: coffee brown, cream, beige")
            composition = gr.Dropdown(COMPOSITIONS, value=COMPOSITIONS[0], label="Composition")
            aspect_ratio = gr.Dropdown(ASPECT_RATIOS, value="4:5", label="Image format / aspect ratio")
            avoid = gr.Textbox(
                label="What should the image avoid?",
                value="blurry, low quality, distorted objects, extra limbs, watermark, logo, text",
                lines=2,
            )
            additional = gr.Textbox(label="Additional instructions (optional)", lines=2)
            build_button = gr.Button("Build my prompt", variant="primary")

        with gr.Column(scale=1):
            gr.Markdown("## 2. Review and refine your AI-generated prompt")
            brief_output = gr.Textbox(label="Creative brief", lines=4, interactive=False)
            positive_output = gr.Textbox(label="Positive prompt (editable)", lines=8)
            negative_output = gr.Textbox(label="Negative prompt (editable)", lines=4)
            feedback = gr.Textbox(
                label="What would you like to change? (required)",
                placeholder="Example: Make the lighting more dramatic, move the cup to the left, or use a darker background.",
                info="Describe at least one change. Empty requests will not be sent to the agent.",
                lines=2,
            )
            refine_button = gr.Button("Refine prompts using my feedback", interactive=False)
            refine_hint = gr.Markdown("Build a prompt first. Then enter the change you want to enable refinement.")
            status = gr.Markdown("Fill in the questionnaire and click **Build my prompt**.")

    # These controls are attached after the prompt panel so they remain part of
    # the same UI; the stateful callback uses the thread_id saved above.
    gr.Markdown("---\n## 3. Approve and generate images")
    with gr.Row():
        steps = gr.Slider(10, 50, value=25, step=1, label="Inference steps")
        guidance = gr.Slider(1, 12, value=7.5, step=0.5, label="Guidance scale")
        num_images = gr.Slider(1, 4, value=2, step=1, label="Number of images")
        seed = gr.Number(value=42, precision=0, label="Seed")

    generate_button = gr.Button("Approve prompt & generate images", variant="primary", size="lg", interactive=False)
    gallery = gr.Gallery(label="Generated images", columns=2, height="auto")
    downloads = gr.File(label="Download images and generation metadata", file_count="multiple")
    generation_status = gr.Markdown()

    build_button.click(
        fn=build_prompt,
        inputs=[
            purpose, subject, key_details, style, setting, mood, colors,
            composition, aspect_ratio, avoid, additional,
        ],
        outputs=[
            brief_output, positive_output, negative_output, status,
            workflow_thread_id, feedback, refine_button, refine_hint,
            generate_button,
        ],
        show_progress="minimal",
    )

    feedback.change(
        fn=update_refine_controls,
        inputs=[feedback, positive_output, workflow_thread_id],
        outputs=[refine_button, refine_hint],
    )
    positive_output.change(
        fn=update_refine_controls,
        inputs=[feedback, positive_output, workflow_thread_id],
        outputs=[refine_button, refine_hint],
    )

    refine_button.click(
        fn=refine_prompts,
        inputs=[workflow_thread_id, positive_output, negative_output, feedback],
        outputs=[
            brief_output, positive_output, negative_output, status,
            feedback, refine_button, refine_hint, generate_button,
        ],
        show_progress="minimal",
    )

    generate_button.click(
        fn=run_generation,
        inputs=[
            workflow_thread_id, positive_output, negative_output,
            aspect_ratio, steps, guidance, num_images, seed,
        ],
        outputs=[gallery, downloads, generation_status, generate_button, refine_button, workflow_thread_id],
        show_progress="full",
    )


if __name__ == "__main__":
    share = os.getenv("GRADIO_SHARE", "false").lower() == "true"
    demo.queue().launch(share=share, theme=gr.themes.Soft())
