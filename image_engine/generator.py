"""Load a Diffusers text-to-image pipeline and generate images."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from diffusers import AutoPipelineForText2Image

# Keep the model already working in your Colab notebook, or change this default.
MODEL_ID = os.getenv(
    "MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-v1-5"
)
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs"))
_PIPELINE = None

# These sizes are multiples of 8 and are suitable starting points for SD 1.5.
# If your notebook uses SDXL, consider increasing the dimensions after confirming
# that your Colab GPU has enough memory.
ASPECT_SIZES: dict[str, tuple[int, int]] = {
    # Values are (height, width).
    "1:1": (512, 512),
    "4:5": (640, 512),
    "9:16": (768, 432),
    "16:9": (432, 768),
    "3:2": (512, 768),
}


def get_pipeline():
    """Load the model once and reuse it across generations."""
    global _PIPELINE

    if _PIPELINE is not None:
        return _PIPELINE

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA GPU is required for this Colab starter. In Colab, choose "
            "Runtime > Change runtime type > GPU, then reconnect."
        )

    dtype = torch.float16
    _PIPELINE = AutoPipelineForText2Image.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
    )

    # CPU offload lowers peak VRAM use but can make inference slower.
    low_vram_mode = os.getenv("LOW_VRAM_MODE", "false").lower() == "true"
    if low_vram_mode:
        _PIPELINE.enable_model_cpu_offload()
    else:
        _PIPELINE.to("cuda")

    # VAE slicing can reduce memory use when decoding batches of generated images.
    if hasattr(_PIPELINE, "enable_vae_slicing"):
        _PIPELINE.enable_vae_slicing()

    # Do not enable attention slicing by default: PyTorch 2+ SDPA is already
    # memory-efficient, and combining both can significantly slow inference.
    return _PIPELINE


def generate_images(
    positive_prompt: str,
    negative_prompt: str,
    aspect_ratio: str = "4:5",
    steps: int = 25,
    guidance_scale: float = 7.5,
    num_images: int = 2,
    seed: int = 42,
) -> tuple[list[str], dict[str, Any]]:
    """Generate images and save PNGs plus reproducibility metadata."""
    if not positive_prompt.strip():
        raise ValueError("Build or enter a positive prompt before generating images.")
    if aspect_ratio not in ASPECT_SIZES:
        raise ValueError(f"Unsupported aspect ratio: {aspect_ratio}")
    if not 1 <= int(num_images) <= 4:
        raise ValueError("Choose between 1 and 4 images.")
    if not 10 <= int(steps) <= 50:
        raise ValueError("Inference steps must be between 10 and 50.")
    if not 1.0 <= float(guidance_scale) <= 12.0:
        raise ValueError("Guidance scale must be between 1 and 12.")

    height, width = ASPECT_SIZES[aspect_ratio]
    pipe = get_pipeline()
    generator = torch.Generator(device="cuda").manual_seed(int(seed))

    try:
        with torch.inference_mode():
            result = pipe(
                prompt=positive_prompt,
                negative_prompt=negative_prompt or None,
                height=height,
                width=width,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance_scale),
                num_images_per_prompt=int(num_images),
                generator=generator,
            )
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        raise RuntimeError(
            "GPU memory ran out. Try generating 1 image, lowering the resolution, "
            "or setting LOW_VRAM_MODE=true before launching the app."
        ) from exc

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    saved_paths: list[str] = []

    for index, image in enumerate(result.images, start=1):
        image_path = OUTPUT_DIR / f"{run_id}_{index}.png"
        image.save(image_path, format="PNG")
        saved_paths.append(str(image_path))

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "positive_prompt": positive_prompt,
        "negative_prompt": negative_prompt,
        "aspect_ratio": aspect_ratio,
        "width": width,
        "height": height,
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
        "num_images": int(num_images),
        "seed": int(seed),
        "files": saved_paths,
    }
    metadata_path = OUTPUT_DIR / f"{run_id}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata["metadata_file"] = str(metadata_path)

    return saved_paths, metadata
