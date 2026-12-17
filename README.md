# CreativeFlow AI

**CreativeFlow AI** is a LangGraph-orchestrated text-to-image studio. Users answer a creative questionnaire, a Prompt Engineer Agent converts the answers into a structured creative brief and Stable Diffusion prompts, the graph pauses for human review, users can iteratively refine the prompts, and a generation node calls Hugging Face Diffusers.

## Features

- Questionnaire-driven creative brief (no need to write a long prompt).
- Groq-powered prompt creation with JSON-schema structured output.
- Editable positive and negative prompts before image generation.
- Natural-language prompt refinement with required feedback validation.
- LangGraph `StateGraph` orchestration with explicit validation, prompt-generation, human-review, refinement, and image-generation nodes.
- Human-in-the-loop pause/resume using LangGraph `interrupt()` and `Command(resume=...)`.
- Conditional routing: refinement loops back to human review; approval continues to image generation.
- Stable Diffusion generation through Hugging Face Diffusers.
- Image gallery and downloadable PNGs.
- Reproducibility metadata: model ID, prompt, negative prompt, seed, dimensions, steps, and guidance scale.

## Architecture

```mermaid
flowchart TD
    A[Gradio questionnaire] --> B[LangGraph: validate brief]
    B --> C[Prompt generation node: Groq LLM]
    C --> D[Human review interrupt]
    D -->|User requests changes| E[Prompt refinement node]
    E --> D
    D -->|User approves| F[Image generation node: Diffusers]
    F --> G[Gallery + PNGs + metadata]
``` 

Gradio collects inputs and displays results; it does not decide workflow transitions. LangGraph owns the workflow state, human-review pause/resume, refinement loop, and image-generation step.

## 1. Run in Google Colab

1. Open a new Google Colab notebook.
2. Select **Runtime > Change runtime type > GPU**.
3. Upload this project folder or clone your GitHub repository.
4. Install dependencies:

   ```python
   %pip install -r requirements.txt
   ```

5. Add a Groq API key to Colab Secrets. In the left sidebar, open **Secrets** (key icon), add a secret named `GROQ_API_KEY`, and enable notebook access for it.
6. Load the secret without printing it:

   ```python
   from google.colab import userdata
   import os
   os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
   ```

7. Keep the `MODEL_ID` that already works in your notebook, or set it before launch:

   ```python
   os.environ["MODEL_ID"] = "stable-diffusion-v1-5/stable-diffusion-v1-5"
   os.environ["GRADIO_SHARE"] = "true"
   ```

8. Launch the app:

   ```python
   %run app.py
   ```

The first run downloads model weights, so it can take time and requires sufficient disk space and GPU memory. Later runs in the same runtime can reuse cached weights and the in-memory pipeline. LangGraph uses an `InMemorySaver` checkpointer for this demo; sessions are lost when the Python process restarts.

## 2. Run locally

A CUDA-compatible GPU is recommended. Install a PyTorch build that matches your CUDA environment using the official PyTorch installation selector, then:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env`, add your Groq key, and set `MODEL_ID` to the checkpoint you intend to use. Then run:

```bash
python app.py
```

Open the local Gradio URL printed in the terminal.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | API key for prompt generation/refinement | Required |
| `GROQ_MODEL` | Groq LLM model ID | `openai/gpt-oss-20b` |
| `MODEL_ID` | Hugging Face Diffusers model ID | SD 1.5 |
| `GRADIO_SHARE` | Create a temporary public Gradio link | `false` |
| `OUTPUT_DIR` | Where images and metadata are saved | `outputs` |
| `LOW_VRAM_MODE` | Enable CPU offloading to reduce GPU memory use | `false` |

## Important notes

- The app uses a pretrained model; it does not train Stable Diffusion.
- The default model and image dimensions are a baseline. Keep the model already working in your Colab notebook if you have one.
- If using SDXL, use a suitable GPU and adjust image dimensions/memory settings accordingly.
- `LOW_VRAM_MODE=true` enables Accelerate CPU offloading to reduce peak VRAM usage, usually at the cost of slower inference.
- Attention slicing is intentionally not enabled by default. PyTorch 2+ uses scaled dot-product attention (SDPA) by default, and Diffusers warns that combining SDPA with attention slicing can cause substantial slowdowns.
- For a small GPU, begin with one image per generation and lower dimensions before enabling CPU offload.
- Model licenses and acceptable-use terms apply. Review the model card/license before using generated images commercially.
- Never commit `.env`, API keys, generated private images, or downloaded model weights.
- The demo uses LangGraph `InMemorySaver`, which is suitable for interactive Colab sessions but is not durable across process restarts. Use a SQLite or PostgreSQL checkpointer for a deployed multi-session application.
- A GitHub repository stores source code; it does not keep a Colab GPU session running. A temporary Gradio share URL also stops when the runtime/session ends.

## Run validation tests

```bash
pytest -q
```

## Future improvements

- Adaptive questions based on the selected image purpose.
- Reference-image generation and inpainting.
- Brand kits and consistent campaign generation.
- Visual Critic node with CLIP-based prompt/image alignment evaluation and human preference tests.
- Durable SQLite/PostgreSQL checkpointing for sessions that must survive server restarts.

## References

- [Hugging Face Diffusers](https://huggingface.co/docs/diffusers)
- [Groq API documentation](https://console.groq.com/docs)
- [Gradio documentation](https://www.gradio.app/docs)
- [LangGraph interrupts and human-in-the-loop](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph persistence and checkpointers](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Stable Diffusion v1.5 model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
