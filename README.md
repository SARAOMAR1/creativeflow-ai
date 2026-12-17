# CreativeFlow AI 🎨

**An agentic text-to-image studio that turns a user's creative brief into optimized Stable Diffusion prompts and generated images.**

CreativeFlow AI guides users through a short questionnaire instead of requiring them to write a detailed image-generation prompt. A Groq-powered Prompt Engineer creates a structured creative brief and positive/negative prompts. LangGraph manages the workflow, pauses for human review, supports iterative prompt refinement, and runs image generation through Hugging Face Diffusers.

> **Project status:** MVP / portfolio project. The application uses a pretrained diffusion model; it does not train Stable Diffusion from scratch.

## Demo

Add your own screenshots to `assets/demo/` using the filenames below. These image paths are placeholders until you add the screenshots.

| Questionnaire | Prompt review and refinement |
|---|---|
| ![Creative questionnaire](assets/demo/questionnaire.png) | ![Prompt review](assets/demo/prompt-review.png) |

**Generated image gallery**

![Generated image gallery](assets/demo/generated-gallery.png)

## Features

- **Questionnaire-driven input:** collect the image purpose, subject, key details, visual style, setting, mood, color palette, composition, aspect ratio, and things to avoid.
- **LLM prompt engineering:** use Groq structured output to produce a creative brief, positive prompt, and negative prompt.
- **Human review:** let the user inspect and edit the prompts before generation.
- **Conversational refinement:** accept a natural-language change request and revise the prompts while preserving requirements that were not changed.
- **LangGraph orchestration:** manage shared workflow state, human-in-the-loop pause/resume, and conditional routing.
- **Text-to-image generation:** generate images using a pretrained Stable Diffusion-compatible model through Hugging Face Diffusers.
- **Generation metadata:** save the model ID, prompts, seed, dimensions, inference steps, and guidance scale with the generated files.

## Workflow architecture

```mermaid
flowchart TD
    A[Gradio questionnaire] --> B[Validate brief node]
    B --> C[Create prompts node - Groq LLM]
    C --> D[Human review - LangGraph interrupt]
    D -->|User requests changes| E[Refine prompts node]
    E --> D
    D -->|User approves| F[Image generation node - Diffusers]
    F --> G[Image gallery and metadata]
```

Gradio is the user interface. **LangGraph owns the workflow state and transitions**: it validates the brief, creates prompts, pauses for review, routes refinement requests back to the review step, and continues to image generation after approval.

## Tech stack

- Python
- Gradio — user interface
- LangGraph — stateful workflow, conditional routing, and human-in-the-loop
- Groq API — LLM-powered prompt creation and refinement
- Hugging Face Diffusers — text-to-image inference
- PyTorch — model execution
- pytest — unit and workflow tests

## Run in Google Colab

A CUDA-enabled GPU runtime is required by the current image-generation implementation.

1. Open a new notebook in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → GPU**.
3. Clone the repository and move into its directory:

   ```python
   !git clone https://github.com/SARAOMAR1/creativeflow-ai.git
   %cd /content/creativeflow-ai
   ```

4. Install the project dependencies:

   ```python
   %pip install -r requirements.txt
   ```

5. In the Colab left sidebar, open **Secrets** (key icon), add a secret named `GROQ_API_KEY`, paste your Groq API key, and enable notebook access.
6. Load the key without printing it:

   ```python
   import os
   from google.colab import userdata

   os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
   os.environ["GRADIO_SHARE"] = "true"
   ```

7. Keep the model ID that you have verified in your environment. To use the repository default explicitly:

   ```python
   os.environ["MODEL_ID"] = "stable-diffusion-v1-5/stable-diffusion-v1-5"
   ```

8. Launch the app:

   ```python
   %run app.py
   ```

The first run downloads the model weights and may take time. It also requires sufficient disk space and GPU memory. The optional `GRADIO_SHARE=true` setting creates a temporary public share link; anyone with that link may be able to access the running demo. Do not use it for private inputs.

## Run locally

A CUDA-compatible GPU is required by the current image-generation implementation. Install a PyTorch build that matches your CUDA environment using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   On macOS/Linux, activate it with:

   ```bash
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your own Groq API key. Do not commit `.env`.
4. Set `MODEL_ID` to a model checkpoint supported by Diffusers and available to your environment.
5. Start the application:

   ```bash
   python app.py
   ```

6. Open the local Gradio URL printed in the terminal.

## Configuration

| Environment variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | API key for prompt creation and refinement | Required |
| `GROQ_MODEL` | Groq chat model ID | `openai/gpt-oss-20b` |
| `MODEL_ID` | Hugging Face Diffusers model ID | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| `GRADIO_SHARE` | Create a temporary public Gradio share URL | `false` |
| `OUTPUT_DIR` | Directory for generated images and metadata | `outputs` |
| `LOW_VRAM_MODE` | Enable model CPU offloading to reduce VRAM use | `false` |

## Run tests

Run from the repository root:

```bash
python -m pytest -q
```

The tests cover refinement input validation, workflow routing, and the LangGraph workflow. A skipped integration test should be reviewed in the test output; do not interpret a skipped test as a pass.

## Important notes and limitations

- The project uses a **pretrained** Stable Diffusion-compatible model; it does not train or fine-tune the diffusion model.
- Image generation currently requires CUDA. Start with fewer images and lower dimensions if GPU memory is limited.
- `LOW_VRAM_MODE=true` enables model CPU offloading. This can reduce peak GPU memory use, but it may slow down inference.
- Attention slicing is not enabled by default because PyTorch 2+ can use memory-efficient scaled dot-product attention (SDPA); enabling both may slow inference.
- The current LangGraph demo uses `InMemorySaver`. Workflow checkpoints are held in memory and are not durable across application restarts. A SQLite or PostgreSQL checkpointer would be a future improvement for persistent sessions.
- The Gradio share URL is temporary and stops when the runtime ends. Publishing the source code on GitHub does not host the application or keep a Colab GPU session running.
- Review the model card and license for the checkpoint you choose, especially before commercial use.
- Never commit API keys, `.env`, private generated images, or downloaded model weights.

## Future improvements

- Adaptive follow-up questions based on the selected image purpose.
- Reference-image generation and inpainting.
- Brand kits and consistent campaign generation.
- A Visual Critic node with CLIP-based prompt/image alignment evaluation and human preference tests.
- Durable SQLite/PostgreSQL checkpointing for sessions that must survive process restarts.
- Deployment to a persistent GPU-backed hosting environment.

## References

- [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview)
- [LangGraph interrupts and human-in-the-loop](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph persistence and checkpointers](https://docs.langchain.com/oss/python/langgraph/persistence)
- [Groq API documentation](https://console.groq.com/docs)
- [Hugging Face Diffusers documentation](https://huggingface.co/docs/diffusers)
- [Gradio documentation](https://www.gradio.app/docs)
- [PyTorch installation guide](https://pytorch.org/get-started/locally/)

---

Built as an AI engineering portfolio project.
