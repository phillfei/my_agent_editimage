## image_edit_agent – Multi-Agent Image Generation System

This project follows the design in `plan.txt` and builds a **multi-agent, evaluation-driven closed-loop** image generation system.  
The overall loop is:

Generate → Evaluate → Decide → Refine → Re-evaluate → Converge

### Roles & Modules

- **Main Agent (dialog & orchestration hub)**: the single entry point for user interaction; maintains the task goal, orchestrates sub-agents, and controls loop termination.
- **Generator Agent (generation plan compiler, LLM)**: compiles natural-language goals into a structured generation plan (prompt, phrases, normalized bbox, seed, num_images, steps).
- **Evaluator Agent (vision-language evaluator, VLM)**: evaluates candidate images on semantics and visual quality, outputs issue analysis, object list with bboxes, and suggested actions (inpaint / edit / retry / accept).
- **Inpaint Agent (local inpaint compiler, LLM)**: based on evaluation results and user confirmation, produces SDXL-compatible inpaint plans for local edits.
- **Editor Agent (structural edit compiler, LLM)**: converts user editing intents into structured edit steps (add / remove / modify objects or background), then maps them into a sequence of inpaint operations.
- **Refiner (quality enhancement module)**: improves sharpness, texture, and perceived visual quality of the whole image.

### Tech Stack

- **Language**: Python 3.10+
- **Model service**: ModelScope (Qwen series LLM / VLM and image models)
- **Dependency management**: `requirements.txt`
- **Configuration**: `config.py`  
  - Does not read from environment variables anymore.  
  - All critical settings (API key / URLs / model names, etc.) **have no default values** and must be filled by the user in the PyQt6 GUI.  
  - If you don’t use the GUI, you can still fill the `DEFAULT_*` constants directly in `config.py`.
- **Data structures**: `pydantic` models for generation plans, evaluation results, edit plans, etc.
- **Keyword translation**: Python-side translation library (e.g. `deep-translator`) instead of LLMs, to convert English keywords into Simplified Chinese for display.
- **Local GUI**: PyQt6, a desktop UI that replaces the original browser-based web frontend.

### Quick Start

1. Create and activate a virtual environment (optional but recommended):

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows PowerShell
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the FastAPI backend (keep it running):

```bash
python -m image_edit_agent
```

4. Start the local PyQt6 console UI:

```bash
python -m image_edit_agent.gui
```

5. In the popup configuration dialog, manually fill in the following fields (**no default values are provided; you must fill them yourself**):

- ModelScope API Key (e.g. `ms-xxxxxx`)
- ModelScope Base URL (e.g. `https://api-inference.modelscope.cn`)
- LLM model name (e.g. `Qwen/Qwen3-8B`)
- VLM model name (e.g. `Qwen/Qwen3.5-27B`)
- Image model name (e.g. `Qwen/Qwen-Image`)
- Editor Base URL (if you have a separate image-editing service)
- Editor API Key (if applicable)

After you click **OK**, these values are written into the global `CONFIG`, and all subsequent model calls will use this configuration.

### Project Structure (Overview)

```text
image_edit_agent/
  plan.txt
  README.md
  requirements.txt
  image_edit_agent/
    __init__.py
    config.py
    api.py
    gui.py
    schemas.py
    utils/
      __init__.py
      translator.py
    clients/
      __init__.py
      llm_client.py
      vlm_client.py
      image_client.py
    agents/
      __init__.py
      main_agent.py
      generator_agent.py
      evaluator_agent.py
      inpaint_agent.py
      editor_agent.py
      refiner_agent.py
```

The current codebase focuses on implementing the **skeleton and interfaces** of these modules so that you can run a full closed loop from natural-language instructions to “pseudo-execution”. You can later replace each Agent’s internal logic with your real business rules and model parameters.
