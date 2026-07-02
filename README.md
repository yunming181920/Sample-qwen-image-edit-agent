# Qwen-Image-Agent

A reproduction-in-spirit of [Qwen-Image-Agent (Zhang et al., 2026)](https://arxiv.org/abs/2606.26907) — a unified agentic framework that bridges the **Context Gap** between sparse user requests and the rich generation context that an image model actually needs.

The agent treats the user request as *partial context* and progressively builds the full *generation context* through **Context-Aware Planning** + **Context Grounding**, before handing off to a renderer.

**Single ComfyUI backend**: text reasoning, multimodal reasoning, and image generation all run through ComfyUI on the same machine. No external API keys required.

## Architecture

One ComfyUI process serves both roles:

| Component | Role | Lifetime |
|---|---|---|
| Qwen-Image-Edit 2511 FP8 + Lightning 4-step LoRA | Image generation | Loaded on demand by ComfyUI's model manager |
| Qwen35Persistent custom node | Qwen3.5 (LLM + VLM) via persistent `llama-server` subprocess | Lazy-started on first inference call; reused thereafter |

The `Qwen35Persistent` node (`comfyui_nodes/qwen35_persistent/`) spawns `llama-server` once per ComfyUI process and reuses it for every LLM/VLM call. The subprocess lives in ComfyUI's process tree and is reaped via `atexit` when ComfyUI exits.

ComfyUI manages its own VRAM. On 16 GB GPUs, Qwen3.5-9B Q4_K_M (~6 GB) and the FP8 edit model (~10 GB working set) coexist; drop to Qwen3.5-4B if headroom is tight.

## Pipeline

```
UserContext (text + optional reference images)
  │
  ├─ 1. Information-level Planning   identify missing context
  │
  ├─ 2. Context Grounding            gather missing context in parallel
  │     ├─ Reason    commonsense / logical (text)        visual (Qwen3.5 + image)
  │     ├─ Search    web (DuckDuckGo + Qwen3.5 summary)  image (per-image Qwen3.5 scoring)
  │     ├─ Memory    conversation history + user profile
  │     └─ Feedback  Qwen3.5 checklist evaluation (iterative)
  │
  ├─ 3. Content-level Planning       rewrite into a detailed prompt
  │
  ├─ 4. Generation                   ComfyUI Qwen-Image-Edit 2511 + Lightning 4-step
  │       ↓
  │    Feedback                      VLM evaluates; if fail → back to 3, max N rounds
  │
  └─ 5. Generation-level Planning    multi-image allocation (hook for future)
```

All LLM/VLM calls (planning, grounding, feedback) go through `QwenClient` → ComfyUI HTTP → `Qwen35Persistent` node → `llama-server` subprocess. Image generation goes through ComfyUI's standard `KSampler` path.

## What works end-to-end

| Module | Backend | Status |
|---|---|---|
| Information-level Planning | ComfyUI (Qwen35Persistent → llama-server) | ✅ |
| Content-level Planning | ComfyUI (Qwen35Persistent) | ✅ |
| Web Search grounding | DuckDuckGo + Bing fallback, Qwen3.5 summary | ✅ |
| Reason (commonsense / logical) | ComfyUI (Qwen35Persistent) | ✅ |
| Reason (visual) | ComfyUI (Qwen35Persistent, vision workflow) | ✅ |
| Memory (text-only) | JSON store | ✅ |
| Generation | ComfyUI + Qwen-Image-Edit 2511 FP8 + Lightning 4-step LoRA | ✅ |
| Feedback loop | ComfyUI (Qwen35Persistent vision eval) | ✅ |
| Image Search rerank | Per-image Qwen3.5 scoring (ComfyUI vision workflow) | ✅ |
| Multi-image edit | ComfyUI `qwen_image_edit_multi.json` + web-searched refs | ✅ |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Set QWEN35_MODEL / QWEN35_MMPROJ to point at your GGUF files (defaults match
# the layout below).
```

### ComfyUI dependencies

1. **ComfyUI** itself running on `COMFYUI_ENDPOINT` (default `http://localhost:8188`). Run ComfyUI from this project directory so `python-dotenv` picks up `.env` for the custom node.
2. **Qwen-Image-Edit 2511 FP8** in `models/diffusion_models/`, plus a Qwen3-4B FP8 text encoder in `models/text_encoders/`, the Qwen-Image VAE in `models/vae/`, and a 4-step Lightning LoRA in `models/loras/`. Filenames are configured in `workflows/qwen_image_edit.json`.
3. **Qwen3.5-9B GGUF** + `mmproj-BF16.gguf` projector in `models/LLM/Qwen3.5-9B-GGUF/`.
4. **Qwen35Persistent custom node** — symlink from this repo into ComfyUI:

   ```bash
   ln -s /home/user/github/qwen-image-agent/comfyui_nodes/qwen35_persistent \
         /home/user/github/ComfyUI/custom_nodes/qwen35_persistent
   ```

   Restart ComfyUI and verify:

   ```bash
   curl -s http://localhost:8188/object_info/Qwen35Persistent | head
   ```

5. **[ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)** (pysssss) — provides `ShowText|pysssss` to surface text output via the history API.
6. **`llama-server`** binary built from llama.cpp source with HIP/ROCm (for AMD GPUs) or CUDA (for NVIDIA). Set `QWEN35_LLBIN` to its absolute path.

### Supported Qwen3.5 models

Any Qwen3.5 GGUF works — point `QWEN35_MODEL` at it. Smaller models fit more comfortably alongside the image model on 16 GB GPUs:

- `Qwen3.5-0.8B` (~2 GB FP16)
- `Qwen3.5-2B` (~5 GB FP16)
- `Qwen3.5-4B` (~9 GB FP16) — recommended if 9B is tight
- `Qwen3.5-9B` (~20 GB FP16, ~7 GB at 4-bit) — default, best quality

The custom node reads its config directly from environment variables (`QWEN35_*`), so the ComfyUI process must see them. Either run ComfyUI from this directory, or symlink/copy `.env` into the ComfyUI working directory.

## Usage

```python
import asyncio
from agent import QwenImageAgent, UserContext

async def main():
    agent = QwenImageAgent()
    user_ctx = UserContext(
        prompt="Generate a stock information card for Amazon.com Inc. (AMZN) on 2023-08-04.",
        reference_images=[],            # path or URL list
        user_id="demo_user",
    )
    result = await agent.run(user_ctx)
    print(result.final_image_path)
    for step in result.trajectory.steps:
        print(step)

asyncio.run(main())
```

CLI:

```bash
python main.py --prompt "Draw a parking lot with 5 red cars, 3 blue cars, and 2 black cars." \
               --output ./out.png
```

Multi-image search-edit demo:

```bash
python -m examples.demo
```

## Project layout

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_persistent/    # ComfyUI custom node (symlink into ComfyUI/custom_nodes/)
│       ├── __init__.py
│       ├── server.py         # PersistentServer: llama-server subprocess + chat
│       ├── node.py           # Qwen35Persistent ComfyUI node
│       └── README.md
├── agent/
│   ├── core.py               # QwenImageAgent orchestrator
│   ├── state.py              # UserContext / GenerationContext / Trajectory
│   ├── planner.py            # Information / Content / Generation level planning
│   ├── grounding.py          # Reason / Search / Memory / Feedback grounding
│   ├── qwen_client.py        # Qwen3.5 (text + vision) via ComfyUI HTTP
│   ├── comfyui_client.py     # ComfyUI HTTP client (image gen + text workflows)
│   ├── web_search.py         # DuckDuckGo + Bing fallback wrapper
│   └── memory_store.py       # Persistent text memory
├── workflows/
│   ├── qwen_image_edit.json        # Single-image Qwen-Image-Edit 2511 + Lightning 4-step
│   ├── qwen_image_edit_multi.json  # Multi-image (TextEncodeQwenImageEditPlus)
│   ├── qwen35_text.json            # Qwen3.5 text inference → ShowText
│   └── qwen35_vision.json          # Qwen3.5 vision inference → ShowText
├── data/
│   └── memory/               # JSON memory store (auto-created)
├── config.py
├── main.py
└── examples/
    └── demo.py
```

## Differences from the paper

| Paper | This repo |
|---|---|
| MLLM = GPT-5.5-0424 (cloud API) | Qwen3.5-9B GGUF via ComfyUI persistent subprocess (fully local) |
| Google Search API + Jina | DuckDuckGo + Bing fallback (no API key needed) |
| Qwen-Image-2.0 backbone | Qwen-Image-Edit 2511 FP8 + Lightning 4-step LoRA |
| Multimodal memory retriever | Text-only JSON memory |
| Trained components | None — pure prompt/tool orchestration |

## License

MIT.
