# TUTORIAL — Deploy & Use Qwen-Image-Agent

End-to-end walkthrough: install dependencies, wire up ComfyUI, run the agent on a real prompt. Tested on AMD ROCm (RX 9070 XT, 16 GB) and should work on NVIDIA CUDA with the same steps.

Total setup time: ~30 minutes (mostly model downloads). First agent run: ~3 minutes (cold model load + image gen).

---

## 1. What you need

| Component | Why | Notes |
|---|---|---|
| GPU with ≥ 16 GB VRAM | Host Qwen3.5-9B + Qwen-Image-Edit FP8 simultaneously | 8 GB works if you drop to Qwen3.5-4B |
| ComfyUI running locally | Single backend for LLM/VLM + image gen | Tested on ROCm 7.2 / CUDA 12.x |
| `llama-server` binary | Spawned by the custom node for Qwen3.5 inference | Build from llama.cpp source |
| ~30 GB disk for models | Qwen3.5 GGUF + mmproj + Qwen-Image-Edit FP8 + VAE + TE + LoRA | See §3 for exact files |
| Python ≥ 3.10 | For the agent code | 3.13 tested |

Optional but recommended:
- **Bing reachable from your network** (used for image search; works directly from CN, no proxy needed)
- **ComfyUI-Custom-Scripts (pysssss)** installed — provides the `ShowText|pysssss` node that surfaces Qwen3.5 text output via the history API

---

## 2. Clone & install

```bash
git clone <your-fork-or-this-repo> qwen-image-agent
cd qwen-image-agent
pip install -r requirements.txt
```

`requirements.txt` is intentionally minimal (httpx, ddgs, python-dotenv, pydantic, Pillow) — the agent itself doesn't need torch. Torch lives in ComfyUI's venv.

---

## 3. Download models

Drop these under your ComfyUI `models/` directory:

```
models/
├── diffusion_models/
│   └── Qwen_Image_Edit_2511_FP8_ComfyUI_FP8.safetensors   (~10 GB)
├── text_encoders/
│   └── qwen_2.5_vl_7b_fp8_scaled.safetensors              (~7 GB)
├── vae/
│   └── qwen_image_vae.safetensors                          (~250 MB)
├── loras/
│   └── Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors   (~80 MB)
└── LLM/
    └── Qwen3.5-9B-GGUF/
        ├── Qwen3.5-9B-Q4_K_M.gguf                          (~5.7 GB)
        └── mmproj-BF16.gguf                                 (~880 MB)
```

Sources:
- **Qwen-Image-Edit 2511 FP8**: search Hugging Face for `Qwen/Qwen-Image-Edit-2511` (FP8 ComfyUI checkpoint)
- **Lightning 4-step LoRA**: community upload `Qwen-Image-Edit-2511-Lightning-4steps`
- **Qwen3.5-9B GGUF + mmproj**: `Qwen/Qwen3.5-9B-GGUF` (pick Q4_K_M for 16 GB GPUs; Q8_0 for 24 GB+)

If you have less than 16 GB VRAM, swap to **Qwen3.5-4B GGUF** (~3 GB at Q4) — the persistent subprocess will use 3 GB instead of 6, leaving more room for the image model.

---

## 4. Build `llama-server`

The custom node spawns `llama-server` (the persistent-server variant of llama.cpp) as a subprocess to serve Qwen3.5 over OpenAI-compatible HTTP.

```bash
git clone https://github.com/ggerov/llama.cpp
cd llama.cpp

# AMD ROCm
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGET=gfx1201  # adjust to your arch
cmake --build build --target llama-server -j

# NVIDIA CUDA
cmake -B build -DGGML_CUDA=ON
cmake --build build --target llama-server -j
```

The binary ends up at `build/bin/llama-server`. Note its absolute path — you'll set `QWEN35_LLBIN` to it.

To find your AMD GPU arch: `rocminfo | grep gfx` (typical values: `gfx1101` for RX 7900, `gfx1201` for RX 9070).

---

## 5. Configure `.env`

```bash
cp .env.example .env
```

Edit `.env` and verify these at minimum:

```dotenv
# Where ComfyUI listens
COMFYUI_ENDPOINT=http://localhost:8188
COMFYUI_TIMEOUT=1800

# llama-server binary you built in §4
QWEN35_LLBIN=/home/USER/github/llama.cpp/build/bin/llama-server
QWEN35_MODEL=/home/USER/github/ComfyUI/models/LLM/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf
QWEN35_MMPROJ=/home/USER/github/ComfyUI/models/LLM/Qwen3.5-9B-GGUF/mmproj-BF16.gguf
QWEN35_HOST=127.0.0.1
QWEN35_PORT=8082
QWEN35_NGL=99
QWEN35_CTX=8192
QWEN35_START_TIMEOUT=180

# Sampling defaults (passed to every Qwen3.5 call)
LLM_MAX_TOKENS=1024
LLM_TEMPERATURE=0.7
LLM_TOP_P=0.8
LLM_TOP_K=20
LLM_REPEAT_PENALTY=1.0

# Feedback loop iterations (set to 0 to skip self-review for speed)
MAX_FEEDBACK_ROUNDS=3

# Image search
WEB_SEARCH_LIMIT=5
IMAGE_SEARCH_LIMIT=5

# SKIP DuckDuckGo entirely (CN-friendly; image search goes straight to Bing)
WEB_SEARCH_DISABLE_DDG=1
```

---

## 6. Symlink the custom node into ComfyUI

The `comfyui_nodes/qwen35_persistent/` directory in this repo is a ComfyUI custom node. Symlink it so ComfyUI picks it up:

```bash
ln -s $(pwd)/comfyui_nodes/qwen35_persistent \
      /home/USER/github/ComfyUI/custom_nodes/qwen35_persistent
```

(Symlink, don't copy — that way `git pull` updates flow through.)

---

## 7. Start ComfyUI

ComfyUI must be started **from this project directory** so the custom node can read `.env` via `python-dotenv` (it needs the `QWEN35_*` variables in its process environment).

```bash
cd /home/USER/github/qwen-image-agent
set -a && source .env && set +a   # export env vars to shell

cd /home/USER/github/ComfyUI
python main.py --listen 127.0.0.1 --port 8188 \
  --output-directory /home/USER/github/qwen-image-agent/outputs \
  --input-directory  /home/USER/github/qwen-image-agent/data/search_refs
```

In a separate shell, verify the node registered:

```bash
curl -s http://127.0.0.1:8188/object_info/Qwen35Persistent | head -c 200
```

You should see JSON with `"Qwen35Persistent": {"input": {"required": {...}}`. If you get `{}` or empty, check ComfyUI's startup log — most likely a Python import error inside `qwen35_persistent/`.

---

## 8. First run (smoke test)

Verify the Qwen35Persistent node works end-to-end with a single text inference call:

```bash
cd /home/USER/github/qwen-image-agent
python -c "
import asyncio
from agent.comfyui_client import ComfyUIClient
from config import settings

async def main():
    async with ComfyUIClient() as comfy:
        text = await comfy.run_text_workflow(
            workflow_template_path=settings.qwen35_text_workflow_path,
            substitutions={
                '__SYSTEM__': 'Reply in one short sentence.',
                '__USER__': 'Say hi and tell me what 2+2 equals.',
                '__MAX_TOKENS__': '120',
                '__TEMPERATURE__': '0.300',
                '__TOP_P__': '0.800',
                '__TOP_K__': '20',
                '__REPEAT_PENALTY__': '1.000',
            },
        )
        print(text)

asyncio.run(main())
"
```

**Expected**: First call takes ~30-60 s (cold llama-server startup + GGUF load). Output is something like `你好！2+2 等于 4。`. Subsequent calls should be 2-3 s.

If you see `ConnectionError` or 400 `Value 20 smaller than min of 64: max_tokens`, fix the substitution value (the node enforces `max_tokens >= 64`).

---

## 9. Run the agent end-to-end

### CLI

```bash
python main.py \
  --prompt "Replace the person's clothes with the Uniqlo UT Gojo Satoru Shueisha 100th anniversary t-shirt" \
  --reference /path/to/your/input.jpg \
  --output-dir ./outputs \
  --user-id me \
  --steps 4 \
  --cfg 1.0
```

Flags:
- `--prompt` / `-p` — user request (Chinese or English; both work)
- `--reference` / `-r` — input image path (repeatable; first one is the source to edit)
- `--output-dir` / `-o` — where final PNGs land (default `./outputs`)
- `--user-id` / `-u` — memory namespace (each user gets a separate history/profile under `data/memory/`)
- `--steps` — KSampler steps (4 for Lightning LoRA; 20-30 without)
- `--cfg` — classifier-free guidance (1.0 for Lightning; 7.0 without)
- `--seed` — for reproducibility (default random)
- `--negative` / `-n` — negative prompt
- `--verbose` / `-v` — debug logging
- `--trajectory` — dump full step-by-step JSON to stderr at the end

### Python API

```python
import asyncio
from agent import QwenImageAgent, UserContext

async def main():
    agent = QwenImageAgent()
    user_ctx = UserContext(
        prompt="Replace the person's clothes with the Uniqlo UT Gojo Satoru t-shirt",
        reference_images=["/path/to/input.jpg"],
        user_id="me",
        steps=4,
        cfg=1.0,
    )
    result = await agent.run(user_ctx, output_dir="./outputs")
    print(f"Final image: {result.final_image_path}")
    print(f"Feedback rounds: {len(result.feedback_history)}")
    for step in result.trajectory:
        print(step)

asyncio.run(main())
```

### What the agent does (typical run, ~3 min)

```
[Phase 1: planning + grounding, ~40 s]
   ├─ Information-level planning   (1 LLM call)
   ├─ Memory grounding             (history + profile)
   ├─ Reason grounding             (LLM, parallel with search)
   ├─ Image search                 (3 English queries via Bing, ~5 s)
   ├─ Download candidates          (~10 candidates, ~10 s)
   ├─ Comparative VLM rerank       (one 5-image batch call, ~15 s)
   ├─ Content-level planning       (intent classify + prompt template)
   
[Phase 2: image gen + feedback, ~90-130 s]
   ├─ ComfyUI Qwen-Image-Edit 2511 + Lightning 4-step (multi-image edit)
   ├─ VLM checklist evaluation
   └─ Re-render if fail (up to MAX_FEEDBACK_ROUNDS)
```

---

## 10. What you'll see in `outputs/`

```
outputs/qwen_edit_multi_00001_.png   # multi-image edit (when refs were found)
outputs/qwen_edit_00001_.png         # single-image edit (when no refs)
```

The numeric suffix is ComfyUI's counter — it grows by 1 each run. PNG is lossless, resolution matches the input image.

Reference images downloaded during grounding are kept under `data/search_refs/ref_NN.jpg` so you can see what the VLM picked.

---

## 11. Configuration knobs

All in `.env` (override per-run by exporting to shell first):

| Var | Default | Effect |
|---|---|---|
| `MAX_FEEDBACK_ROUNDS` | 3 | VLM checklist rounds. 0 = single render, fastest. |
| `WEB_SEARCH_LIMIT` | 5 | Web text results per query |
| `IMAGE_SEARCH_LIMIT` | 5 | Image candidates per query |
| `WEB_SEARCH_DISABLE_DDG` | 1 | Skip DuckDuckGo (GFW + most local proxies fail); image search goes straight to Bing |
| `WEB_SEARCH_RETRIES` | 3 | Retries per DDG call before fallback (ignored when `DISABLE_DDG=1`) |
| `MAX_DOWNLOADED_REFS` | 2 | How many top-ranked refs to pass to the multi-image edit workflow |
| `RERANK_BATCH` | 5 | Max candidates per comparative VLM call |
| `LLM_TEMPERATURE` | 0.7 | Default sampling temp for Qwen3.5 calls |

---

## 12. Troubleshooting

### `Qwen35Persistent` missing from `/object_info`

The custom node crashed at import. Check ComfyUI's startup log:

```bash
tail -200 /home/USER/github/qwen-image-agent/logs/comfyui.log | grep -A5 qwen35
```

Common cause: missing `httpx` in ComfyUI's venv. Fix:

```bash
/home/USER/miniconda3/envs/comfyui/bin/pip install httpx
```

(Adjust the python path to whatever venv/conda env runs ComfyUI.)

### `RuntimeError: Event loop is closed` (in agent)

Stale `httpx.AsyncClient` cached across event loops. Should not happen after `comfyui_client.py:http` was patched to recreate on loop change. If it does, file a bug with the traceback.

### `ConnectionError: llama-server is not running`

The persistent subprocess failed to start. Check:

```bash
cat /tmp/qwen35-llama-server.log
```

Common causes:
- Wrong model path in `.env` (`QWEN35_MODEL` doesn't exist)
- Wrong binary (`QWEN35_LLBIN` not built with ROCm/CUDA support)
- Port 8082 already in use by another process — change `QWEN35_PORT` and restart ComfyUI

### `Value <X> smaller than min of 64: max_tokens` (HTTP 400)

A planner/grounding call set `max_tokens` below the node's minimum. All call sites were already audited to use ≥ 64, but if you add a new one, don't go below.

### Image search returns nothing

- Check Bing is reachable: `curl -I https://cn.bing.com` should be 200
- If you're outside CN and want DDG back: unset `WEB_SEARCH_DISABLE_DDG` in `.env`
- The mihomo proxy at `127.0.0.1:7890` doesn't route DDG by default — fix mihomo's config or just leave DDG disabled

### OOM during image gen

llama-server holds ~6 GB for Qwen3.5-9B. Qwen-Image-Edit FP8 needs ~14 GB working set. On 16 GB GPUs, ComfyUI's lowvram mode handles this by offloading to CPU — slow (~130 s per render) but works.

To speed up:
- Switch to Qwen3.5-4B GGUF (~3 GB) → frees 3 GB → less lowvram thrashing → ~30 s per render
- Or stop the llama-server subprocess before image gen (defeats the persistent design, but possible via the `/health` and signal mechanisms)

### First LLM call takes > 60 s

Cold model load. The GGUF file is ~6 GB; disk cache misses are slow. After the first call, expect 2-3 s per LLM call. If the first call consistently exceeds `QWEN35_START_TIMEOUT`, raise it in `.env`.

### Generated image has identity bleed (hair/face changed when only clothes should change)

The reference image probably contains a different person's face/body. Two fixes:
1. The comparative VLM rerank already penalizes this (`face_present` in the scoring rubric) — check `data/search_refs/` to see what got through
2. Set `MAX_DOWNLOADED_REFS=1` to use a single, hand-trusted reference

---

## 13. Project layout (quick reference)

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_persistent/      # symlink into ComfyUI/custom_nodes/
│       ├── __init__.py         # NODE_CLASS_MAPPINGS
│       ├── server.py           # PersistentServer (llama-server subprocess)
│       ├── node.py             # Qwen35Persistent ComfyUI node
│       └── README.md
├── agent/
│   ├── core.py                 # QwenImageAgent orchestrator
│   ├── planner.py              # Information / Content / Generation planning
│   ├── grounding.py            # Reason / Search / Memory / Feedback grounding
│   ├── qwen_client.py          # Qwen3.5 (text + vision) via ComfyUI HTTP
│   ├── comfyui_client.py       # ComfyUI HTTP client
│   ├── web_search.py           # DDG (optional) + Bing image search
│   ├── memory_store.py         # Per-user JSON memory
│   └── state.py                # UserContext / AgentState / Trajectory
├── workflows/
│   ├── qwen35_text.json        # Qwen3.5 text-only inference → ShowText
│   ├── qwen35_vision.json      # Qwen3.5 vision (1 image) → ShowText
│   ├── qwen_image_edit.json    # Single-image Qwen-Image-Edit
│   └── qwen_image_edit_multi.json  # Multi-image (TextEncodeQwenImageEditPlus)
├── data/
│   ├── memory/<user_id>/       # JSON history + profile per user
│   └── search_refs/            # Downloaded reference images (per run)
├── outputs/                    # Generated PNGs
├── logs/                       # agent.log + comfyui.log (when redirected)
├── examples/
│   └── demo.py                 # Example end-to-end call
├── config.py                   # .env loader, typed Settings
├── main.py                     # CLI entrypoint
├── .env                        # Your local config (not in git)
├── .env.example                # Template — copy to .env
├── requirements.txt
├── README.md                   # High-level overview
└── TUTORIAL.md                 # This file
```

---

## 14. Next steps

- Read `README.md` for the high-level architecture and how it maps to the paper
- Read `comfyui_nodes/qwen35_persistent/README.md` for custom-node internals
- To swap in a different LLM (e.g., Qwen3-32B), point `QWEN35_MODEL`/`QWEN35_MMPROJ` at new files — the rest of the stack doesn't change
- To swap the image model, edit `workflows/qwen_image_edit.json` to point at a different `UNETLoader` checkpoint

If something breaks, the trajectory dump (`--trajectory` flag) + agent log (`-v`) is the fastest way to see where.
