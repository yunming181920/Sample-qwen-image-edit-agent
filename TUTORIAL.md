# TUTORIAL — Deploy & Use Qwen-Image-Agent

> 🌐 **语言 / Language：** [English](#en) ｜ [简体中文](#zh)

---

<a id="en"></a>

# TUTORIAL — Deploy & Use Qwen-Image-Agent

End-to-end walkthrough: install dependencies, wire up ComfyUI, run the agent on a real prompt. Tested on AMD ROCm (RX 9070 XT, 16 GB) and should work on NVIDIA CUDA with the same steps.

Total setup time: ~30 minutes (mostly model downloads). First agent run: ~3 minutes (cold model load + image gen).

---

## 1. What you need

| Component | Why | Notes |
|---|---|---|
| GPU with ≥ 16 GB VRAM | Qwen-Image-Edit FP8 lives here | The LLM runs on CPU by default, so the GPU is dedicated to image gen |
| ComfyUI running locally | Image generation backend + HTTP forwarder to llama-server | Tested on ROCm 7.2 / CUDA 12.x |
| `llama-server` binary | Spawned by the **agent process** for Qwen3.5 inference (CPU mode default) | Build from llama.cpp source |
| ≥ 8-core CPU + 32 GB RAM | CPU inference for Qwen3.5-9B Q4_K_M | Slower than GPU but coexists peacefully with diffusion model |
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

If you have less than 16 GB VRAM, swap to **Qwen3.5-4B GGUF** (~3 GB at Q4) — the agent-owned subprocess will use 3 GB instead of 6.

---

## 4. Build `llama-server`

The agent process spawns `llama-server` (the persistent-server variant of llama.cpp) as a subprocess to serve Qwen3.5 over OpenAI-compatible HTTP. The agent owns the lifecycle: every `QwenClient.chat*()` call does `ensure_running() → call → stop()` by default, so VRAM is freed for Qwen-Image-Edit between calls. ComfyUI is just an HTTP forwarder — it doesn't spawn or manage `llama-server` anymore.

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
# 0 = run LLM on CPU (default; no VRAM contention with image gen).
# Set to 99 to put layers on GPU; then also enable the offload flags below.
QWEN35_NGL=0
QWEN35_CTX=8192
QWEN35_START_TIMEOUT=180
QWEN35_IDLE_TIMEOUT=0   # 0 = never auto-kill in CPU mode

# Only consulted when QWEN35_NGL>0 (GPU mode). In CPU mode these are no-ops.
QWEN35_OFFLOAD_AFTER_CALL=0
QWEN35_FREE_COMFYUI_BEFORE_CALL=0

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

ComfyUI must be started **from this project directory** so `python-dotenv` loads `.env` — it only needs `QWEN35_HOST` / `QWEN35_PORT` (to know where `llama-server` lives), but sourcing `.env` here keeps both processes consistent.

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

The agent process owns `llama-server`, so smoke tests must go through `QwenClient` (which calls `VLMServer.ensure_running()` before the call and `after_call()` after). Calling `ComfyUIClient` directly will fail because no one spawned `llama-server`.

```bash
cd /home/USER/github/qwen-image-agent
set -a && source .env && set +a   # the agent reads QWEN35_* to spawn llama-server
python -c "
import asyncio
from agent.comfyui_client import ComfyUIClient
from agent.qwen_client import QwenClient

async def main():
    async with ComfyUIClient() as comfy:
        q = QwenClient(comfyui=comfy)
        text = q.chat(
            system='Reply in one short sentence.',
            user='Say hi and tell me what 2+2 equals.',
            temperature=0.3,
            max_tokens=120,
        )
        print(text)

asyncio.run(main())
"
```

**Expected**: ~30-60 s on first call (cold llama-server startup + GGUF load + KSampler cold cache). Output is something like `你好！2+2 等于 4。`. With the default `QWEN35_OFFLOAD_AFTER_CALL=1`, every call pays this cold-start tax — the subprocess is killed at the end of each call to free VRAM.

If you see `RuntimeError: llama-server not reachable at http://127.0.0.1:8082 (agent must spawn it via VLMServer.ensure_running())`, the agent failed to spawn the subprocess. Check `/tmp/qwen35-llama-server.log`.

### Multi-turn smoke test

The Qwen3.5 backend also supports **multi-turn** chat — pass a full OpenAI-style
`messages` list and the model remembers earlier turns. Quick check:

```bash
cd /home/USER/github/qwen-image-agent
set -a && source .env && set +a
python -c "
import asyncio
from agent.comfyui_client import ComfyUIClient
from agent.qwen_client import QwenClient

async def main():
    async with ComfyUIClient() as comfy:
        q = QwenClient(comfyui=comfy)
        out = q.chat_messages(messages=[
            {'role': 'system', 'content': 'You are a terse assistant.'},
            {'role': 'user', 'content': 'My favorite color is teal.'},
            {'role': 'assistant', 'content': 'Got it — your favorite color is teal.'},
            {'role': 'user', 'content': 'What is my favorite color? Answer with just the color name.'},
        ], temperature=0.0, max_tokens=64)
        print(out)

asyncio.run(main())
"
```

**Expected**: `Teal` (proves multi-turn history is preserved). If you see
something unrelated, the most likely cause is the `__MESSAGES_JSON__` token
being stripped by an old workflow file — make sure
`workflows/qwen35_text.json` includes `"messages_json": "__MESSAGES_JSON__"`.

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

### Streamlit multi-turn chat UI

For interactive multi-turn editing ("draw a corgi", → "add a red bow tie",
→ "now make it sunset"), use the chat UI. It chains each turn's output into
the next turn's source automatically, and forwards full conversation history
to Qwen3.5 via the new `__MESSAGES_JSON__` token so the LLM gets real
multi-turn context.

```bash
pip install streamlit    # once, into the same env as the agent
streamlit run streamlit_app.py
# → Open http://localhost:8501 (or http://<your-host>:8501 from another machine)
```

`.streamlit/config.toml` already pins the defaults — `0.0.0.0:8501`, headless,
no usage stats. Override per-launch with `--server.port 8555` etc.

In the UI:
- Type a prompt + (optional) image upload → press Enter.
- The previous turn's output is automatically reused as the source when you
  don't upload a new image. Toggle this off in the sidebar if you want each
  prompt to stand alone.
- Each assistant bubble has an "Agent log" expander showing every phase
  transition for that turn.
- Outputs land in `outputs/chat/`; uploads in `outputs/chat/uploads/`.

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
| `QWEN35_OFFLOAD_AFTER_CALL` | 1 | Kill `llama-server` after every chat() call to free VRAM for image gen. 0 = keep weights resident. |
| `QWEN35_IDLE_TIMEOUT` | 30 | When offload is off, auto-kill `llama-server` after N idle seconds. 0 = never. |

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

### `RuntimeError: llama-server not reachable at http://127.0.0.1:8082`

The agent-owned `llama-server` subprocess either failed to start or was killed. Check:

```bash
cat /tmp/qwen35-llama-server.log
```

Common causes:
- Wrong model path in `.env` (`QWEN35_MODEL` doesn't exist)
- Wrong binary (`QWEN35_LLBIN` not built with ROCm/CUDA support)
- Port 8082 already in use by another process — change `QWEN35_PORT` (and update both processes)
- You bypassed `QwenClient` and called `ComfyUIClient` directly — the Qwen35Persistent node is now an HTTP forwarder, not a spawner. Always go through `QwenClient` so `VLMServer` can manage the subprocess.

### `Value <X> smaller than min of 64: max_tokens` (HTTP 400)

A planner/grounding call set `max_tokens` below the node's minimum. All call sites were already audited to use ≥ 64, but if you add a new one, don't go below.

### Image search returns nothing

- Check Bing is reachable: `curl -I https://cn.bing.com` should be 200
- If you're outside CN and want DDG back: unset `WEB_SEARCH_DISABLE_DDG` in `.env`
- The mihomo proxy at `127.0.0.1:7890` doesn't route DDG by default — fix mihomo's config or just leave DDG disabled

### OOM during image gen

The default `QWEN35_OFFLOAD_AFTER_CALL=1` already kills `llama-server` between calls so VRAM is freed for image gen. If you still see OOM:
- Check no other process holds VRAM (`rocm-smi` / `nvidia-smi`)
- Switch to Qwen3.5-4B GGUF (~3 GB)
- If you set `QWEN35_OFFLOAD_AFTER_CALL=0`, the idle timer (`QWEN35_IDLE_TIMEOUT=30`) is your backstop — lower it if image gen overlaps with the resident LLM.

### Every LLM call takes > 30 s

This is the cold-start cost of `QWEN35_OFFLOAD_AFTER_CALL=1` — `llama-server` is killed after each call, so every call pays the GGUF load. If your workflow clusters many LLM calls together, set `QWEN35_OFFLOAD_AFTER_CALL=0` to keep weights resident and rely on the idle timer instead.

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
│       ├── server.py           # Qwen35HTTPClient (pure HTTP forwarder)
│       ├── node.py             # Qwen35Persistent ComfyUI node
│       └── README.md
├── agent/
│   ├── core.py                 # QwenImageAgent orchestrator
│   ├── planner.py              # Information / Content / Generation planning
│   ├── grounding.py            # Reason / Search / Memory / Feedback grounding
│   ├── qwen_client.py          # Qwen3.5 (text + vision) via ComfyUI HTTP; wraps each call with VLMServer lifecycle
│   ├── vlm_server.py           # VLMServer: agent-owned llama-server subprocess + offload-on-call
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

---

<a id="zh"></a>

# 教程 —— 部署并使用 Qwen-Image-Agent

端到端的完整指南：安装依赖、接入 ComfyUI、用一条真实提示词跑通智能体。已在 AMD ROCm（RX 9070 XT，16 GB）上测试，在 NVIDIA CUDA 上按相同步骤同样可用。

总安装时间：约 30 分钟（主要花在下载模型上）。首次运行智能体：约 3 分钟（含模型冷启动加载与图像生成）。

---

## 1. 你需要准备什么

| 组件 | 用途 | 说明 |
|---|---|---|
| 显存 ≥ 16 GB 的 GPU | 跑 Qwen-Image-Edit FP8 | LLM 默认在 CPU 上跑，GPU 专门留给图像生成 |
| 本地运行的 ComfyUI | 图像生成后端 + 到 llama-server 的 HTTP 转发层 | 已在 ROCm 7.2 / CUDA 12.x 上测试 |
| `llama-server` 二进制文件 | 由 **agent 进程**拉起，跑 Qwen3.5 推理（默认 CPU 模式） | 需从 llama.cpp 源码编译 |
| ≥ 8 核 CPU + 32 GB 内存 | 跑 Qwen3.5-9B Q4_K_M 的 CPU 推理 | 比 GPU 慢，但与 diffusion 模型和平共处 |
| 约 30 GB 磁盘用于模型 | Qwen3.5 GGUF + mmproj + Qwen-Image-Edit FP8 + VAE + TE + LoRA | 具体文件见第 3 节 |
| Python ≥ 3.10 | 运行智能体代码 | 已测试 3.13 |

可选但推荐：
- **你的网络能访问 Bing**（用于图像搜索；从国内可直连，无需代理）
- **已安装 ComfyUI-Custom-Scripts（pysssss）** —— 提供 `ShowText|pysssss` 节点，通过 history API 输出 Qwen3.5 的文本结果

---

## 2. 克隆与安装

```bash
git clone <your-fork-or-this-repo> qwen-image-agent
cd qwen-image-agent
pip install -r requirements.txt
```

`requirements.txt` 是刻意保持精简的（httpx、ddgs、python-dotenv、pydantic、Pillow）—— 智能体本身并不需要 torch。torch 存在于 ComfyUI 的虚拟环境中。

---

## 3. 下载模型

把这些文件放到 ComfyUI 的 `models/` 目录下：

```
models/
├── diffusion_models/
│   └── Qwen_Image_Edit_2511_FP8_ComfyUI_FP8.safetensors   （约 10 GB）
├── text_encoders/
│   └── qwen_2.5_vl_7b_fp8_scaled.safetensors              （约 7 GB）
├── vae/
│   └── qwen_image_vae.safetensors                          （约 250 MB）
├── loras/
│   └── Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors   （约 80 MB）
└── LLM/
    └── Qwen3.5-9B-GGUF/
        ├── Qwen3.5-9B-Q4_K_M.gguf                          （约 5.7 GB）
        └── mmproj-BF16.gguf                                 （约 880 MB）
```

来源：
- **Qwen-Image-Edit 2511 FP8**：在 Hugging Face 上搜索 `Qwen/Qwen-Image-Edit-2511`（FP8 ComfyUI 检查点）
- **Lightning 4 步 LoRA**：社区上传的 `Qwen-Image-Edit-2511-Lightning-4steps`
- **Qwen3.5-9B GGUF + mmproj**：`Qwen/Qwen3.5-9B-GGUF`（16 GB 显卡选 Q4_K_M；24 GB 以上可选 Q8_0）

如果你的显存不足 16 GB，可换成 **Qwen3.5-4B GGUF**（Q4 约 3 GB）—— agent 拉起的子进程将占用 3 GB 而非 6 GB。

---

## 4. 编译 `llama-server`

Agent 进程会把 `llama-server`（llama.cpp 的常驻服务版）作为子进程拉起，以 OpenAI 兼容的 HTTP 协议提供 Qwen3.5 服务。生命周期完全由 agent 管理：每次 `QwenClient.chat*()` 调用默认走 `ensure_running() → call → stop()`，调用之间把 VRAM 让给 Qwen-Image-Edit。ComfyUI 现在只是 HTTP 转发层，不再 spawn / 管理 `llama-server`。

```bash
git clone https://github.com/ggerov/llama.cpp
cd llama.cpp

# AMD ROCm
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGET=gfx1201  # 请按你的架构调整
cmake --build build --target llama-server -j

# NVIDIA CUDA
cmake -B build -DGGML_CUDA=ON
cmake --build build --target llama-server -j
```

编译产物在 `build/bin/llama-server`。记下它的绝对路径 —— 之后要把 `QWEN35_LLBIN` 设成它。

查询你的 AMD GPU 架构：`rocminfo | grep gfx`（常见值：RX 7900 为 `gfx1101`，RX 9070 为 `gfx1201`）。

---

## 5. 配置 `.env`

```bash
cp .env.example .env
```

编辑 `.env`，至少核对以下内容：

```dotenv
# ComfyUI 的监听地址
COMFYUI_ENDPOINT=http://localhost:8188
COMFYUI_TIMEOUT=1800

# 你在第 4 节编译的 llama-server 二进制
QWEN35_LLBIN=/home/USER/github/llama.cpp/build/bin/llama-server
QWEN35_MODEL=/home/USER/github/ComfyUI/models/LLM/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf
QWEN35_MMPROJ=/home/USER/github/ComfyUI/models/LLM/Qwen3.5-9B-GGUF/mmproj-BF16.gguf
QWEN35_HOST=127.0.0.1
QWEN35_PORT=8082
# 0 = LLM 在 CPU 上跑（默认；不与图像生成抢 VRAM）。
# 设成 99 把 layer 放到 GPU，并打开下面的 offload 开关。
QWEN35_NGL=0
QWEN35_CTX=8192
QWEN35_START_TIMEOUT=180
QWEN35_IDLE_TIMEOUT=0   # 0 = CPU 模式下永不自动 kill

# 仅在 QWEN35_NGL>0（GPU 模式）时生效。CPU 模式下是 no-op。
QWEN35_OFFLOAD_AFTER_CALL=0
QWEN35_FREE_COMFYUI_BEFORE_CALL=0

# 采样默认值（会传给每一次 Qwen3.5 调用）
LLM_MAX_TOKENS=1024
LLM_TEMPERATURE=0.7
LLM_TOP_P=0.8
LLM_TOP_K=20
LLM_REPEAT_PENALTY=1.0

# 反馈回路轮数（设为 0 可跳过自检，以提升速度）
MAX_FEEDBACK_ROUNDS=3

# 图像搜索
WEB_SEARCH_LIMIT=5
IMAGE_SEARCH_LIMIT=5

# 完全跳过 DuckDuckGo（国内友好；图像搜索直接走 Bing）
WEB_SEARCH_DISABLE_DDG=1
```

---

## 6. 把自定义节点软链接进 ComfyUI

本仓库里的 `comfyui_nodes/qwen35_persistent/` 目录就是一个 ComfyUI 自定义节点。将其软链接过去，ComfyUI 即可加载：

```bash
ln -s $(pwd)/comfyui_nodes/qwen35_persistent \
      /home/USER/github/ComfyUI/custom_nodes/qwen35_persistent
```

（用软链接而非拷贝 —— 这样 `git pull` 的更新能直接生效。）

---

## 7. 启动 ComfyUI

ComfyUI 必须**从本项目目录启动**，这样 `python-dotenv` 才能加载 `.env` —— 它只需要 `QWEN35_HOST` / `QWEN35_PORT`（用于知道 `llama-server` 在哪），但在这里 source `.env` 能让两个进程看到一致的值。

```bash
cd /home/USER/github/qwen-image-agent
set -a && source .env && set +a   # 把环境变量导出到 shell

cd /home/USER/github/ComfyUI
python main.py --listen 127.0.0.1 --port 8188 \
  --output-directory /home/USER/github/qwen-image-agent/outputs \
  --input-directory  /home/USER/github/qwen-image-agent/data/search_refs
```

在另一个终端里，验证节点是否注册成功：

```bash
curl -s http://127.0.0.1:8188/object_info/Qwen35Persistent | head -c 200
```

应当看到形如 `"Qwen35Persistent": {"input": {"required": {...}}` 的 JSON。如果返回 `{}` 或为空，请查看 ComfyUI 的启动日志 —— 多半是 `qwen35_persistent/` 内部的 Python 导入错误。

---

## 8. 首次运行（冒烟测试）

`llama-server` 由 agent 进程拥有，所以冒烟测试必须走 `QwenClient`（它会在调用前 `VLMServer.ensure_running()`，调用后 `after_call()`）。直接调 `ComfyUIClient` 会失败，因为没人 spawn `llama-server`。

```bash
cd /home/USER/github/qwen-image-agent
set -a && source .env && set +a   # agent 进程读取 QWEN35_* 来 spawn llama-server
python -c "
import asyncio
from agent.comfyui_client import ComfyUIClient
from agent.qwen_client import QwenClient

async def main():
    async with ComfyUIClient() as comfy:
        q = QwenClient(comfyui=comfy)
        text = q.chat(
            system='Reply in one short sentence.',
            user='Say hi and tell me what 2+2 equals.',
            temperature=0.3,
            max_tokens=120,
        )
        print(text)

asyncio.run(main())
"
```

**预期结果**：约 30–60 秒（llama-server 冷启动 + 加载 GGUF + KSampler 冷缓存）。输出形如 `你好！2+2 等于 4。`。默认 `QWEN35_OFFLOAD_AFTER_CALL=1` 下，**每次调用都要承受这个冷启动** —— 子进程会在每次调用结束时被杀掉以释放 VRAM。

如果出现 `RuntimeError: llama-server not reachable at http://127.0.0.1:8082 (agent must spawn it via VLMServer.ensure_running())`，说明 agent 启动子进程失败。查看 `/tmp/qwen35-llama-server.log`。

### 多轮冒烟测试

Qwen3.5 后端同时支持 **多轮**对话 —— 直接传一个完整的 OpenAI 风格 `messages` 列表，模型就能记住前几轮的内容。快速验证：

```bash
cd /home/USER/github/qwen-image-agent
set -a && source .env && set +a
python -c "
import asyncio
from agent.comfyui_client import ComfyUIClient
from agent.qwen_client import QwenClient

async def main():
    async with ComfyUIClient() as comfy:
        q = QwenClient(comfyui=comfy)
        out = q.chat_messages(messages=[
            {'role': 'system', 'content': 'You are a terse assistant.'},
            {'role': 'user', 'content': 'My favorite color is teal.'},
            {'role': 'assistant', 'content': 'Got it — your favorite color is teal.'},
            {'role': 'user', 'content': 'What is my favorite color? Answer with just the color name.'},
        ], temperature=0.0, max_tokens=64)
        print(out)

asyncio.run(main())
"
```

**预期结果**：输出 `Teal`（证明历史被正确保留）。如果返回的内容毫不相干，最常见的原因是旧的工作流文件丢了 `__MESSAGES_JSON__` token —— 检查 `workflows/qwen35_text.json` 里是否包含 `"messages_json": "__MESSAGES_JSON__"`。

---

## 9. 端到端运行智能体

### 命令行

```bash
python main.py \
  --prompt "Replace the person's clothes with the Uniqlo UT Gojo Satoru Shueisha 100th anniversary t-shirt" \
  --reference /path/to/your/input.jpg \
  --output-dir ./outputs \
  --user-id me \
  --steps 4 \
  --cfg 1.0
```

参数说明：
- `--prompt` / `-p` —— 用户请求（中英文均可，均可用）
- `--reference` / `-r` —— 输入图像路径（可重复；第一张为待编辑的源图）
- `--output-dir` / `-o` —— 最终 PNG 的输出目录（默认 `./outputs`）
- `--user-id` / `-u` —— 记忆命名空间（每个用户在 `data/memory/` 下拥有独立的历史/画像）
- `--steps` —— KSampler 步数（使用 Lightning LoRA 时为 4；不使用时 20–30）
- `--cfg` —— 无分类器引导（classifier-free guidance，Lightning 用 1.0；不用 Lightning 时 7.0）
- `--seed` —— 用于复现（默认随机）
- `--negative` / `-n` —— 负面提示词
- `--verbose` / `-v` —— 调试日志
- `--trajectory` —— 运行结束时把完整的分步 JSON 输出到 stderr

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

### 智能体的一次典型运行（约 3 分钟）会做什么

```
[阶段 1：规划 + 锚定，约 40 秒]
   ├─ 信息层规划               （1 次 LLM 调用）
   ├─ 记忆锚定                 （历史 + 画像）
   ├─ 推理锚定                 （LLM，与搜索并行）
   ├─ 图像搜索                 （经 Bing 的 3 条英文查询，约 5 秒）
   ├─ 下载候选图               （约 10 张，约 10 秒）
   ├─ 对比式 VLM 重排          （一次 5 图批量调用，约 15 秒）
   ├─ 内容层规划               （意图分类 + 提示词模板）
   
[阶段 2：图像生成 + 反馈，约 90–130 秒]
   ├─ ComfyUI Qwen-Image-Edit 2511 + Lightning 4 步（多图编辑）
   ├─ VLM 清单评估
   └─ 若不通过则重新渲染（最多 MAX_FEEDBACK_ROUNDS 轮）
```

### Streamlit 多轮聊天 UI

需要交互式多轮编辑（"画一只柯基" → "再给它加个红蝴蝶结" → "改成日落场景"）时，用聊天 UI。它会自动把上一轮的输出作为下一轮的源图，并把完整的对话历史通过新的 `__MESSAGES_JSON__` token 透传给 Qwen3.5，让 LLM 拿到真正的多轮上下文。

```bash
pip install streamlit    # 装一次，进 agent 所在的同一个 env
streamlit run streamlit_app.py
# → 打开 http://localhost:8501（或从另一台机器访问 http://<your-host>:8501）
```

`.streamlit/config.toml` 已经固定了默认值 —— `0.0.0.0:8501`、headless、关闭使用统计。需要临时覆盖可加 `--server.port 8555` 等。

UI 内：
- 输入提示词 + （可选）上传图片 → 回车提交。
- 不上传新图时，会自动复用上一轮的输出作为源图。在侧边栏可以关掉这个开关，让每一轮独立。
- 每个助手气泡下有 "Agent log" 折叠区，展示该轮每个阶段的进度。
- 输出落在 `outputs/chat/`；上传图落在 `outputs/chat/uploads/`。

---

## 10. `outputs/` 里会看到什么

```
outputs/qwen_edit_multi_00001_.png   # 多图编辑（当找到参考图时）
outputs/qwen_edit_00001_.png         # 单图编辑（当无参考图时）
```

数字后缀是 ComfyUI 的计数器 —— 每次运行加 1。PNG 为无损格式，分辨率与输入图一致。

锚定阶段下载的参考图保存在 `data/search_refs/ref_NN.jpg`，便于查看 VLM 最终选中了哪些。

---

## 11. 配置项一览

全部位于 `.env`（运行前导出到 shell 即可按次覆盖）：

| 变量 | 默认值 | 作用 |
|---|---|---|
| `MAX_FEEDBACK_ROUNDS` | 3 | VLM 清单评估轮数。0 = 单次渲染，最快。 |
| `WEB_SEARCH_LIMIT` | 5 | 每次查询的网页文本结果数 |
| `IMAGE_SEARCH_LIMIT` | 5 | 每次查询的图像候选数 |
| `WEB_SEARCH_DISABLE_DDG` | 1 | 跳过 DuckDuckGo（GFW + 多数本地代理均会失败）；图像搜索直接走 Bing |
| `WEB_SEARCH_RETRIES` | 3 | 每次 DDG 调用在兜底前的重试次数（`DISABLE_DDG=1` 时忽略） |
| `MAX_DOWNLOADED_REFS` | 2 | 传入多图编辑工作流的、排名最高的参考图数量 |
| `RERANK_BATCH` | 5 | 每次对比式 VLM 调用的最大候选数 |
| `LLM_TEMPERATURE` | 0.7 | Qwen3.5 调用的默认采样温度 |
| `QWEN35_OFFLOAD_AFTER_CALL` | 1 | 每次 chat() 后杀掉 llama-server，把 VRAM 让给图像生成。0 = 保留权重常驻。 |
| `QWEN35_IDLE_TIMEOUT` | 30 | offload 关闭时，空闲 N 秒后自动杀掉 llama-server。0 = 永不。 |

---

## 12. 故障排查

### `Qwen35Persistent` 未出现在 `/object_info` 中

自定义节点在导入时崩溃。查看 ComfyUI 的启动日志：

```bash
tail -200 /home/USER/github/qwen-image-agent/logs/comfyui.log | grep -A5 qwen35
```

常见原因：ComfyUI 的虚拟环境里缺少 `httpx`。修复：

```bash
/home/USER/miniconda3/envs/comfyui/bin/pip install httpx
```

（请按运行 ComfyUI 的 venv/conda 环境调整该 python 路径。）

### `RuntimeError: Event loop is closed`（智能体中）

跨事件循环复用了陈旧的 `httpx.AsyncClient`。在 `comfyui_client.py:http` 打补丁为「检测到循环变化即重建」后不应再出现。若仍出现，请附上 traceback 提交 issue。

### `RuntimeError: llama-server not reachable at http://127.0.0.1:8082`

agent 拥有的 `llama-server` 子进程启动失败 / 已被杀。检查：

```bash
cat /tmp/qwen35-llama-server.log
```

常见原因：
- `.env` 中模型路径错误（`QWEN35_MODEL` 不存在）
- 二进制不对（`QWEN35_LLBIN` 未用 ROCm/CUDA 编译）
- 8082 端口已被其他进程占用 —— 更改 `QWEN35_PORT`（两个进程都要更新）
- 你绕过了 `QwenClient` 直接调 `ComfyUIClient` —— Qwen35Persistent 节点现在是 HTTP 转发层，不再 spawn。永远走 `QwenClient`，让 `VLMServer` 来管子进程。

### `Value <X> smaller than min of 64: max_tokens`（HTTP 400）

某次规划/锚定调用把 `max_tokens` 设得低于节点下限。所有调用点已审计为不低于 64，但若你新增调用点，请不要低于该值。

### 图像搜索返回为空

- 检查 Bing 是否可达：`curl -I https://cn.bing.com` 应返回 200
- 若你在海外、想恢复 DDG：在 `.env` 中取消设置 `WEB_SEARCH_DISABLE_DDG`
- `127.0.0.1:7890` 的 mihomo 代理默认不转发 DDG —— 修改 mihomo 配置，或保持 DDG 禁用

### 图像生成时 OOM

默认 `QWEN35_OFFLOAD_AFTER_CALL=1` 已经在每次调用之间杀掉 llama-server，把 VRAM 让给图像生成。如果仍然 OOM：
- 检查是否有其他进程占用 VRAM（`rocm-smi` / `nvidia-smi`）
- 换用 Qwen3.5-4B GGUF（约 3 GB）
- 如果你设了 `QWEN35_OFFLOAD_AFTER_CALL=0`，空闲计时器（`QWEN35_IDLE_TIMEOUT=30`）是兜底 —— 把它调短以避免和图像生成撞车。

### 每次 LLM 调用都要 30 秒以上

这是 `QWEN35_OFFLOAD_AFTER_CALL=1` 的冷启动代价 —— llama-server 在每次调用后都被杀掉，所以每次都要重新加载 GGUF。如果你的工作流是连续多次 LLM 调用聚在一起，把 `QWEN35_OFFLOAD_AFTER_CALL` 设为 0 保留权重常驻，改用空闲计时器兜底。

### 生成图出现身份串扰（本应只改衣服，却连发型/面部都变了）

参考图里很可能含的是另一个人的脸/身体。两种修复方法：
1. 对比式 VLM 重排已对此做惩罚（评分标准中的 `face_present`）—— 查看 `data/search_refs/`，看哪些漏了进来
2. 设 `MAX_DOWNLOADED_REFS=1`，只用一张你手动认可的参考图

---

## 13. 项目结构（速查）

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_persistent/      # 软链接进 ComfyUI/custom_nodes/
│       ├── __init__.py         # NODE_CLASS_MAPPINGS
│       ├── server.py           # Qwen35HTTPClient（纯 HTTP 转发层）
│       ├── node.py             # Qwen35Persistent ComfyUI 节点
│       └── README.md
├── agent/
│   ├── core.py                 # QwenImageAgent 编排器
│   ├── planner.py              # 信息层 / 内容层 / 生成层规划
│   ├── grounding.py            # 推理 / 搜索 / 记忆 / 反馈锚定
│   ├── qwen_client.py          # 经 ComfyUI HTTP 调 Qwen3.5；每次调用挂 VLMServer 生命周期
│   ├── vlm_server.py           # VLMServer：agent 拥有的 llama-server 子进程 + 用完就 offload
│   ├── comfyui_client.py       # ComfyUI HTTP 客户端
│   ├── web_search.py           # DDG（可选）+ Bing 图像搜索
│   ├── memory_store.py         # 按用户的 JSON 记忆
│   └── state.py                # UserContext / AgentState / Trajectory
├── workflows/
│   ├── qwen35_text.json        # Qwen3.5 纯文本推理 → ShowText
│   ├── qwen35_vision.json      # Qwen3.5 视觉（1 张图）→ ShowText
│   ├── qwen_image_edit.json    # 单图 Qwen-Image-Edit
│   └── qwen_image_edit_multi.json  # 多图（TextEncodeQwenImageEditPlus）
├── data/
│   ├── memory/<user_id>/       # 每个用户的 JSON 历史 + 画像
│   └── search_refs/            # 下载的参考图（按次）
├── outputs/                    # 生成的 PNG
├── logs/                       # agent.log + comfyui.log（重定向时）
├── examples/
│   └── demo.py                 # 端到端调用示例
├── config.py                   # .env 加载器，带类型的 Settings
├── main.py                     # 命令行入口
├── .env                        # 你的本地配置（不入 git）
├── .env.example                # 模板 —— 拷贝为 .env
├── requirements.txt
├── README.md                   # 高层概览
└── TUTORIAL.md                 # 本文件
```

---

## 14. 下一步

- 阅读 `README.md`，了解整体架构及其与论文的对应关系
- 阅读 `comfyui_nodes/qwen35_persistent/README.md`，了解自定义节点的内部实现
- 若要换用其他 LLM（如 Qwen3-32B），把 `QWEN35_MODEL`/`QWEN35_MMPROJ` 指向新文件即可 —— 其余部分无需改动
- 若要更换图像模型，编辑 `workflows/qwen_image_edit.json`，把 `UNETLoader` 指向另一个检查点

如果出问题，轨迹转储（`--trajectory` 参数）+ 智能体日志（`-v`）是定位故障点最快的方式。
