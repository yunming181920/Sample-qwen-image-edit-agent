# Qwen-Image-Agent

> 🌐 **语言 / Language：** [English](#en) ｜ [简体中文](#zh)

---

<a id="en"></a>

# Qwen-Image-Agent

A reproduction-in-spirit of [Qwen-Image-Agent (Zhang et al., 2026)](https://arxiv.org/abs/2606.26907) — a unified agentic framework that bridges the **Context Gap** between sparse user requests and the rich generation context that an image model actually needs.

The agent treats the user request as *partial context* and progressively builds the full *generation context* through **Context-Aware Planning** + **Context Grounding**, before handing off to a renderer.

**Runtime-switchable VLM backend.** The LLM/VLM that powers planning, grounding and feedback can be either of:
- **`llamacpp`** (default) — external `llama-server` running Qwen3.6-27B + mmproj. Higher quality, ~12 GB GGUF, drives weights between GPU and host pinned RAM around each call.
- **`transformers`** — Qwen3.5-4B loaded in-process inside ComfyUI via the `Qwen35Native` custom node. Lighter (~9 GB BF16), no second process.

Switch any time from the Streamlit sidebar — the next turn uses the new backend. Both backends share one duck-typed interface, so the planner / grounding / feedback code is backend-agnostic.

**Scenario-aware routing.** After Information-level planning the agent classifies the request into one of `TEXT_TO_IMAGE` / `EDIT_WITH_USER_IMAGE` / `SMART_TEXT_TO_EDIT` and picks the renderer workflow + image slots accordingly. Pure T2I goes to **Ideogram4** (best-in-class text rendering + photorealism); edits go to **Qwen-Image-Edit 2511 + Lightning 4-step**.

## Architecture

| Process | Hosts | Started by |
|---|---|---|
| **ComfyUI** (`:8188`) | Qwen-Image-Edit 2511 FP8 + Lightning LoRA; **plus** Qwen3.5-4B in-process when `VLM_BACKEND=transformers` | `run_webui.sh` or you |
| **llama-server** (`:8081`) | Qwen3.6-27B-Q3_K_S + mmproj-BF16; only needed when `VLM_BACKEND=llamacpp` | `run_webui.sh` or you |
| **Agent** (`main.py` / `streamlit_app.py`) | Drives both backends via HTTP | you |

**VRAM arbitration.** A 16 GB GPU cannot host the diffusion model and an LLM simultaneously. Around every LLM/VLM call the agent posts:

1. `POST /aris/free_soft` to ComfyUI — soft-offload the diffusion model to CPU (cache preserved).
2. Backend-specific weight promotion:
   - `transformers`: `POST /qwen35_native/to_cuda` (PyTorch `model.to('cuda')`)
   - `llamacpp`: `POST /offload/unpark` (custom llama.cpp C API in the project's fork — `llama_model_offload_to_cpu` / `reload_to_gpu`)
3. After the call, the matching demote (`/qwen35_native/to_cpu` or `/offload/park`).

Round-trip is ~6 s — the floor for any LLM/VLM call. `_vlm_session()` in `agent/qwen_client.py` wraps this as a context manager; never bypass it.

## Pipeline

```
UserContext (text + optional reference images)
  │
  0. Memory grounding                history + KB (per-user JSON)
  1. Information-level Planning      identify missing context; route each Q
  │  └─ classify_scenario()          → TEXT_TO_IMAGE / EDIT_WITH_USER_IMAGE / SMART_TEXT_TO_EDIT
  2. Context Grounding (parallel)
  │     ├─ Reason      commonsense / logical / visual (VLM)
  │     └─ Search      web (DDG+Bing) + image (Bing → per-image VLM scoring
  │                     with quality-gate drop when best < IMAGE_RERANK_MIN_SCORE)
  3. Content-level Planning
  │     ├─ Path A (refs available)  intent classify + ~20-token action template
  │     └─ Path B (pure T2I)        long-form LLM-assembled paragraph
  3b. Ideogram Magic Prompt (T2I only, optional)
  │     Rewrite the prompt as Ideogram's structured JSON caption via api.ideogram.ai
  4. Render + Feedback loop (≤ N rounds)
  │     Scenario picks workflow + image slots; each round:
  │     ComfyUI render → VLM checklist eval → all-pass stop, else rewrite & re-render
  5. Generation-level Planning       single-image fast path (multi-image = placeholder)
```

**Scenario → workflow routing** (`agent/core.py::_route_by_scenario`):

| Scenario | Workflow | Source image | Extras |
|---|---|---|---|
| `TEXT_TO_IMAGE` | `ideogram4_t2i.json` | — | — |
| `EDIT_WITH_USER_IMAGE` | `multi` if attribute refs found, else `single` | user upload | attribute refs (≤2) |
| `SMART_TEXT_TO_EDIT` | `multi` if subject+attribute both found, else `single`/`ideogram4_t2i` | subject image | attribute refs (≤2) |

## What works end-to-end

| Module | Backend | Status |
|---|---|---|
| Information-level Planning | LlamaCpp 27B / Transformers 4B | ✅ |
| User-image description (VLM, before planning) | same | ✅ |
| Content-level Planning (Path A short / Path B long) | same | ✅ |
| Web Search grounding | DuckDuckGo (opt) + Bing fallback + LLM summary | ✅ |
| Image Search + per-image VLM rerank | Bing + per-image VLM scoring | ✅ |
| Image rerank quality-gate (drop low-score candidates) | `IMAGE_RERANK_MIN_SCORE` threshold | ✅ |
| Memory (text-only, history + KB) | JSON store | ✅ |
| Generation (edit) | ComfyUI Qwen-Image-Edit 2511 FP8 + Lightning 4-step | ✅ |
| Generation (pure T2I) | ComfyUI Ideogram4 + Ideogram Magic Prompt rewrite | ✅ |
| Multi-image edit | `qwen_image_edit_multi.json` (TextEncodeQwenImageEditPlus) | ✅ |
| Feedback loop | VLM checklist eval with reference images | ✅ |
| Multi-turn chat | Streamlit UI, `__MESSAGES_JSON__` forwarded to backend | ✅ |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env: pick VLM_BACKEND, point paths at your models, set Ideogram API key (optional)
```

### ComfyUI dependencies

1. **ComfyUI** itself running on `COMFYUI_ENDPOINT` (default `http://localhost:8188`). Needs `--async-offload` and `--enable-dynamic-vram` for the `/aris/free_soft` route.
2. **Qwen-Image-Edit 2511 FP8** in `models/diffusion_models/`, plus a Qwen3-4B FP8 text encoder in `models/text_encoders/`, the Qwen-Image VAE in `models/vae/`, and a 4-step Lightning LoRA in `models/loras/`. Filenames are configured in `workflows/qwen_image_edit.json` and `workflows/qwen_image_edit_multi.json`.
3. **Ideogram4** UNet in `models/unet/` (used by `workflows/ideogram4_t2i.json`). Required only if you want pure-T2I generation; the agent degrades to single-image-edit-with-placeholder if the file is missing.
4. **Qwen3.5-4B (BF16)** in `models/LLM/Qwen3.5-4B/` — only needed when `VLM_BACKEND=transformers`. Requires `config.json`, `*.safetensors` (sharded OK), `tokenizer.json`, `preprocessor_config.json`, `chat_template.jinja`. Loaded via `transformers.AutoModelForImageTextToText`.
5. **Qwen35Native custom node** — symlink this repo's node into ComfyUI:
   ```bash
   ln -s /home/USER/github/qwen-image-agent/comfyui_nodes/qwen35_native \
         /home/USER/github/ComfyUI/custom_nodes/qwen35_native
   ```
   Restart ComfyUI and verify the HTTP routes:
   ```bash
   curl -s http://localhost:8188/qwen35_native/state
   ```
6. **[ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)** (pysssss) — provides `ShowText|pysssss` so Qwen3.5 text output surfaces via the history API.

### llama-server (only when `VLM_BACKEND=llamacpp`)

1. **Build llama-server** from the project's llama.cpp fork (not upstream — the `/offload/{park,unpark}` routes wrap custom C APIs added there):
   ```bash
   git clone <your-llama.cpp-fork> /home/USER/github/llama.cpp
   cd /home/USER/github/llama.cpp
   # AMD ROCm (RDNA4 example; adjust AMDGPU_TARGET to your arch)
   cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGET=gfx1201
   cmake --build build --target llama-server -j
   # NVIDIA CUDA
   cmake -B build -DGGML_CUDA=ON
   cmake --build build --target llama-server -j
   ```
2. **Download the model**: `Qwen3.6-27B-Q3_K_S.gguf` (~12 GB) and `mmproj-BF16.gguf` (~2 GB). Set `LLAMACPP_MODEL_PATH` and `LLAMACPP_MMPROJ_PATH` in `.env`.
3. **16 GB VRAM note**: with the 27B + mmproj both resident there's barely room for the vision encoder's workspace. Run llama-server with `-c 8192 -np 1` (not the 32k/4-slot default) or it will OOM on the first VLM call. `run_webui.sh` already does this if you edit `LLAMACPP_CTX`.

### Ideogram Magic Prompt (optional, T2I quality boost)

The hosted `api.ideogram.ai/v1/ideogram-v4/magic-prompt` rewrites the planner's prompt as Ideogram's structured JSON caption, which the Ideogram4 model was trained on. Get a key at https://developer.ideogram.ai/ and set:

```bash
IDEOGRAM_API_KEY=...
IDEOGRAM_MAGIC_PROMPT_ENABLED=1
IDEOGRAM_MAGIC_PROMPT_ASPECT_RATIO=1:1
```

Leave the key empty to disable; the agent falls back to the planner's plain prompt.

### One-shot launch

```bash
./run_webui.sh
```

Brings up ComfyUI + llama-server (when needed), then runs `streamlit run streamlit_app.py` in the foreground. Flags: `--no-comfyui`, `--no-llamacpp` (assume already running elsewhere), `--keep-comfyui`, `--keep-llamacpp` (don't kill on Streamlit exit).

## Usage

### Python API

```python
import asyncio
from agent import QwenImageAgent, UserContext

async def main():
    agent = QwenImageAgent(vlm_backend="llamacpp")  # or "transformers"
    user_ctx = UserContext(
        prompt="孙笑川穿集英社优衣库联名五条悟短袖",
        reference_images=[],          # path or URL list
        user_id="demo_user",
    )
    result = await agent.run(user_ctx)
    print(result.final_image_path)
    for step in result.trajectory:    # list of dict
        print(step["action"], step["description"])

asyncio.run(main())
```

### CLI

```bash
python main.py --prompt "一只猫在房顶，盯着屏幕" \
               --output-dir ./outputs \
               --trajectory
```

Flags: `--prompt` / `-p`, `--reference` / `-r` (repeatable), `--output-dir` / `-o` (default `./outputs`), `--user-id` / `-u`, `--seed`, `--negative` / `-n`, `--verbose` / `-v`, `--trajectory` (dump full step JSON to stderr).

The CLI uses the `VLM_BACKEND` env var (default `llamacpp`); switch to `transformers` by exporting before launch.

### Streamlit multi-turn chat UI

```bash
streamlit run streamlit_app.py
# → http://localhost:8501
```

Sidebar controls: **VLM backend radio** (llama.cpp 27B ↔ Transformers 4B), user ID, max feedback rounds, seed, "use previous output as source" toggle. Each turn's full trajectory is shown in an expander under the assistant bubble. Outputs land in `outputs/`; uploads in `outputs/chat/uploads/`.

## Web search backend

No external API key — the agent scrapes search engines directly via the [`ddgs`](https://pypi.org/project/ddgs/) package:

| Layer | Engine | Behavior |
|---|---|---|
| Web text | DuckDuckGo (`ddgs.text`) | Primary; Qwen-summarized before grounding. Retried up to `WEB_SEARCH_RETRIES` times. |
| Image | DuckDuckGo → Bing fallback (`cn.bing.com` scrape) | DDG first; if empty (e.g. GFW), Bing — directly reachable from CN networks. |

Notes:
- **Proxy**: the common mihomo/clash proxy at `:7890` breaks TLS for `ddgs` and `httpx`. The wrapper clears proxy env vars by default; set `WEB_SEARCH_PROXY` in `.env` to opt back in.
- **CN networks**: DuckDuckGo is GFW-blocked. `.env.example` defaults `WEB_SEARCH_DISABLE_DDG=1` — image search goes straight to Bing, web text search returns `[]` (no Bing web fallback yet). Unset outside CN.

## Image search rerank & quality gate

For each `image_search` question, the agent downloads up to `RERANK_MAX` (default 5) candidates from Bing and **scores each one with a single-image VLM call** (multi-image batch encoding OOMs the 27B vision encoder on a 16 GB card; one-image-per-call keeps peak VRAM ~1.5 GB).

The rubric (`agent/grounding.py::IMAGE_RERANK_SINGLE_SYSTEM`): final score = `min(relevance, cleanliness, clarity)`, with relevance ≤ 3 capping final at 3 (a clean image of the wrong thing is still the wrong thing).

**Quality gate.** When the best score for a question is below `IMAGE_RERANK_MIN_SCORE` (default 6, "barely passing"), ALL of that question's candidates are dropped and the render router degrades naturally — single-image edit (if the user uploaded an image) or pure T2I via Ideogram4. The drop is recorded as a `grounding.search.rerank_drop` trajectory step so it's auditable.

## Project layout

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_native/            # ComfyUI custom node (symlink into ComfyUI/custom_nodes/)
│       ├── __init__.py           # HTTP routes: /qwen35_native/{state,to_cpu,to_cuda,unload}
│       ├── manager.py            # in-process transformers model + torch offload
│       └── node.py               # Qwen35Native node
├── agent/
│   ├── core.py                   # QwenImageAgent orchestrator + scenario routing
│   ├── state.py                  # UserContext / AgentState / Trajectory dataclasses
│   ├── planner.py                # Information / Content / Generation planning
│   ├── grounding.py              # Reason / Search / Memory / Feedback grounding
│   ├── qwen_client.py            # _BaseQwenClient + LlamaCpp / Transformers subclasses + factory
│   ├── comfyui_client.py         # ComfyUI HTTP client (render + text workflows)
│   ├── ideogram_client.py        # Ideogram Magic Prompt client (api.ideogram.ai)
│   ├── web_search.py             # DuckDuckGo + Bing fallback
│   └── memory_store.py           # per-user JSON memory (history + KB)
├── workflows/
│   ├── qwen_image_edit.json            # single-image edit
│   ├── qwen_image_edit_multi.json      # multi-image edit (TextEncodeQwenImageEditPlus)
│   ├── ideogram4_t2i.json              # pure T2I (DualModelGuider + Ideogram4Scheduler)
│   ├── qwen35_text.json                # Qwen3.5 text inference (supports __MESSAGES_JSON__)
│   └── qwen35_vision.json              # Qwen3.5 vision inference
├── tests/                        # routing + pipeline decision tests (no ComfyUI/LLM needed)
├── examples/demo.py              # multi-image search-edit demo
├── data/
│   ├── memory/<user_id>/         # JSON history + KB
│   └── search_refs/              # downloaded reference images (per run)
├── outputs/                      # rendered PNGs + last_trajectory.json
├── logs/                         # comfyui.log + llama-server.log
├── 2606.26907(.txt)              # reference paper PDF + text
├── config.py                     # .env loader, typed Settings
├── main.py                       # CLI entrypoint
├── streamlit_app.py              # Streamlit chat UI
├── run_webui.sh                  # one-shot launcher
├── AGENTS.md / PROGRESS.md / CLAUDE.md   # engineering docs
├── README.md / TUTORIAL.md       # this file + deploy walkthrough
└── .env.example
```

## Differences from the paper

| Paper | This repo |
|---|---|
| MLLM = GPT-5.5-0424 (cloud) | Local Qwen3.6-27B (llama.cpp) or Qwen3.5-4B (transformers), runtime-switchable |
| Google Search API + Jina | DuckDuckGo + Bing fallback, zero API keys |
| Qwen-Image-2.0 backbone | Qwen-Image-Edit 2511 FP8 + Lightning 4-step (edits); Ideogram4 (pure T2I) |
| Multimodal memory retriever | Text-only JSON history + KB (auto profile extraction removed — contaminated prompts) |
| Trained components | None — pure prompt/tool orchestration |
| Generation-level Planning (multi-image allocation) | Placeholder interface; single-image fast path |

## License

MIT.

---

<a id="zh"></a>

# Qwen-Image-Agent（简体中文）

本项目是对 [Qwen-Image-Agent (Zhang et al., 2026)](https://arxiv.org/abs/2606.26907) 论文的「精神复现」——一个统一的智能体框架，旨在弥合「稀疏的用户请求」与「图像模型实际所需的丰富生成上下文」之间的**上下文鸿沟（Context Gap）**。

智能体把用户请求视为*部分上下文*，通过**上下文感知规划（Context-Aware Planning）**与**上下文锚定（Context Grounding）**逐步构建出完整的*生成上下文*，最后再交给渲染器处理。

**运行时可切换的 VLM 后端**，驱动规划/锚定/反馈的 LLM/VLM 可以二选一：
- **`llamacpp`**（默认）—— 外部 `llama-server` 跑 Qwen3.6-27B + mmproj。质量更好，~12 GB GGUF；调用前后在 GPU 与 host pinned RAM 之间搬运权重。
- **`transformers`** —— 通过 `Qwen35Native` 自定义节点在 ComfyUI 进程内加载 Qwen3.5-4B。更轻量（~9 GB BF16），不需要第二个进程。

侧边栏随时切换，下一轮立即生效。两个后端共享同一套 duck-typed 接口，planner / grounding / feedback 完全后端无关。

**Scenario 路由**。信息层规划之后，agent 把请求归类到 `TEXT_TO_IMAGE` / `EDIT_WITH_USER_IMAGE` / `SMART_TEXT_TO_EDIT` 三种之一，按场景选 workflow 和图像槽位。纯 T2I 走 **Ideogram4**（文字渲染 + 写实最佳）；编辑走 **Qwen-Image-Edit 2511 + Lightning 4 步**。

## 架构

| 进程 | 装着什么 | 启动者 |
|---|---|---|
| **ComfyUI** (`:8188`) | Qwen-Image-Edit 2511 FP8 + Lightning LoRA；`VLM_BACKEND=transformers` 时还驻留 Qwen3.5-4B | `run_webui.sh` 或手动 |
| **llama-server** (`:8081`) | Qwen3.6-27B-Q3_K_S + mmproj-BF16；仅 `VLM_BACKEND=llamacpp` 时需要 | `run_webui.sh` 或手动 |
| **Agent**（`main.py` / `streamlit_app.py`） | 通过 HTTP 驱动上面两个 | 你 |

**VRAM 仲裁**。16 GB 显卡装不下扩散模型和 LLM 同时在线。每次 LLM/VLM 调用前后，agent 都要走一遍：

1. POST ComfyUI `/aris/free_soft` —— 扩散模型软卸载到 CPU（对象缓存保留）。
2. 后端专属的权重提升：
   - `transformers`：`/qwen35_native/to_cuda`（PyTorch `model.to('cuda')`）
   - `llamacpp`：`/offload/unpark`（项目 llama.cpp fork 加的 C API —— `llama_model_offload_to_cpu` / `reload_to_gpu`）
3. 调用结束后对应 demote（`/qwen35_native/to_cpu` 或 `/offload/park`）。

来回约 6 秒，是每次 LLM/VLM 调用的地板。`agent/qwen_client.py` 里的 `_vlm_session()` 用上下文管理器封装了，不要绕开。

## 流水线

```
UserContext（文本 + 可选参考图）
  │
  0. 记忆锚定                       对话历史 + KB（按用户 JSON）
  1. 信息层规划                     识别缺失上下文，给每个问题打 route
  │  └─ classify_scenario()        → TEXT_TO_IMAGE / EDIT_WITH_USER_IMAGE / SMART_TEXT_TO_EDIT
  2. 上下文锚定（并行）
  │     ├─ 推理    常识 / 逻辑 / 视觉（视觉走 VLM）
  │     └─ 搜索    网页（DDG+Bing）+ 图像（Bing → 逐图 VLM 打分，
  │              best < IMAGE_RERANK_MIN_SCORE 时整组丢弃）
  3. 内容层规划
  │     ├─ Path A（有参考图）  意图分类 + ~20 token 短动作模板
  │     └─ Path B（纯 T2I）    LLM 组装的长段落
  3b. Ideogram Magic Prompt（仅 T2I，可选）
  │     调 api.ideogram.ai 把 prompt 改写成 Ideogram 的结构化 JSON caption
  4. 渲染 + 反馈回路（≤ N 轮）
  │     由 scenario 选 workflow 和图像槽位；每轮：
  │     ComfyUI 渲染 → VLM 清单评估 → 全 PASS 则停，否则改 prompt 重渲染
  5. 生成层规划                      单图快路径（多图分配是占位接口）
```

**Scenario → workflow 路由**（`agent/core.py::_route_by_scenario`）：

| Scenario | Workflow | 源图 | 额外图 |
|---|---|---|---|
| `TEXT_TO_IMAGE` | `ideogram4_t2i.json` | — | — |
| `EDIT_WITH_USER_IMAGE` | 有 attribute 参考图则 `multi`，否则 `single` | 用户上传图 | attribute 图（≤2） |
| `SMART_TEXT_TO_EDIT` | subject+attribute 都齐则 `multi`，否则 `single`/`ideogram4_t2i` | subject 图 | attribute 图（≤2） |

## 端到端可用的功能

| 模块 | 后端 | 状态 |
|---|---|---|
| 信息层规划 | LlamaCpp 27B / Transformers 4B | ✅ |
| 用户上传图描述（规划前的 VLM 步骤） | 同上 | ✅ |
| 内容层规划（Path A 短模板 / Path B 长段） | 同上 | ✅ |
| 网页搜索锚定 | DuckDuckGo（可选）+ Bing 兜底 + LLM 摘要 | ✅ |
| 图像搜索 + 逐图 VLM 重排 | Bing + 单图 VLM 打分 | ✅ |
| 重排质量门（不及格即丢弃） | `IMAGE_RERANK_MIN_SCORE` 阈值 | ✅ |
| 记忆（纯文本，历史 + KB） | JSON 存储 | ✅ |
| 生成（编辑） | ComfyUI Qwen-Image-Edit 2511 FP8 + Lightning 4 步 | ✅ |
| 生成（纯 T2I） | ComfyUI Ideogram4 + Ideogram Magic Prompt 改写 | ✅ |
| 多图编辑 | `qwen_image_edit_multi.json`（TextEncodeQwenImageEditPlus） | ✅ |
| 反馈回路 | VLM 清单评估，附参考图 | ✅ |
| 多轮对话 | Streamlit UI，`__MESSAGES_JSON__` 透传 | ✅ |

## 安装

```bash
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env：选 VLM_BACKEND、把路径指向你的模型、可选填 Ideogram API key
```

### ComfyUI 依赖

1. **ComfyUI 本体**，运行在 `COMFYUI_ENDPOINT`（默认 `http://localhost:8188`）。需要 `--async-offload` 与 `--enable-dynamic-vram` 才能暴露 `/aris/free_soft` 路由。
2. **Qwen-Image-Edit 2511 FP8** 放入 `models/diffusion_models/`；另外 Qwen3-4B FP8 文本编码器放入 `models/text_encoders/`、Qwen-Image VAE 放入 `models/vae/`、4 步 Lightning LoRA 放入 `models/loras/`。文件名在 `workflows/qwen_image_edit.json` 与 `qwen_image_edit_multi.json` 里配置。
3. **Ideogram4** UNet 放入 `models/unet/`（`workflows/ideogram4_t2i.json` 用）。仅当你需要纯 T2I 时必需；缺失时 agent 降级为单图编辑 + 占位图。
4. **Qwen3.5-4B (BF16)** 放入 `models/LLM/Qwen3.5-4B/` —— 仅 `VLM_BACKEND=transformers` 时需要。要有 `config.json`、`*.safetensors`（分片也行）、`tokenizer.json`、`preprocessor_config.json`、`chat_template.jinja`。通过 `transformers.AutoModelForImageTextToText` 加载。
5. **Qwen35Native 自定义节点** —— 把本仓库的节点软链到 ComfyUI：
   ```bash
   ln -s /home/USER/github/qwen-image-agent/comfyui_nodes/qwen35_native \
         /home/USER/github/ComfyUI/custom_nodes/qwen35_native
   ```
   重启 ComfyUI 并验证路由：
   ```bash
   curl -s http://localhost:8188/qwen35_native/state
   ```
6. **[ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)**（pysssss）—— 提供 `ShowText|pysssss`，让 Qwen3.5 文本输出通过 history API 暴露。

### llama-server（仅 `VLM_BACKEND=llamacpp` 时需要）

1. **从项目的 llama.cpp fork 编译**（不是上游！`/offload/{park,unpark}` 路由依赖 fork 里加的 C API）：
   ```bash
   git clone <你的 llama.cpp fork> /home/USER/github/llama.cpp
   cd /home/USER/github/llama.cpp
   # AMD ROCm（RDNA4 例子；按你的架构调 AMDGPU_TARGET）
   cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGET=gfx1201
   cmake --build build --target llama-server -j
   # NVIDIA CUDA
   cmake -B build -DGGML_CUDA=ON
   cmake --build build --target llama-server -j
   ```
2. **下载模型**：`Qwen3.6-27B-Q3_K_S.gguf`（~12 GB）和 `mmproj-BF16.gguf`（~2 GB）。在 `.env` 里设 `LLAMACPP_MODEL_PATH` 和 `LLAMACPP_MMPROJ_PATH`。
3. **16 GB 显存提示**：27B + mmproj 都驻留时，视觉编码器的 workspace 几乎没空间。启动 llama-server 时务必用 `-c 8192 -np 1`（别用 32k/4 slot 默认），否则第一次 VLM 调用就 OOM。`run_webui.sh` 默认值已经是较小的 ctx，要再缩就改 `LLAMACPP_CTX`。

### Ideogram Magic Prompt（可选，提升 T2I 质量）

`api.ideogram.ai/v1/ideogram-v4/magic-prompt` 是 Ideogram 官方的托管接口，把 planner 输出的 prompt 改写成 Ideogram 训练时用的结构化 JSON caption。到 https://developer.ideogram.ai/ 申请 key，然后：

```bash
IDEOGRAM_API_KEY=...
IDEOGRAM_MAGIC_PROMPT_ENABLED=1
IDEOGRAM_MAGIC_PROMPT_ASPECT_RATIO=1:1
```

留空 key 即禁用；agent 会回退到 planner 的原始 prompt。

### 一键启动

```bash
./run_webui.sh
```

按需启动 ComfyUI + llama-server，然后前台跑 `streamlit run streamlit_app.py`。Flags：`--no-comfyui`、`--no-llamacpp`（假设已在别处运行）、`--keep-comfyui`、`--keep-llamacpp`（Streamlit 退出时不杀进程）。

## 用法

### Python API

```python
import asyncio
from agent import QwenImageAgent, UserContext

async def main():
    agent = QwenImageAgent(vlm_backend="llamacpp")  # 或 "transformers"
    user_ctx = UserContext(
        prompt="孙笑川穿集英社优衣库联名五条悟短袖",
        reference_images=[],          # 路径或 URL 列表
        user_id="demo_user",
    )
    result = await agent.run(user_ctx)
    print(result.final_image_path)
    for step in result.trajectory:    # list of dict
        print(step["action"], step["description"])

asyncio.run(main())
```

### 命令行

```bash
python main.py --prompt "一只猫在房顶，盯着屏幕" \
               --output-dir ./outputs \
               --trajectory
```

参数：`--prompt` / `-p`、`--reference` / `-r`（可重复）、`--output-dir` / `-o`（默认 `./outputs`）、`--user-id` / `-u`、`--seed`、`--negative` / `-n`、`--verbose` / `-v`、`--trajectory`（结束时把完整 step JSON 输出到 stderr）。

CLI 读 `VLM_BACKEND` 环境变量（默认 `llamacpp`）；切换到 `transformers` 在启动前 export 即可。

### Streamlit 多轮聊天 UI

```bash
streamlit run streamlit_app.py
# → http://localhost:8501
```

侧边栏：**VLM 后端单选**（llama.cpp 27B ↔ Transformers 4B）、用户 ID、最大反馈轮数、seed、"把上一轮输出当作源图"开关。每轮的完整轨迹在助手气泡下的折叠区里。输出落在 `outputs/`；上传图落在 `outputs/chat/uploads/`。

## 网页搜索后端

无需任何外部 API key —— 通过 [`ddgs`](https://pypi.org/project/ddgs/) 包直接在本机抓取搜索引擎：

| 层级 | 引擎 | 行为 |
|---|---|---|
| 网页文本 | DuckDuckGo（`ddgs.text`） | 主力；锚定前先由 Qwen 摘要。重试最多 `WEB_SEARCH_RETRIES` 次。 |
| 图像 | DuckDuckGo → Bing 兜底（抓取 `cn.bing.com`） | 先用 DDG；若返回为空（例如 GFW），回退到 Bing —— 国内网络可直连。 |

说明：
- **代理**：常见的 `:7890` mihomo/clash 代理会让 `ddgs` 与 `httpx` TLS 握手失败。封装层默认在每次调用前后清空代理变量；要改回去通过 `.env` 的 `WEB_SEARCH_PROXY` 显式指定。
- **国内网络**：DuckDuckGo 被 GFW 拦截。`.env.example` 默认 `WEB_SEARCH_DISABLE_DDG=1` —— 图像搜索直接走 Bing，网页文本搜索返回 `[]`（Bing 网页兜底还没实现）。在海外可取消该设置。

## 图像搜索重排 + 质量门

对每道 `image_search` 题，agent 从 Bing 下载最多 `RERANK_MAX`（默认 5）张候选，然后**逐张做单图 VLM 调用打分**（多图 batch 编码会让 27B 视觉编码器在 16 GB 卡上 OOM 崩掉；单图调用把视觉编码器峰值压到 ~1.5 GB）。

评分标准（`agent/grounding.py::IMAGE_RERANK_SINGLE_SYSTEM`）：final = `min(relevance, cleanliness, clarity)`，且 relevance ≤ 3 时 final 强制 cap 在 3（"漂亮的错图也是错图"）。

**质量门**：当某道题的 best score 低于 `IMAGE_RERANK_MIN_SCORE`（默认 6，"刚及格"）时，**这道题的所有候选全丢**，让路由自然降级 —— 用户上传了图就走单图编辑，没上传就走 Ideogram4 纯 T2I。丢弃会记到 trajectory 的 `grounding.search.rerank_drop` step 以便审计。

## 项目结构

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_native/            # ComfyUI 自定义节点（软链到 ComfyUI/custom_nodes/）
│       ├── __init__.py           # HTTP 路由 /qwen35_native/{state,to_cpu,to_cuda,unload}
│       ├── manager.py            # 进程内 transformers 模型 + torch offload
│       └── node.py               # Qwen35Native 节点
├── agent/
│   ├── core.py                   # QwenImageAgent 编排 + scenario 路由
│   ├── state.py                  # UserContext / AgentState / Trajectory 数据类
│   ├── planner.py                # 信息层 / 内容层 / 生成层规划
│   ├── grounding.py              # 推理 / 搜索 / 记忆 / 反馈锚定
│   ├── qwen_client.py            # _BaseQwenClient + LlamaCpp / Transformers 子类 + 工厂
│   ├── comfyui_client.py         # ComfyUI HTTP 客户端（render + 文本工作流）
│   ├── ideogram_client.py        # Ideogram Magic Prompt 客户端（api.ideogram.ai）
│   ├── web_search.py             # DuckDuckGo + Bing 兜底
│   └── memory_store.py           # 按用户 JSON 记忆（历史 + KB）
├── workflows/
│   ├── qwen_image_edit.json            # 单图编辑
│   ├── qwen_image_edit_multi.json      # 多图编辑（TextEncodeQwenImageEditPlus）
│   ├── ideogram4_t2i.json              # 纯 T2I（DualModelGuider + Ideogram4Scheduler）
│   ├── qwen35_text.json                # Qwen3.5 文本推理（支持 __MESSAGES_JSON__）
│   └── qwen35_vision.json              # Qwen3.5 视觉推理
├── tests/                        # 路由 + 流水线决策测试（不依赖真实 ComfyUI/LLM）
├── examples/demo.py              # 多图搜索-编辑 demo
├── data/
│   ├── memory/<user_id>/         # JSON 历史 + KB
│   └── search_refs/              # 下载的参考图（按次）
├── outputs/                      # 渲染 PNG + last_trajectory.json
├── logs/                         # comfyui.log + llama-server.log
├── 2606.26907(.txt)              # 参考论文 PDF + 文本
├── config.py                     # .env 加载器，typed Settings
├── main.py                       # CLI 入口
├── streamlit_app.py              # Streamlit 聊天 UI
├── run_webui.sh                  # 一键启动器
├── AGENTS.md / PROGRESS.md / CLAUDE.md   # 工程向文档
├── README.md / TUTORIAL.md       # 本文件 + 部署指南
└── .env.example
```

## 与论文的差异

| 论文 | 本仓库 |
|---|---|
| MLLM = GPT-5.5-0424（云端） | 本地 Qwen3.6-27B（llama.cpp）或 Qwen3.5-4B（transformers），运行时可切 |
| Google Search API + Jina | DuckDuckGo + Bing 兜底，零 API key |
| Qwen-Image-2.0 主干 | Qwen-Image-Edit 2511 FP8 + Lightning 4 步（编辑）；Ideogram4（纯 T2I） |
| 多模态记忆检索器 | 纯文本 JSON 历史 + KB（自动 profile 抽取已于 2026-07-14 移除 —— 污染 prompt） |
| 训练得到的组件 | 无 —— 纯提示词/工具编排 |
| Generation-level Planning 多图分配 | 占位接口；当前单图快路径 |

## 许可证

MIT。
