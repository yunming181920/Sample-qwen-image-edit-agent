# Qwen-Image-Agent

> 🌐 **语言 / Language：** [English](#en) ｜ [简体中文](#zh)

---

<a id="en"></a>

# Qwen-Image-Agent

A reproduction-in-spirit of [Qwen-Image-Agent (Zhang et al., 2026)](https://arxiv.org/abs/2606.26907) — a unified agentic framework that bridges the **Context Gap** between sparse user requests and the rich generation context that an image model actually needs.

The agent treats the user request as *partial context* and progressively builds the full *generation context* through **Context-Aware Planning** + **Context Grounding**, before handing off to a renderer.

**Single ComfyUI process**: text reasoning, multimodal reasoning, and image generation all run in-process under ComfyUI — no external API keys, no LLM subprocess.

## Architecture

Everything lives inside ComfyUI:

| Component | Role | Lifetime |
|---|---|---|
| ComfyUI process | Hosts Qwen-Image-Edit 2511 FP8 + Lightning 4-step LoRA **and** Qwen3.5-4B (BF16) loaded in-process via transformers | Long-running server |
| Agent process (`main.py` / `streamlit_app.py`) | Drives ComfyUI via HTTP; tells it when to flip Qwen3.5 between GPU and CPU RAM | Per-session |

**VRAM sharing via real offload, not subprocess swap.** The Qwen3.5-4B model is held by ComfyUI as a torch `nn.Module`. Around each LLM call, the agent posts two HTTP routes to ComfyUI:

- `POST /qwen35_native/to_cuda` — promote weights CPU→GPU (or lazy-load on first call, ~30s one-time; ~3s PCIe transfer thereafter).
- `POST /qwen35_native/to_cpu` — demote back to CPU RAM after the call, freeing VRAM for the diffusion model.

A 16 GB GPU cannot host both the LLM (~9 GB BF16) and Qwen-Image-Edit (~12 GB) simultaneously, so the agent also calls `POST /aris/free_soft` before `/to_cuda` to soft-offload the diffusion model (model objects stay cached, just moved to CPU). Round-trip overhead is ~6s, vs the 30-60s disk reload the previous kill+respawn approach paid.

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

All LLM/VLM calls (planning, grounding, feedback) go through `QwenClient` → ComfyUI HTTP → `Qwen35Native` node → in-process Qwen3.5-4B. The agent toggles the model between GPU and CPU RAM around each call via the `/qwen35_native/to_{cpu,cuda}` HTTP routes. Image generation goes through ComfyUI's standard `KSampler` path.

## What works end-to-end

| Module | Backend | Status |
|---|---|---|
| Information-level Planning | ComfyUI (Qwen35Native → in-process Qwen3.5) | ✅ |
| Content-level Planning | ComfyUI (Qwen35Native) | ✅ |
| Web Search grounding | DuckDuckGo + Bing fallback, Qwen3.5 summary | ✅ |
| Reason (commonsense / logical) | ComfyUI (Qwen35Native) | ✅ |
| Reason (visual) | ComfyUI (Qwen35Native, vision workflow) | ✅ |
| Memory (text-only) | JSON store | ✅ |
| Generation | ComfyUI + Qwen-Image-Edit 2511 FP8 + Lightning 4-step LoRA | ✅ |
| Feedback loop | ComfyUI (Qwen35Native vision eval, reference images attached) | ✅ |
| Image Search rerank | Per-image Qwen3.5 scoring (ComfyUI vision workflow) | ✅ |
| Multi-image edit | ComfyUI `qwen_image_edit_multi.json` + web-searched refs | ✅ |

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Set COMFYUI_ENDPOINT to point at your ComfyUI server (default http://localhost:8188).
```

### ComfyUI dependencies

1. **ComfyUI** itself running on `COMFYUI_ENDPOINT` (default `http://localhost:8188`). Recent ComfyUI with `--async-offload` and `--enable-dynamic-vram` is recommended — the `/aris/free_soft` route used for VRAM arbitration comes from the async-offload feature.
2. **Qwen-Image-Edit 2511 FP8** in `models/diffusion_models/`, plus a Qwen3-4B FP8 text encoder in `models/text_encoders/`, the Qwen-Image VAE in `models/vae/`, and a 4-step Lightning LoRA in `models/loras/`. Filenames are configured in `workflows/qwen_image_edit.json`.
3. **Qwen3.5-4B (BF16)** HuggingFace checkpoint in `models/LLM/Qwen3.5-4B/` — needs `config.json`, `*.safetensors` (sharded OK), `tokenizer.json`, `preprocessor_config.json`, `chat_template.jinja`. The manager loads via `transformers.AutoModelForImageTextToText` with `dtype=bfloat16`.
4. **Qwen35Native custom node** — symlink from this repo into ComfyUI:

   ```bash
   ln -s /home/user/github/qwen-image-agent/comfyui_nodes/qwen35_native \
         /home/user/github/ComfyUI/custom_nodes/qwen35_native
   ```

   Restart ComfyUI and verify the HTTP routes registered:

   ```bash
   curl -s http://localhost:8188/qwen35_native/state
   # -> {"loaded": false, "device": null, "model_dir": "...Qwen3.5-4B"}
   ```

5. **[ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)** (pysssss) — provides `ShowText|pysssss` to surface text output via the history API.

### Choosing a Qwen3.5 checkpoint

The default `Qwen3.5-4B` BF16 (~9 GB) is what this repo is tested against. Other sizes work by setting `QWEN35_NATIVE_MODEL_DIR` to the checkpoint directory:

- `Qwen3.5-4B` (BF16 ~9 GB) — default; pairs cleanly with the diffusion model on 16 GB GPUs via offload.
- `Qwen3.5-9B` (BF16 ~18 GB, or FP8 ~12 GB) — better quality; needs ≥24 GB VRAM for comfortable offload, or pair with a smaller diffusion checkpoint.

The model is loaded **inside ComfyUI's process** (no separate LLM server). Offload means `model.to('cpu')` / `model.to('cuda')` — weights stay resident in process memory across turns, only migrating between RAM and VRAM as the agent requests.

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

## Web UI

The project ships with a chat-style web UI that supports **multi-turn image
editing**. Each turn can take the previous turn's output as its source image,
so you can iteratively refine ("now add a red bow tie", "make the background
warmer", …). Conversation history persists in the `MemoryStore`, and is also
forwarded to Qwen3.5 as a full OpenAI-style `messages` list via the
`__MESSAGES_JSON__` workflow token, so the LLM gets real conversation context
(not just the latest turn).

Run from the project root:

```bash
streamlit run streamlit_app.py
```

Defaults are picked up from `.streamlit/config.toml` (listens on `0.0.0.0:8501`,
headless, no usage stats). Override per-launch with
`--server.address 127.0.0.1 --server.port 8501` if needed.

Sidebar controls: user ID, max feedback rounds, seed, steps, CFG, and a
"Use previous output as source" toggle (default ON — turn it OFF when you
want each prompt to stand alone).

## Multi-turn support

The Qwen3.5 backend supports multi-turn chat at the LLM level. Two layers:

1. **Custom node** — `Qwen35Native` accepts an optional `messages_json`
   STRING input (JSON-encoded OpenAI-style messages list). When non-empty,
   it overrides `system_prompt` + `user_prompt` and is fed straight to
   `processor.apply_chat_template(...)` before generation.
2. **`QwenClient`** — `chat_messages()` (text-only) and `chat_messages_sync()`
   (vision) inject the messages list via the `__MESSAGES_JSON__` substitution
   token in `workflows/qwen35_text.json` / `qwen35_vision.json`. Empty token
   falls back to the legacy single-turn `(system, user)` pair, so existing
   planner/grounding code keeps working unchanged.

Context budget: Qwen3.5 supports up to 262k tokens (`max_position_embeddings`)
— in practice agent turns stay well under this. The expensive part is vision
(each 1440×1920 image ≈ 2700 tokens), so multi-turn chats with many uploaded
images still add up; the offload round-trip (~6s) is the per-call floor.

## Project layout

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_native/        # ComfyUI custom node (symlink into ComfyUI/custom_nodes/)
│       ├── __init__.py       # HTTP routes: /qwen35_native/{state,to_cpu,to_cuda,unload}
│       ├── manager.py        # Qwen35Manager: in-process transformers model + offload
│       └── node.py           # Qwen35Native ComfyUI node
├── agent/
│   ├── core.py               # QwenImageAgent orchestrator
│   ├── state.py              # UserContext / GenerationContext / Trajectory
│   ├── planner.py            # Information / Content / Generation level planning
│   ├── grounding.py          # Reason / Search / Memory / Feedback grounding
│   ├── qwen_client.py        # Qwen3.5 (text + vision) via ComfyUI HTTP → Qwen35Native
│   ├── comfyui_client.py     # ComfyUI HTTP client (image gen + text workflows)
│   ├── web_search.py         # DuckDuckGo + Bing fallback wrapper
│   └── memory_store.py       # Persistent text memory
├── workflows/
│   ├── qwen_image_edit.json        # Single-image Qwen-Image-Edit 2511 + Lightning 4-step
│   ├── qwen_image_edit_multi.json  # Multi-image (TextEncodeQwenImageEditPlus)
│   ├── qwen35_text.json            # Qwen3.5 text inference (supports __MESSAGES_JSON__) → ShowText
│   └── qwen35_vision.json          # Qwen3.5 vision inference (supports __MESSAGES_JSON__) → ShowText
├── tests/                    # e2e tests through ComfyUI + multi-turn offload + agent smoke
├── data/
│   └── memory/               # JSON memory store (auto-created)
├── .streamlit/config.toml    # Streamlit defaults (0.0.0.0:8501, headless)
├── config.py
├── main.py
├── streamlit_app.py          # Streamlit multi-turn chat UI (http://0.0.0.0:8501)
└── examples/
    └── demo.py
```


## Web search backend

The agent searches the web with **no external API key** — it scrapes search engines directly from the local machine via the [`ddgs`](https://pypi.org/project/ddgs/) package (the `duckduckgo-search` rename):

| Layer | Engine | Behavior |
|---|---|---|
| Web text search | **DuckDuckGo** (`ddgs.text`) | Primary. Summarized by Qwen3.5 before grounding. Retried up to `WEB_SEARCH_RETRIES` times with a fresh `DDGS()` each attempt (resets the primp connection pool / cookie jar / TLS state). |
| Image search | **DuckDuckGo** (`ddgs.images`) → **Bing** fallback (`cn.bing.com` scrape) | DDG first; if it returns nothing (e.g. GFW-blocked), fall back to Bing, which is reachable directly from CN networks. |

Notes:
- **Proxy**: `ddgs` inherits `HTTPS_PROXY`/`HTTP_PROXY` from the environment, but the common mihomo/clash proxy at `:7890` breaks TLS for the engines `ddgs` scrapes. The wrapper clears proxy env vars around every call by default; set `WEB_SEARCH_PROXY` in `.env` to opt back into a proxy.
- **CN networks**: DuckDuckGo is GFW-blocked. Set `WEB_SEARCH_DISABLE_DDG=1` (the default in `.env.example`) to skip DDG entirely — image search goes straight to Bing, and web text search returns `[]` (no Bing web fallback is implemented, since image-edit prompts don't need it). Unset it outside CN to use DuckDuckGo for both.

All search runs **locally** — there is no cloud search API call. See `agent/web_search.py`.

## Differences from the paper

| Paper | This repo |
|---|---|
| MLLM = GPT-5.5-0424 (cloud API) | Qwen3.5-4B (BF16) loaded in-process inside ComfyUI via transformers (fully local) |
| Google Search API + Jina | DuckDuckGo + Bing fallback (no API key needed) |
| Qwen-Image-2.0 backbone | Qwen-Image-Edit 2511 FP8 + Lightning 4-step LoRA |
| Multimodal memory retriever | Text-only JSON memory |
| Trained components | None — pure prompt/tool orchestration |

## License

MIT.

---

<a id="zh"></a>

# Qwen-Image-Agent（简体中文）

本项目是对 [Qwen-Image-Agent (Zhang et al., 2026)](https://arxiv.org/abs/2606.26907) 论文的「精神复现」——一个统一的智能体框架，旨在弥合「稀疏的用户请求」与「图像模型实际所需的丰富生成上下文」之间的**上下文鸿沟（Context Gap）**。

该智能体把用户请求视为*部分上下文*，通过**上下文感知规划（Context-Aware Planning）**与**上下文锚定（Context Grounding）**逐步构建出完整的*生成上下文*，最后再交给渲染器处理。

**单一 ComfyUI 进程**：文本推理、多模态推理与图像生成全部跑在 ComfyUI 进程内，无需任何外部 API 密钥，也没有 LLM 子进程。

## 架构

所有组件都在 ComfyUI 进程内：

| 组件 | 作用 | 生命周期 |
|---|---|---|
| ComfyUI 进程 | 承载 Qwen-Image-Edit 2511 FP8 + Lightning 4 步 LoRA，**同时**用 transformers 在进程内加载 Qwen3.5-4B (BF16) | 长期运行 |
| Agent 进程（`main.py` / `streamlit_app.py`） | 通过 HTTP 驱动 ComfyUI；告诉它何时把 Qwen3.5 在 GPU 与 CPU RAM 之间切换 | 每会话 |

**靠真正的 offload 共享 VRAM，不是子进程 swap。** Qwen3.5-4B 是被 ComfyUI 持有的 torch `nn.Module`。每次 LLM 调用前后，agent 给 ComfyUI 发两个 HTTP：

- `POST /qwen35_native/to_cuda` —— 把权重从 CPU RAM 移到 GPU（首次会触发懒加载，约 30 秒一次性开销；之后约 3 秒 PCIe 传输）。
- `POST /qwen35_native/to_cpu` —— 调用结束把权重移回 CPU RAM，把 VRAM 让给 diffusion 模型。

16 GB 显卡装不下 LLM（BF16 ~9 GB）和 Qwen-Image-Edit（~12 GB）共存，所以 agent 在 `/to_cuda` 之前还会 POST `/aris/free_soft` 把 diffusion 模型软卸载（模型对象保留在缓存里，只是搬到 CPU）。一个来回约 6 秒，比之前 kill+respawn 的 30-60 秒重载税低一个量级。

## 流水线

```
UserContext（文本 + 可选参考图像）
  │
  ├─ 1. 信息层规划（Information-level Planning）   识别缺失的上下文
  │
  ├─ 2. 上下文锚定（Context Grounding）            并行收集缺失上下文
  │     ├─ 推理 Reason   常识/逻辑（文本）              视觉（Qwen3.5 + 图像）
  │     ├─ 搜索 Search   网页（DuckDuckGo + Qwen3.5 摘要）   图像（逐图 Qwen3.5 打分）
  │     ├─ 记忆 Memory   对话历史 + 用户画像
  │     └─ 反馈 Feedback Qwen3.5 清单评估（迭代式）
  │
  ├─ 3. 内容层规划（Content-level Planning）       改写为详细提示词
  │
  ├─ 4. 生成（Generation）                         ComfyUI Qwen-Image-Edit 2511 + Lightning 4 步
  │       ↓
  │    反馈                                         VLM 评估；若不通过 → 回到第 3 步，最多 N 轮
  │
  └─ 5. 生成层规划（Generation-level Planning）    多图分配（为未来预留的接口）
```

所有 LLM/VLM 调用（规划、锚定、反馈）都经由 `QwenClient` → ComfyUI HTTP → `Qwen35Native` 节点 → 进程内的 Qwen3.5-4B 完成。Agent 通过 `/qwen35_native/to_{cpu,cuda}` HTTP 路由在每次调用前后切换模型的显存/CPU RAM 位置。图像生成则通过 ComfyUI 标准的 `KSampler` 路径完成。

## 端到端可用的功能

| 模块 | 后端 | 状态 |
|---|---|---|
| 信息层规划 | ComfyUI（Qwen35Native → 进程内 Qwen3.5） | ✅ |
| 内容层规划 | ComfyUI（Qwen35Native） | ✅ |
| 网页搜索锚定 | DuckDuckGo + Bing 兜底 + Qwen3.5 摘要 | ✅ |
| 推理（常识 / 逻辑） | ComfyUI（Qwen35Native） | ✅ |
| 推理（视觉） | ComfyUI（Qwen35Native，视觉工作流） | ✅ |
| 记忆（纯文本） | JSON 存储 | ✅ |
| 生成 | ComfyUI + Qwen-Image-Edit 2511 FP8 + Lightning 4 步 LoRA | ✅ |
| 反馈回路 | ComfyUI（Qwen35Native 视觉评估，附参考图） | ✅ |
| 图像搜索重排 | 逐图 Qwen3.5 打分（ComfyUI 视觉工作流） | ✅ |
| 多图编辑 | ComfyUI `qwen_image_edit_multi.json` + 网页搜索参考图 | ✅ |

## 安装

```bash
pip install -r requirements.txt
cp .env.example .env
# 将 COMFYUI_ENDPOINT 指向你的 ComfyUI 服务器（默认 http://localhost:8188）。
```

### ComfyUI 依赖

1. **ComfyUI 本体**，运行在 `COMFYUI_ENDPOINT`（默认 `http://localhost:8188`）。建议使用支持 `--async-offload` 与 `--enable-dynamic-vram` 的较新版本 ComfyUI —— VRAM 调度用的 `/aris/free_soft` 路由来自 async-offload 特性。
2. **Qwen-Image-Edit 2511 FP8** 放入 `models/diffusion_models/`；此外还需将 Qwen3-4B FP8 文本编码器放入 `models/text_encoders/`、Qwen-Image 的 VAE 放入 `models/vae/`、4 步 Lightning LoRA 放入 `models/loras/`。文件名在 `workflows/qwen_image_edit.json` 中配置。
3. **Qwen3.5-4B (BF16)** HuggingFace 权重放入 `models/LLM/Qwen3.5-4B/` —— 需要 `config.json`、`*.safetensors`（分片也行）、`tokenizer.json`、`preprocessor_config.json`、`chat_template.jinja`。Manager 通过 `transformers.AutoModelForImageTextToText` 加载，`dtype=bfloat16`。
4. **Qwen35Native 自定义节点** —— 从本仓库软链接到 ComfyUI：

   ```bash
   ln -s /home/user/github/qwen-image-agent/comfyui_nodes/qwen35_native \
         /home/user/github/ComfyUI/custom_nodes/qwen35_native
   ```

   重启 ComfyUI 并验证 HTTP 路由已注册：

   ```bash
   curl -s http://localhost:8188/qwen35_native/state
   # -> {"loaded": false, "device": null, "model_dir": "...Qwen3.5-4B"}
   ```

5. **[ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)**（pysssss）—— 提供 `ShowText|pysssss` 节点，用于通过 history API 输出文本结果。

### 选择 Qwen3.5 权重

默认的 `Qwen3.5-4B` BF16（~9 GB）是本仓库测试通过的版本。其他大小也可用，把 `QWEN35_NATIVE_MODEL_DIR` 指向对应的 checkpoint 目录即可：

- `Qwen3.5-4B`（BF16 ~9 GB）—— 默认；在 16 GB 显卡上靠 offload 与 diffusion 模型搭配得很好。
- `Qwen3.5-9B`（BF16 ~18 GB，或 FP8 ~12 GB）—— 质量更好；≥24 GB 显存才能舒服地 offload，或搭配更小的 diffusion checkpoint。

模型**完全在 ComfyUI 进程内加载**（不存在独立的 LLM 服务器）。所谓 offload 就是 `model.to('cpu')` / `model.to('cuda')` —— 权重在进程内存里常驻，只在 agent 请求时于 RAM 与 VRAM 之间迁移。

## 用法

```python
import asyncio
from agent import QwenImageAgent, UserContext

async def main():
    agent = QwenImageAgent()
    user_ctx = UserContext(
        prompt="Generate a stock information card for Amazon.com Inc. (AMZN) on 2023-08-04.",
        reference_images=[],            # 路径或 URL 列表
        user_id="demo_user",
    )
    result = await agent.run(user_ctx)
    print(result.final_image_path)
    for step in result.trajectory.steps:
        print(step)

asyncio.run(main())
```

命令行：

```bash
python main.py --prompt "Draw a parking lot with 5 red cars, 3 blue cars, and 2 black cars." \
               --output ./out.png
```

多图搜索编辑演示：

```bash
python -m examples.demo
```

## Web UI

本仓库自带一个聊天式 Web UI，支持 **多轮图片编辑**。每一轮可以把上一轮的输出当作源图，从而迭代精修（"再给它加个红蝴蝶结"、"把背景调暖一点"……）。对话历史写入 `MemoryStore`，并且会作为完整的 OpenAI 风格 `messages` 列表通过 `__MESSAGES_JSON__` 工作流 token 透传给 Qwen3.5，所以 LLM 看到的是真正的多轮上下文，而不是只有最新一轮。

在仓库根目录运行：

```bash
streamlit run streamlit_app.py
```

默认配置在 `.streamlit/config.toml` 里（监听 `0.0.0.0:8501`、headless、关闭使用统计）。需要临时覆盖时，可加 `--server.address 127.0.0.1 --server.port 8501`。

侧边栏可调：用户 ID、最大反馈轮数、seed、steps、CFG，以及 **"Use previous output as source"** 开关（默认开 —— 想让每轮独立就把这个关掉）。

## 多轮对话支持

Qwen3.5 后端在 LLM 层面原生支持多轮对话，分两层：

1. **自定义节点** —— `Qwen35Native` 增加了可选的 `messages_json` 字符串输入（JSON 编码的 OpenAI 风格消息列表）。非空时它会覆盖 `system_prompt` + `user_prompt`，原样喂给 `processor.apply_chat_template(...)` 后再生成。
2. **`QwenClient`** —— `chat_messages()`（纯文本）和 `chat_messages_sync()`（视觉）通过 `__MESSAGES_JSON__` 替换 token 把消息列表注入 `workflows/qwen35_text.json` / `qwen35_vision.json`。token 为空时回退到旧的单轮 `(system, user)` 调用，已有的 planner / grounding 代码完全不受影响。

上下文预算：Qwen3.5 支持最多 262k token（`max_position_embeddings`），实际上 agent 单轮远到不了这个上限。真正贵的是视觉（一张 1440×1920 图 ≈ 2700 token），所以带很多上传图的多轮对话还是会累加；每次调用的最低开销是 offload 来回的 ~6 秒。

## 项目结构

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_native/        # ComfyUI 自定义节点（软链接进 ComfyUI/custom_nodes/）
│       ├── __init__.py       # HTTP 路由：/qwen35_native/{state,to_cpu,to_cuda,unload}
│       ├── manager.py        # Qwen35Manager：进程内 transformers 模型 + offload
│       └── node.py           # Qwen35Native ComfyUI 节点
├── agent/
│   ├── core.py               # QwenImageAgent 编排器
│   ├── state.py              # UserContext / GenerationContext / Trajectory
│   ├── planner.py            # 信息层 / 内容层 / 生成层规划
│   ├── grounding.py          # 推理 / 搜索 / 记忆 / 反馈锚定
│   ├── qwen_client.py        # 经 ComfyUI HTTP 调 Qwen3.5；驱动 to_cpu/to_cuda offload
│   ├── comfyui_client.py     # ComfyUI HTTP 客户端（图像生成 + 文本工作流）
│   ├── web_search.py         # DuckDuckGo + Bing 兜底封装
│   └── memory_store.py       # 持久化文本记忆
├── workflows/
│   ├── qwen_image_edit.json        # 单图 Qwen-Image-Edit 2511 + Lightning 4 步
│   ├── qwen_image_edit_multi.json  # 多图（TextEncodeQwenImageEditPlus）
│   ├── qwen35_text.json            # Qwen3.5 文本推理（支持 __MESSAGES_JSON__）→ ShowText
│   └── qwen35_vision.json          # Qwen3.5 视觉推理（支持 __MESSAGES_JSON__）→ ShowText
├── tests/                    # 通过 ComfyUI 的 e2e 测试 + 多轮 offload + agent 冒烟测试
├── data/
│   └── memory/               # JSON 记忆存储（自动创建）
├── .streamlit/config.toml    # Streamlit 默认配置（0.0.0.0:8501、headless）
├── config.py
├── main.py
├── streamlit_app.py          # Streamlit 多轮聊天 UI（http://0.0.0.0:8501）
└── examples/
    └── demo.py
```


## 网页搜索后端

智能体搜索网页时**无需任何外部 API 密钥** —— 它通过 [`ddgs`](https://pypi.org/project/ddgs/) 包（`duckduckgo-search` 的新名）直接在本机抓取搜索引擎：

| 层级 | 引擎 | 行为 |
|---|---|---|
| 网页文本搜索 | **DuckDuckGo**（`ddgs.text`） | 主力。锚定前先由 Qwen3.5 做摘要。每次重试都新建一个 `DDGS()`（重置 primp 连接池 / cookie / TLS 状态），最多重试 `WEB_SEARCH_RETRIES` 次。 |
| 图像搜索 | **DuckDuckGo**（`ddgs.images`） → **Bing** 兜底（抓取 `cn.bing.com`） | 先用 DDG；若返回为空（例如被 GFW 拦截），则回退到 Bing —— Bing 在国内网络可直连。 |

说明：
- **代理**：`ddgs` 会继承环境里的 `HTTPS_PROXY`/`HTTP_PROXY`，但常见的 `:7890` mihomo/clash 代理会让 `ddgs` 抓取的引擎 TLS 握手失败。封装层默认在每次调用前后清空这些代理变量；如需走代理，在 `.env` 中设置 `WEB_SEARCH_PROXY`。
- **国内网络**：DuckDuckGo 被 GFW 拦截。设置 `WEB_SEARCH_DISABLE_DDG=1`（`.env.example` 的默认值）即可完全跳过 DDG —— 图像搜索直接走 Bing，网页文本搜索返回 `[]`（未实现 Bing 网页兜底，因为图像编辑类提示词用不上）。在海外时可取消该设置，对两者都启用 DuckDuckGo。

所有搜索都在**本地**运行 —— 不存在任何云端搜索 API 调用。详见 `agent/web_search.py`。

## 与论文的差异

| 论文 | 本仓库 |
|---|---|
| MLLM = GPT-5.5-0424（云端 API） | 通过 transformers 在 ComfyUI 进程内加载 Qwen3.5-4B (BF16)（完全本地） |
| Google Search API + Jina | DuckDuckGo + Bing 兜底（无需 API 密钥） |
| Qwen-Image-2.0 主干 | Qwen-Image-Edit 2511 FP8 + Lightning 4 步 LoRA |
| 多模态记忆检索器 | 纯文本 JSON 记忆 |
| 训练得到的组件 | 无 —— 纯提示词/工具编排 |

## 许可证

MIT。
