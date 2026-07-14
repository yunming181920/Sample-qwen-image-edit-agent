# TUTORIAL — Deploy & Use Qwen-Image-Agent

> 🌐 **语言 / Language：** [English](#en) ｜ [简体中文](#zh)

---

<a id="en"></a>

# TUTORIAL — Deploy & Use Qwen-Image-Agent

End-to-end walkthrough: install dependencies, wire up ComfyUI + llama-server, run the agent on a real prompt. Tested on AMD ROCm (RX 9070 XT, 16 GB) and should work on NVIDIA CUDA with the same steps.

Total setup time: ~1 hour (mostly model downloads). First agent run: ~3 minutes (cold model load + image gen).

---

## 1. What you need

| Component | Why | Notes |
|---|---|---|
| GPU with ≥ 16 GB VRAM | Qwen-Image-Edit FP8 + (optionally) Qwen3.6-27B both want to live here | 24 GB+ removes the VRAM-arbitration tax |
| ComfyUI running locally | Image generation backend + host for the in-process Qwen3.5-4B (when `VLM_BACKEND=transformers`) | Tested on ROCm 7.2 / CUDA 12.x |
| `llama-server` binary | External server for Qwen3.6-27B (only when `VLM_BACKEND=llamacpp`) | Build from the project's llama.cpp fork — see §4 |
| ≥ 8-core CPU + 32 GB RAM | System RAM caches parked LLM weights between calls | Parked 27B Q3_K_S occupies ~12 GB pinned |
| ~50 GB disk for models | Qwen-Image-Edit FP8 + VAE + TE + LoRA + Ideogram4 + Qwen3.6-27B GGUF + mmproj | See §3 for exact files |
| Python ≥ 3.10 | For the agent code | 3.13 tested |

Optional but recommended:
- **Bing reachable from your network** — image search uses Bing directly (no proxy needed from CN).
- **ComfyUI-Custom-Scripts (pysssss)** — provides `ShowText|pysssss` so Qwen3.5 text output surfaces via history API.
- **Ideogram API key** — for the Magic Prompt rewrite that boosts Ideogram4 T2I quality. Get one at https://developer.ideogram.ai/.

---

## 2. Clone & install

```bash
git clone <your-fork-or-this-repo> qwen-image-agent
cd qwen-image-agent
pip install -r requirements.txt
```

`requirements.txt` is intentionally minimal (httpx, ddgs, python-dotenv, pydantic, Pillow, streamlit) — the agent itself doesn't need torch. Torch lives in ComfyUI's venv.

---

## 3. Download models

Drop these under your ComfyUI `models/` directory:

```
models/
├── diffusion_models/
│   └── Qwen_Image_Edit_2511_FP8_ComfyUI_FP8.safetensors    (~10 GB)
├── text_encoders/
│   └── qwen_2.5_vl_7b_fp8_scaled.safetensors               (~7 GB)
├── vae/
│   └── qwen_image_vae.safetensors                           (~250 MB)
├── loras/
│   └── Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors   (~80 MB)
├── unet/
│   └── ideogram4.safetensors                                (~12 GB, only for pure-T2I)
└── LLM/
    ├── Qwen3.6-27B/                                          # for VLM_BACKEND=llamacpp (default)
    │   ├── Qwen3.6-27B-Q3_K_S.gguf                          (~12 GB)
    │   └── mmproj-BF16.gguf                                  (~2 GB)
    └── Qwen3.5-4B/                                           # for VLM_BACKEND=transformers
        ├── config.json
        ├── model.safetensors (sharded OK)
        ├── tokenizer.json
        ├── preprocessor_config.json
        └── chat_template.jinja                               (~9 GB BF16 total)
```

Sources:
- **Qwen-Image-Edit 2511 FP8**: search Hugging Face for `Qwen/Qwen-Image-Edit-2511`.
- **Lightning 4-step LoRA**: community upload `Qwen-Image-Edit-2511-Lightning-4steps`.
- **Ideogram4**: Hugging Face `ideogram/ideogram4` (or the project's local `ideogram4` repo).
- **Qwen3.6-27B GGUF + mmproj**: `Qwen/Qwen3.6-27B-GGUF` (Q3_K_S fits 16 GB GPU; Q5_K_M for 24 GB+).
- **Qwen3.5-4B BF16**: `Qwen/Qwen3.5-4B` (only needed when using the transformers backend).

You only need **one** of the two LLM dirs at a time. The default path in `.env` points at the 27B; switch in `.env` if you only downloaded the 4B.

---

## 4. Build `llama-server` (only for `VLM_BACKEND=llamacpp`)

`llama-server` runs Qwen3.6-27B + mmproj out of process. The agent drives it over HTTP, and around each call parks/unparks the weights between GPU and host pinned RAM via custom `/offload/{park,unpark}` routes. **Those routes are not in upstream llama.cpp** — you need the project's fork.

```bash
git clone <your-llama.cpp-fork> /home/USER/github/llama.cpp
cd /home/USER/github/llama.cpp

# AMD ROCm (RDNA4 / RX 9070 XT example — adjust AMDGPU_TARGET to your arch)
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGET=gfx1201
cmake --build build --target llama-server -j

# NVIDIA CUDA
cmake -B build -DGGML_CUDA=ON
cmake --build build --target llama-server -j
```

The binary lands at `build/bin/llama-server`. Set `LLAMACPP_HOME` in `.env` to the repo root (the launcher uses `$LLAMACPP_HOME/build/bin/llama-server`).

To find your AMD GPU arch: `rocminfo | grep gfx` (typical: `gfx1101` RX 7900, `gfx1201` RX 9070).

**LD_LIBRARY_PATH gotcha.** The HIP-enabled `llama-server` needs `libggml-hip.so` + `libamdhip64.so` from the build dir and `/opt/rocm/lib`. If you have an old CPU-only llama.cpp on the global `LD_LIBRARY_PATH` (e.g. via `.bashrc`), it'll shadow the new one and `--list-devices` returns nothing. `run_webui.sh` already prepends the right paths; if you launch manually, do:

```bash
export LD_LIBRARY_PATH=/home/USER/github/llama.cpp/build/bin:/opt/rocm/lib:$LD_LIBRARY_PATH
```

---

## 5. Configure `.env`

```bash
cp .env.example .env
```

Edit `.env` and verify these at minimum:

```dotenv
# ===== VLM backend (runtime-switchable in the Streamlit sidebar) =====
# llamacpp     -> llama-server Qwen3.6-27B + mmproj (default)
# transformers -> in-process Qwen3.5-4B via ComfyUI Qwen35Native node
VLM_BACKEND=llamacpp

# ===== ComfyUI =====
COMFYUI_ENDPOINT=http://localhost:8188
COMFYUI_TIMEOUT=1800

# ===== llama-server =====
LLAMACPP_HOST=127.0.0.1
LLAMACPP_PORT=8081
LLAMACPP_ENDPOINT=http://127.0.0.1:8081
LLAMACPP_HOME=/home/USER/github/llama.cpp
LLAMACPP_MODEL_PATH=/path/to/Qwen3.6-27B-Q3_K_S.gguf
LLAMACPP_MMPROJ_PATH=/path/to/mmproj-BF16.gguf
LLAMACPP_NGL=99
# 16 GB VRAM: use 8192 + single slot, NOT the 32k/4-slot default, or the
# vision encoder OOMs on the first VLM call.
LLAMACPP_CTX=8192
LLAMACPP_EXTRA_ARGS=--jinja

# ===== Qwen sampling defaults =====
LLM_MAX_TOKENS=1024
LLM_TEMPERATURE=0.7
LLM_TOP_P=0.8
LLM_TOP_K=20
LLM_REPEAT_PENALTY=1.0

# ===== Agent =====
MAX_FEEDBACK_ROUNDS=3
WEB_SEARCH_LIMIT=5
IMAGE_SEARCH_LIMIT=5
WEB_SEARCH_DISABLE_DDG=1

# ===== Ideogram Magic Prompt (optional; T2I quality boost) =====
# Leave IDEOGRAM_API_KEY empty to disable — agent falls back to plain prompt.
IDEOGRAM_API_KEY=
IDEOGRAM_MAGIC_PROMPT_ENABLED=1
IDEOGRAM_MAGIC_PROMPT_ASPECT_RATIO=1:1
```

---

## 6. Symlink the custom node into ComfyUI

The `comfyui_nodes/qwen35_native/` directory is a ComfyUI custom node. Symlink it so ComfyUI picks it up:

```bash
ln -s $(pwd)/comfyui_nodes/qwen35_native \
      /home/USER/github/ComfyUI/custom_nodes/qwen35_native
```

(Symlink, don't copy — `git pull` updates flow through automatically.)

This node hosts the in-process Qwen3.5-4B (transformers backend) **and** registers the `/qwen35_native/{state,to_cpu,to_cuda,unload}` HTTP routes the agent uses for VRAM arbitration. It's required even if you only use `VLM_BACKEND=llamacpp` — the routes are part of the parking handshake.

---

## 7. Start the stack

### One-shot (recommended)

```bash
./run_webui.sh
```

Brings up ComfyUI + llama-server (when needed), then runs `streamlit run streamlit_app.py` in the foreground. Useful flags:
- `--no-comfyui` / `--no-llamacpp` — assume that service is already running elsewhere.
- `--keep-comfyui` / `--keep-llamacpp` — don't kill the service when Streamlit exits.

### Manual (for debugging)

Start ComfyUI in one shell:

```bash
cd /home/USER/github/ComfyUI
python main.py --listen 127.0.0.1 --port 8188 \
  --use-flash-attention --async-offload 2 --enable-dynamic-vram \
  --supports-fp8-compute --default-hashing-function md5 --mmap-torch-files
```

Start llama-server in another (only when `VLM_BACKEND=llamacpp`):

```bash
GGML_CUDA_REGISTER_HOST=1 \
LD_LIBRARY_PATH=/home/USER/github/llama.cpp/build/bin:/opt/rocm/lib:$LD_LIBRARY_PATH \
/home/USER/github/llama.cpp/build/bin/llama-server \
  -m $LLAMACPP_MODEL_PATH \
  --mmproj $LLAMACPP_MMPROJ_PATH \
  -ngl 99 -c 8192 -np 1 \
  --host 127.0.0.1 --port 8081 \
  --jinja
```

`GGML_CUDA_REGISTER_HOST=1` enables pinned host memory so park/unpark hits PCIe DMA bandwidth instead of malloc'd memcpy.

Verify both endpoints:

```bash
curl -s http://127.0.0.1:8188/system_stats | head -c 100   # ComfyUI
curl -s http://127.0.0.1:8081/health                        # llama-server -> {"status":"ok"}
curl -s http://127.0.0.1:8188/qwen35_native/state           # custom node registered?
```

---

## 8. First run (smoke test)

### LLM smoke test (one chat call, no image gen)

```bash
cd /home/USER/github/qwen-image-agent
python -c "
import asyncio
from agent.qwen_client import make_qwen_client

async def main():
    q = make_qwen_client('llamacpp')   # or 'transformers'
    print(q.chat(
        system='Reply in one short sentence.',
        user='Say hi and tell me what 2+2 equals.',
        temperature=0.3,
        max_tokens=120,
    ))

asyncio.run(main())
"
```

**Expected**: ~10-30 s on first call (parked weights → unpark). Output like `Hello! 2+2 equals 4.`

If you see HTTP errors against `:8081`, check that llama-server is running. If you see OOM during unpark, drop `LLAMACPP_CTX` to 4096 and retry.

### End-to-end agent run

```bash
python main.py --prompt "一只猫在房顶，盯着屏幕" --output-dir ./outputs --trajectory -v
```

**Expected phases** (≈ 3 min total):
1. **Information planning** — 0 questions for this prompt (common-knowledge cat + scene).
2. **Content planning (Path B)** — long-form LLM paragraph.
3. **Ideogram Magic Prompt** — rewrites to ~2 KB structured JSON caption.
4. **Render** — Ideogram4 generates.
5. **Feedback round 0** — VLM checklist eval. If fail, content planner rewrites and re-renders (up to `MAX_FEEDBACK_ROUNDS`).

Look at `outputs/last_trajectory.json` for the full step-by-step trace.

---

## 9. Try all three scenarios

The agent classifies each prompt into one of three scenarios. Try these to exercise each path:

### TEXT_TO_IMAGE → Ideogram4

```bash
python main.py --prompt "一只猫在房顶，盯着屏幕"
# Expect: 0 search questions, scenario=text_to_image, workflow=ideogram4_t2i.json
```

### SMART_TEXT_TO_EDIT → multi-image edit

```bash
python main.py --prompt "孙笑川穿集英社优衣库联名五条悟短袖"
# Expect: 2 image_search questions (subject + attribute), scenario=smart_text_to_edit,
# workflow=qwen_image_edit_multi.json
```

### EDIT_WITH_USER_IMAGE → user image as source

```bash
python main.py --prompt "Redraw this photo in Van Gogh's Starry Night style" \
               --reference /path/to/portrait.jpg
# Expect: planner sees the user image (VLM-described), 1 image_search Q for the style,
# scenario=edit_with_user_image, workflow=qwen_image_edit_multi.json
```

---

## 10. What you'll see in `outputs/`

```
outputs/ideogram4_t2i_00001_.png      # pure T2I render
outputs/qwen_edit_multi_00001_.png    # multi-image edit (subject + attribute)
outputs/qwen_edit_00001_.png          # single-image edit (degraded from multi when no refs)
outputs/last_trajectory.json          # full step-by-step trace of the most recent run
```

Reference images downloaded during grounding live under `data/search_refs/ref_<hash>.jpg` so you can see what the VLM picked.

---

## 11. Configuration knobs

All in `.env` (override per-run by exporting to shell first):

| Var | Default | Effect |
|---|---|---|
| `VLM_BACKEND` | `llamacpp` | Pick the LLM/VLM. `transformers` = in-process 4B. |
| `MAX_FEEDBACK_ROUNDS` | 3 | VLM checklist rounds. 0 = single render, fastest. |
| `WEB_SEARCH_LIMIT` | 5 | Web text results per query |
| `IMAGE_SEARCH_LIMIT` | 5 | Image candidates per query |
| `WEB_SEARCH_DISABLE_DDG` | 1 | Skip DuckDuckGo (CN-friendly); image search goes straight to Bing |
| `WEB_SEARCH_RETRIES` | 3 | Retries per DDG call before fallback (ignored when `DISABLE_DDG=1`) |
| `MAX_DOWNLOADED_REFS` | 4 | Hard cap on downloaded reference images passed to renderer |
| `MAX_DOWNLOADED_REFS_PER_QUESTION` | 1 | Top-N per image_search question (after per-question rerank) |
| `RERANK_MAX` | 5 | Max candidates to score per question (one VLM call each) |
| `IMAGE_RERANK_MIN_SCORE` | 6 | Drop all candidates for a Q when best score is below this (0-10) |
| `LLAMACPP_CTX` | 32768 | llama-server context window. **Set to 8192 on 16 GB GPUs.** |
| `LLAMACPP_NGL` | 99 | GPU layers. 99 = all on GPU. |
| `LLAMACPP_EXTRA_ARGS` | `--jinja` | Extra CLI flags. Consider `--reasoning-preserve` for CoT models. |
| `IDEOGRAM_API_KEY` | (empty) | When set + `IDEOGRAM_MAGIC_PROMPT_ENABLED=1`, T2I prompts get the JSON caption rewrite. |
| `LLM_TEMPERATURE` | 0.7 | Default sampling temp for LLM calls |

---

## 12. Troubleshooting

### `Qwen35Native` missing from `/object_info`

The custom node crashed at import. Check ComfyUI's startup log:

```bash
tail -200 /home/USER/github/qwen-image-agent/logs/comfyui.log | grep -A5 qwen35
```

Common cause: missing `httpx` in ComfyUI's venv:

```bash
/home/USER/miniconda3/envs/comfyui/bin/pip install httpx
```

### llama-server crash during VLM call (HIP OOM at `hipblaslt.cpp`)

```
Hip error: 'out of memory'(2) at .../hipblaslt.cpp:147
```

Or, more insidiously, an `E allocating 248.10 MiB on device 0: cudaMalloc failed` line at startup that the server swallows — it'll look like it loaded fine, then crash on the first vision call.

Cause: 27B LLM (~12 GB) + mmproj (~2 GB) + KV cache + vision encoder workspace don't fit alongside ComfyUI's residual VRAM. Fix:

1. Drop context: `LLAMACPP_CTX=8192` (or 4096).
2. Use one slot: pass `-np 1` via `LLAMACPP_EXTRA_ARGS="--jinja -np 1"` (or edit `run_webui.sh`).
3. As a last resort, switch to `VLM_BACKEND=transformers` — the 4B model is much smaller and the multi-image VLM call is one batch.

### Image rerank scores all 10/10 (over-generous)

The Bing thumbnail-sized candidates can look "good enough" to a lenient VLM. Raise the bar by editing `IMAGE_RERANK_SINGLE_SYSTEM` in `agent/grounding.py` (be more strict on image size/resolution), or just raise `MAX_DOWNLOADED_REFS_PER_QUESTION` to give the renderer more options.

### Image rerank drops all candidates (quality gate fired)

The trajectory will show a `grounding.search.rerank_drop` step with the best score and threshold. If this fires on prompts you'd expect to have good search results, either:
- Bing returned the wrong thing — check `data/search_refs/` for what came back.
- The VLM is being too strict — lower `IMAGE_RERANK_MIN_SCORE`.

When the gate fires, the router degrades naturally to single-image edit or Ideogram4 T2I — that's by design.

### Ideogram Magic Prompt failed

Check `agent.log` for `Ideogram Magic Prompt failed; rendering with the planner's plain prompt instead`. Causes:
- `IDEOGRAM_API_KEY` missing or invalid.
- `IDEOGRAM4_REPO_PATH` points at a non-existent or wrong-version ideogram4 repo (the client loads `magic_prompt.py` via importlib).
- Network error reaching `api.ideogram.ai`.

The agent continues with the planner's plain prompt; only quality is affected.

### Image search returns nothing

- Verify Bing is reachable: `curl -I https://cn.bing.com` should be 200.
- The mihomo proxy at `127.0.0.1:7890` doesn't route Bing by default — either fix mihomo's config, or leave `WEB_SEARCH_DISABLE_DDG=1` and rely on direct Bing access.
- If you're outside CN and want DDG back: unset `WEB_SEARCH_DISABLE_DDG`.

### Generated image has identity bleed (face changed when only clothes should change)

The reference image probably contains a different person's face. Two fixes:
1. The per-image VLM rerank penalizes this (`relevance ≤ 3 → final caps at 3`) — check `data/search_refs/` to see what got through.
2. Set `MAX_DOWNLOADED_REFS_PER_QUESTION=1` to use a single, hand-trusted reference.

### Workflow submission returns 400 (`Required input is missing: filename_prefix`)

A `SaveImage` node lost its `filename_prefix` field (this happened to `ideogram4_t2i.json` once). Fix: open the workflow JSON and add `"filename_prefix": "prefix_name"` to the SaveImage node's `inputs`.

---

## 13. Project layout (quick reference)

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_native/            # symlink into ComfyUI/custom_nodes/
│       ├── __init__.py           # HTTP routes /qwen35_native/{state,to_cpu,to_cuda,unload}
│       ├── manager.py            # transformers model + torch offload
│       └── node.py               # Qwen35Native ComfyUI node
├── agent/
│   ├── core.py                   # QwenImageAgent orchestrator + scenario routing
│   ├── planner.py                # Information / Content / Generation planning
│   ├── grounding.py              # Reason / Search / Memory / Feedback
│   ├── qwen_client.py            # _BaseQwenClient + LlamaCpp / Transformers + factory
│   ├── comfyui_client.py         # ComfyUI HTTP client
│   ├── ideogram_client.py        # Ideogram Magic Prompt client
│   ├── web_search.py             # DDG (optional) + Bing image search
│   ├── memory_store.py           # per-user JSON memory
│   └── state.py                  # UserContext / AgentState / Trajectory
├── workflows/
│   ├── qwen_image_edit.json            # single-image edit
│   ├── qwen_image_edit_multi.json      # multi-image edit
│   ├── ideogram4_t2i.json              # pure T2I
│   ├── qwen35_text.json                # Qwen3.5 text → ShowText
│   └── qwen35_vision.json              # Qwen3.5 vision → ShowText
├── data/
│   ├── memory/<user_id>/         # JSON history + KB per user
│   └── search_refs/              # downloaded reference images (per run)
├── outputs/                      # generated PNGs + last_trajectory.json
├── logs/                         # comfyui.log + llama-server.log
├── examples/demo.py              # multi-image search-edit demo
├── tests/                        # routing + pipeline decision tests
├── config.py                     # .env loader, typed Settings
├── main.py                       # CLI entrypoint
├── streamlit_app.py              # Streamlit chat UI
├── run_webui.sh                  # one-shot launcher
├── .env.example
├── AGENTS.md / PROGRESS.md / CLAUDE.md   # engineering docs
├── README.md / TUTORIAL.md       # this file
└── 2606.26907(.txt)              # reference paper
```

---

## 14. Next steps

- Read `AGENTS.md` for engineering conventions, common pitfalls, and a "when you want to change X, look at Y" table.
- Read `PROGRESS.md` for what's done vs in-flight.
- To swap to a different LLM (e.g., Qwen3-32B), point `LLAMACPP_MODEL_PATH`/`LLAMACPP_MMPROJ_PATH` at new files — the rest of the stack doesn't change.
- To swap the image model, edit the workflow JSON to point `UNETLoader` at a different checkpoint.

If something breaks, the trajectory dump (`--trajectory` flag) + agent log (`-v`) is the fastest way to see where.

---

<a id="zh"></a>

# 教程 —— 部署并使用 Qwen-Image-Agent

端到端的完整部署指南：装依赖、接 ComfyUI + llama-server、用真实提示词跑通智能体。已在 AMD ROCm（RX 9070 XT，16 GB）上测试，NVIDIA CUDA 按相同步骤也能用。

总安装时间：约 1 小时（主要花在下载模型上）。首次运行智能体：约 3 分钟（含模型冷启动 + 图像生成）。

---

## 1. 你需要准备什么

| 组件 | 用途 | 说明 |
|---|---|---|
| 显存 ≥ 16 GB 的 GPU | Qwen-Image-Edit FP8 + 可选的 Qwen3.6-27B 都想住进来 | 24 GB+ 可以拆掉 VRAM 仲裁税 |
| 本地运行的 ComfyUI | 图像生成后端；`VLM_BACKEND=transformers` 时还驻留 Qwen3.5-4B | 已在 ROCm 7.2 / CUDA 12.x 测试 |
| `llama-server` 二进制 | 外部进程跑 Qwen3.6-27B（仅 `VLM_BACKEND=llamacpp` 时需要） | 从项目的 llama.cpp fork 编译 —— 见 §4 |
| ≥ 8 核 CPU + 32 GB 内存 | parked 权重暂存在 host pinned RAM | 27B Q3_K_S parked 状态约占 12 GB |
| 约 50 GB 磁盘 | Qwen-Image-Edit FP8 + VAE + TE + LoRA + Ideogram4 + Qwen3.6-27B GGUF + mmproj | 具体见 §3 |
| Python ≥ 3.10 | 跑智能体代码 | 已测 3.13 |

可选但推荐：
- **网络能访问 Bing** —— 图像搜索直接走 Bing（国内可直连，无需代理）。
- **ComfyUI-Custom-Scripts（pysssss）** —— 提供 `ShowText|pysssss`，让 Qwen3.5 文本输出通过 history API 暴露。
- **Ideogram API key** —— 用于 Magic Prompt 改写，提升 Ideogram4 T2I 质量。到 https://developer.ideogram.ai/ 申请。

---

## 2. 克隆与安装

```bash
git clone <your-fork-or-this-repo> qwen-image-agent
cd qwen-image-agent
pip install -r requirements.txt
```

`requirements.txt` 刻意精简（httpx、ddgs、python-dotenv、pydantic、Pillow、streamlit）—— 智能体本身不需要 torch。torch 在 ComfyUI 的 venv 里。

---

## 3. 下载模型

把这些文件放到 ComfyUI 的 `models/` 目录下：

```
models/
├── diffusion_models/
│   └── Qwen_Image_Edit_2511_FP8_ComfyUI_FP8.safetensors    （约 10 GB）
├── text_encoders/
│   └── qwen_2.5_vl_7b_fp8_scaled.safetensors               （约 7 GB）
├── vae/
│   └── qwen_image_vae.safetensors                           （约 250 MB）
├── loras/
│   └── Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors   （约 80 MB）
├── unet/
│   └── ideogram4.safetensors                                （约 12 GB，仅纯 T2I 需要）
└── LLM/
    ├── Qwen3.6-27B/                                          # VLM_BACKEND=llamacpp（默认）用
    │   ├── Qwen3.6-27B-Q3_K_S.gguf                          （约 12 GB）
    │   └── mmproj-BF16.gguf                                  （约 2 GB）
    └── Qwen3.5-4B/                                           # VLM_BACKEND=transformers 用
        ├── config.json
        ├── model.safetensors（分片也行）
        ├── tokenizer.json
        ├── preprocessor_config.json
        └── chat_template.jinja                               （BF16 总共约 9 GB）
```

来源：
- **Qwen-Image-Edit 2511 FP8**：在 HuggingFace 上搜 `Qwen/Qwen-Image-Edit-2511`。
- **Lightning 4 步 LoRA**：社区上传 `Qwen-Image-Edit-2511-Lightning-4steps`。
- **Ideogram4**：HuggingFace `ideogram/ideogram4`（或项目本地的 `ideogram4` repo）。
- **Qwen3.6-27B GGUF + mmproj**：`Qwen/Qwen3.6-27B-GGUF`（16 GB 显卡选 Q3_K_S；24 GB+ 可选 Q5_K_M）。
- **Qwen3.5-4B BF16**：`Qwen/Qwen3.5-4B`（仅当用 transformers 后端时需要）。

同一时刻只需要**一个** LLM 目录。`.env` 默认指向 27B；只下了 4B 就在 `.env` 里改路径。

---

## 4. 编译 `llama-server`（仅 `VLM_BACKEND=llamacpp` 时需要）

`llama-server` 在独立进程里跑 Qwen3.6-27B + mmproj。Agent 通过 HTTP 驱动它，每次调用前后用自定义的 `/offload/{park,unpark}` 路由在 GPU 和 host pinned RAM 之间搬权重。**这两个路由上游 llama.cpp 没有** —— 必须用项目的 fork。

```bash
git clone <你的 llama.cpp fork> /home/USER/github/llama.cpp
cd /home/USER/github/llama.cpp

# AMD ROCm（RDNA4 / RX 9070 XT 示例 —— 按你的架构调 AMDGPU_TARGET）
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGET=gfx1201
cmake --build build --target llama-server -j

# NVIDIA CUDA
cmake -B build -DGGML_CUDA=ON
cmake --build build --target llama-server -j
```

编译产物在 `build/bin/llama-server`。在 `.env` 里把 `LLAMACPP_HOME` 设成 repo 根目录（启动脚本用 `$LLAMACPP_HOME/build/bin/llama-server`）。

查 AMD GPU 架构：`rocminfo | grep gfx`（常见：RX 7900 → `gfx1101`，RX 9070 → `gfx1201`）。

**LD_LIBRARY_PATH 坑**。HIP 版 `llama-server` 要用 build 目录里的 `libggml-hip.so` + `/opt/rocm/lib` 下的 `libamdhip64.so`。如果系统全局 `LD_LIBRARY_PATH` 里有老的 CPU-only llama.cpp（比如 `.bashrc` 加的），它会遮蔽新版本，导致 `--list-devices` 看不到 GPU。`run_webui.sh` 已经自动 prepend 了正确路径；手动启动时需要：

```bash
export LD_LIBRARY_PATH=/home/USER/github/llama.cpp/build/bin:/opt/rocm/lib:$LD_LIBRARY_PATH
```

---

## 5. 配置 `.env`

```bash
cp .env.example .env
```

至少核对以下内容：

```dotenv
# ===== VLM 后端（Streamlit 侧边栏可运行时切换）=====
# llamacpp     -> llama-server Qwen3.6-27B + mmproj（默认）
# transformers -> ComfyUI 内进程 Qwen3.5-4B（Qwen35Native 节点）
VLM_BACKEND=llamacpp

# ===== ComfyUI =====
COMFYUI_ENDPOINT=http://localhost:8188
COMFYUI_TIMEOUT=1800

# ===== llama-server =====
LLAMACPP_HOST=127.0.0.1
LLAMACPP_PORT=8081
LLAMACPP_ENDPOINT=http://127.0.0.1:8081
LLAMACPP_HOME=/home/USER/github/llama.cpp
LLAMACPP_MODEL_PATH=/path/to/Qwen3.6-27B-Q3_K_S.gguf
LLAMACPP_MMPROJ_PATH=/path/to/mmproj-BF16.gguf
LLAMACPP_NGL=99
# 16 GB 显卡：务必 8192 + 单 slot。默认 32k/4 slot 第一次 VLM 调用就 OOM。
LLAMACPP_CTX=8192
LLAMACPP_EXTRA_ARGS=--jinja

# ===== Qwen 采样默认值 =====
LLM_MAX_TOKENS=1024
LLM_TEMPERATURE=0.7
LLM_TOP_P=0.8
LLM_TOP_K=20
LLM_REPEAT_PENALTY=1.0

# ===== Agent =====
MAX_FEEDBACK_ROUNDS=3
WEB_SEARCH_LIMIT=5
IMAGE_SEARCH_LIMIT=5
WEB_SEARCH_DISABLE_DDG=1

# ===== Ideogram Magic Prompt（可选，提升 T2I 质量）=====
# IDEOGRAM_API_KEY 留空即禁用 —— agent 会回退到原始 planner prompt。
IDEOGRAM_API_KEY=
IDEOGRAM_MAGIC_PROMPT_ENABLED=1
IDEOGRAM_MAGIC_PROMPT_ASPECT_RATIO=1:1
```

---

## 6. 把自定义节点软链接进 ComfyUI

`comfyui_nodes/qwen35_native/` 是 ComfyUI 自定义节点。软链过去让它加载：

```bash
ln -s $(pwd)/comfyui_nodes/qwen35_native \
      /home/USER/github/ComfyUI/custom_nodes/qwen35_native
```

（软链而不是拷贝 —— `git pull` 时更新自动生效。）

这个节点既承载 in-process Qwen3.5-4B（transformers 后端），**也**注册 `/qwen35_native/{state,to_cpu,to_cuda,unload}` HTTP 路由 —— VRAM 仲裁握手要用。即使你只用 `VLM_BACKEND=llamacpp`，这个节点也得装上。

---

## 7. 启动整套服务

### 一键启动（推荐）

```bash
./run_webui.sh
```

按需拉起 ComfyUI + llama-server，然后前台跑 `streamlit run streamlit_app.py`。常用 flag：
- `--no-comfyui` / `--no-llamacpp` —— 假设该服务已在别处运行。
- `--keep-comfyui` / `--keep-llamacpp` —— Streamlit 退出时不杀进程。

### 手动启动（调试用）

一个 shell 启 ComfyUI：

```bash
cd /home/USER/github/ComfyUI
python main.py --listen 127.0.0.1 --port 8188 \
  --use-flash-attention --async-offload 2 --enable-dynamic-vram \
  --supports-fp8-compute --default-hashing-function md5 --mmap-torch-files
```

另一个 shell 启 llama-server（仅 `VLM_BACKEND=llamacpp` 时）：

```bash
GGML_CUDA_REGISTER_HOST=1 \
LD_LIBRARY_PATH=/home/USER/github/llama.cpp/build/bin:/opt/rocm/lib:$LD_LIBRARY_PATH \
/home/USER/github/llama.cpp/build/bin/llama-server \
  -m $LLAMACPP_MODEL_PATH \
  --mmproj $LLAMACPP_MMPROJ_PATH \
  -ngl 99 -c 8192 -np 1 \
  --host 127.0.0.1 --port 8081 \
  --jinja
```

`GGML_CUDA_REGISTER_HOST=1` 启用 pinned host memory，让 park/unpark 走 PCIe DMA 而不是 malloc 拷贝。

验证两个端点：

```bash
curl -s http://127.0.0.1:8188/system_stats | head -c 100   # ComfyUI
curl -s http://127.0.0.1:8081/health                        # llama-server → {"status":"ok"}
curl -s http://127.0.0.1:8188/qwen35_native/state           # 自定义节点注册了吗
```

---

## 8. 首次运行（冒烟测试）

### LLM 单调用冒烟（不渲染图）

```bash
cd /home/USER/github/qwen-image-agent
python -c "
import asyncio
from agent.qwen_client import make_qwen_client

async def main():
    q = make_qwen_client('llamacpp')   # 或 'transformers'
    print(q.chat(
        system='Reply in one short sentence.',
        user='Say hi and tell me what 2+2 equals.',
        temperature=0.3,
        max_tokens=120,
    ))

asyncio.run(main())
"
```

**预期**：约 10–30 秒（parked 权重 → unpark）。输出形如 `Hello! 2+2 equals 4.`。

如果 `:8081` 报 HTTP 错，看 llama-server 是否在跑。如果 unpark 时 OOM，把 `LLAMACPP_CTX` 调到 4096 再试。

### 端到端跑一次

```bash
python main.py --prompt "一只猫在房顶，盯着屏幕" --output-dir ./outputs --trajectory -v
```

**预期阶段**（共约 3 分钟）：
1. **信息层规划** —— 这条提示词出 0 题（猫 + 场景属通用常识）。
2. **内容层规划 Path B** —— LLM 组装的长段。
3. **Ideogram Magic Prompt** —— 改写成约 2 KB 的结构化 JSON caption。
4. **渲染** —— Ideogram4 出图。
5. **反馈 round 0** —— VLM 清单评估。失败则改 prompt 重渲染（最多 `MAX_FEEDBACK_ROUNDS` 轮）。

完整轨迹看 `outputs/last_trajectory.json`。

---

## 9. 三个 scenario 都试一遍

Agent 把每条提示词分类到三个 scenario 之一。下面三条分别走通每条路径：

### TEXT_TO_IMAGE → Ideogram4

```bash
python main.py --prompt "一只猫在房顶，盯着屏幕"
# 预期：0 道搜索题，scenario=text_to_image，workflow=ideogram4_t2i.json
```

### SMART_TEXT_TO_EDIT → 多图编辑

```bash
python main.py --prompt "孙笑川穿集英社优衣库联名五条悟短袖"
# 预期：2 道 image_search 题（subject + attribute），scenario=smart_text_to_edit，
# workflow=qwen_image_edit_multi.json
```

### EDIT_WITH_USER_IMAGE → 用户图作为源图

```bash
python main.py --prompt "Redraw this photo in Van Gogh's Starry Night style" \
               --reference /path/to/portrait.jpg
# 预期：planner 看见用户图（VLM 描述），1 道 image_search 题问风格，
# scenario=edit_with_user_image，workflow=qwen_image_edit_multi.json
```

---

## 10. `outputs/` 里会看到什么

```
outputs/ideogram4_t2i_00001_.png      # 纯 T2I 渲染
outputs/qwen_edit_multi_00001_.png    # 多图编辑（subject + attribute）
outputs/qwen_edit_00001_.png          # 单图编辑（多图降级时出现）
outputs/last_trajectory.json          # 最近一次运行的完整 step 轨迹
```

锚定阶段下载的参考图保存在 `data/search_refs/ref_<hash>.jpg`，便于查看 VLM 最终选中了哪些。

---

## 11. 配置项一览

全部在 `.env`（运行前导出到 shell 即可按次覆盖）：

| 变量 | 默认值 | 作用 |
|---|---|---|
| `VLM_BACKEND` | `llamacpp` | 选 LLM/VLM。`transformers` = 进程内 4B。 |
| `MAX_FEEDBACK_ROUNDS` | 3 | VLM 清单评估轮数。0 = 单次渲染，最快。 |
| `WEB_SEARCH_LIMIT` | 5 | 每次查询的网页文本结果数 |
| `IMAGE_SEARCH_LIMIT` | 5 | 每次查询的图像候选数 |
| `WEB_SEARCH_DISABLE_DDG` | 1 | 跳过 DuckDuckGo（国内友好）；图像搜索直接走 Bing |
| `WEB_SEARCH_RETRIES` | 3 | DDG 每次调用的重试次数（`DISABLE_DDG=1` 时忽略） |
| `MAX_DOWNLOADED_REFS` | 4 | 传给渲染器的参考图总数硬上限 |
| `MAX_DOWNLOADED_REFS_PER_QUESTION` | 1 | 每道 image_search 题保留的 Top-N |
| `RERANK_MAX` | 5 | 每道题最多打几张候选（每张一次 VLM 调用） |
| `IMAGE_RERANK_MIN_SCORE` | 6 | best score 低于此则整组丢弃（0-10） |
| `LLAMACPP_CTX` | 32768 | llama-server 上下文窗口。**16 GB 显卡务必设为 8192。** |
| `LLAMACPP_NGL` | 99 | GPU 层数。99 = 全部放 GPU。 |
| `LLAMACPP_EXTRA_ARGS` | `--jinja` | 额外 CLI 参数。CoT 模型可考虑加 `--reasoning-preserve`。 |
| `IDEOGRAM_API_KEY` | (空) | 配上 + `IDEOGRAM_MAGIC_PROMPT_ENABLED=1` 后，T2I prompt 走 JSON caption 改写 |
| `LLM_TEMPERATURE` | 0.7 | LLM 调用的默认采样温度 |

---

## 12. 故障排查

### `Qwen35Native` 未出现在 `/object_info`

自定义节点导入崩了。看 ComfyUI 启动日志：

```bash
tail -200 /home/USER/github/qwen-image-agent/logs/comfyui.log | grep -A5 qwen35
```

常见原因：ComfyUI 的虚拟环境缺 `httpx`：

```bash
/home/USER/miniconda3/envs/comfyui/bin/pip install httpx
```

### llama-server 在 VLM 调用时崩（HIP OOM at `hipblaslt.cpp`）

```
Hip error: 'out of memory'(2) at .../hipblaslt.cpp:147
```

或者更隐蔽的：启动时有一行 `E allocating 248.10 MiB on device 0: cudaMalloc failed`，但服务器假装加载成功 —— 第一次 vision 调用就崩。

原因：27B LLM（~12 GB）+ mmproj（~2 GB）+ KV cache + 视觉编码器 workspace，加上 ComfyUI 残留显存，挤不下。修复：

1. 缩小 ctx：`LLAMACPP_CTX=8192`（或 4096）。
2. 单 slot：通过 `LLAMACPP_EXTRA_ARGS="--jinja -np 1"`（或改 `run_webui.sh`）。
3. 实在不行换 `VLM_BACKEND=transformers` —— 4B 小得多，多图 VLM 调用是 batch 也不崩。

### 图像重排全是 10/10（VLM 太宽容）

Bing 缩略图尺寸的候选对宽容的 VLM 来说"看起来都还行"。两种调法：
- 改严 `agent/grounding.py::IMAGE_RERANK_SINGLE_SYSTEM`（对图像尺寸/分辨率更挑剔）。
- 或调高 `MAX_DOWNLOADED_REFS_PER_QUESTION`，让渲染器有更多备选。

### 图像重排丢弃所有候选（质量门触发）

trajectory 里会有 `grounding.search.rerank_drop` step，含 best_score 与 threshold。如果你以为该有好的搜索结果却触发了：
- Bing 返回了不对题的图 —— 看 `data/search_refs/` 实际下了什么。
- VLM 太严 —— 调低 `IMAGE_RERANK_MIN_SCORE`。

质量门触发后，路由会自然降级到单图编辑或 Ideogram4 T2I —— 这是设计行为。

### Ideogram Magic Prompt 失败

agent.log 里搜 `Ideogram Magic Prompt failed; rendering with the planner's plain prompt instead`。原因：
- `IDEOGRAM_API_KEY` 没填或无效。
- `IDEOGRAM4_REPO_PATH` 指向不存在或版本不对的 ideogram4 repo（客户端用 importlib 加载 `magic_prompt.py`）。
- 到 `api.ideogram.ai` 网络不通。

Agent 会用 planner 的原始 prompt 继续，只是质量打折。

### 图像搜索返回为空

- 确认 Bing 可达：`curl -I https://cn.bing.com` 应是 200。
- `127.0.0.1:7890` 的 mihomo 默认不转发 Bing —— 修 mihomo 配置，或保持 `WEB_SEARCH_DISABLE_DDG=1` 走 Bing 直连。
- 海外想恢复 DDG：取消设置 `WEB_SEARCH_DISABLE_DDG`。

### 生成图出现身份串扰（本应只改衣服，连脸都变了）

参考图里很可能含另一个人的脸。两种修复：
1. 逐图 VLM 重排已对此惩罚（`relevance ≤ 3 → final caps at 3`）—— 看 `data/search_refs/` 哪些漏了进来。
2. 设 `MAX_DOWNLOADED_REFS_PER_QUESTION=1`，只用一张你手动认可的参考图。

### 工作流提交返回 400（`Required input is missing: filename_prefix`）

某个 `SaveImage` 节点丢了 `filename_prefix` 字段（`ideogram4_t2i.json` 之前踩过）。修复：打开 workflow JSON，给 SaveImage 节点的 `inputs` 加上 `"filename_prefix": "prefix_name"`。

---

## 13. 项目结构（速查）

```
qwen-image-agent/
├── comfyui_nodes/
│   └── qwen35_native/            # 软链到 ComfyUI/custom_nodes/
│       ├── __init__.py           # HTTP 路由 /qwen35_native/{state,to_cpu,to_cuda,unload}
│       ├── manager.py            # transformers 模型 + torch offload
│       └── node.py               # Qwen35Native ComfyUI 节点
├── agent/
│   ├── core.py                   # QwenImageAgent 编排器 + scenario 路由
│   ├── planner.py                # 信息层 / 内容层 / 生成层规划
│   ├── grounding.py              # 推理 / 搜索 / 记忆 / 反馈锚定
│   ├── qwen_client.py            # _BaseQwenClient + LlamaCpp / Transformers 子类 + 工厂
│   ├── comfyui_client.py         # ComfyUI HTTP 客户端
│   ├── ideogram_client.py        # Ideogram Magic Prompt 客户端
│   ├── web_search.py             # DDG（可选）+ Bing 图像搜索
│   ├── memory_store.py           # 按用户 JSON 记忆
│   └── state.py                  # UserContext / AgentState / Trajectory
├── workflows/
│   ├── qwen_image_edit.json            # 单图编辑
│   ├── qwen_image_edit_multi.json      # 多图编辑
│   ├── ideogram4_t2i.json              # 纯 T2I
│   ├── qwen35_text.json                # Qwen3.5 文本 → ShowText
│   └── qwen35_vision.json              # Qwen3.5 视觉 → ShowText
├── data/
│   ├── memory/<user_id>/         # 每个用户的 JSON 历史 + KB
│   └── search_refs/              # 下载的参考图（按次）
├── outputs/                      # 渲染 PNG + last_trajectory.json
├── logs/                         # comfyui.log + llama-server.log
├── examples/demo.py              # 多图搜索-编辑 demo
├── tests/                        # 路由 + 流水线决策测试
├── config.py                     # .env 加载器，typed Settings
├── main.py                       # CLI 入口
├── streamlit_app.py              # Streamlit 聊天 UI
├── run_webui.sh                  # 一键启动器
├── .env.example
├── AGENTS.md / PROGRESS.md / CLAUDE.md   # 工程向文档
├── README.md / TUTORIAL.md       # 本文件
└── 2606.26907(.txt)              # 参考论文
```

---

## 14. 下一步

- 读 `AGENTS.md`，了解工程约定、常见坑、"想改 X 先看 Y"对照表。
- 读 `PROGRESS.md`，了解已完工 vs 进行中。
- 换其他 LLM（如 Qwen3-32B）：改 `LLAMACPP_MODEL_PATH` / `LLAMACPP_MMPROJ_PATH` 指向新文件，其他不动。
- 换图像模型：编辑对应 workflow JSON，把 `UNETLoader` 指向另一个 checkpoint。

出问题时，trajectory 转储（`--trajectory` 参数）+ agent 日志（`-v`）是定位故障点最快的方式。
