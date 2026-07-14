# AGENTS.md — Qwen-Image-Agent 开发指南

> 这份文档是给「人或 AI agent」看的工程向入口。论文背景看 `2606.26907.txt`，用户向介绍看 `README.md`，当前进度看 `PROGRESS.md`。修改代码前至少读完本文的「运行时流水线」和「常见坑」两节。

## 1. 项目要做什么

构建一个**生图 agent**，把用户的稀疏请求变成 ComfyUI 能直接执行的丰富生成上下文。核心决策点：

- 用 **VLM**（Transformers 加载的 Qwen3.5-4B，**或** llama.cpp 加载的 Qwen3.6-27B）对用户提示词做联想与规划。
- agent 自己判断：是去**联网搜索**（网页文本搜索补事实 / 图像搜索补视觉参考）补齐缺失元素后做图片编辑，还是直接**扩充提示词**走文生图。
- 最终统一交给 **ComfyUI** 渲染：编辑路径用 Qwen-Image-Edit 2511 + Lightning 4-step；纯 T2I 路径用 Ideogram4。

论文原版（`2606.26907`）叫这个 mismatch 为 **Context Gap**，agent 的工作就是把它填上。

## 2. 仓库地图

```
qwen-image-agent/
├── agent/                     # Python 编排层（agent 进程）
│   ├── core.py                #   QwenImageAgent.run() —— 顶层流水线
│   ├── state.py               #   UserContext / AgentState / Trajectory 等数据类
│   ├── planner.py             #   Information / Content / Generation-level Planning
│   ├── grounding.py           #   Reason / Search / Memory / Feedback 四类锚定
│   ├── qwen_client.py         #   VLM 客户端：Transformers & LlamaCpp 双后端，统一接口
│   ├── comfyui_client.py      #   ComfyUI HTTP 客户端（render + text workflow）
│   ├── ideogram_client.py     #   Ideogram Magic Prompt 扩写（仅 T2I 路径用）
│   ├── web_search.py          #   DuckDuckGo + Bing 兜底，无 API key
│   └── memory_store.py        #   JSON 持久化对话历史
├── comfyui_nodes/
│   └── qwen35_native/         # ComfyUI 自定义节点（symlink 到 ComfyUI/custom_nodes/）
│       ├── __init__.py        #   /qwen35_native/{state,to_cpu,to_cuda,unload} 路由
│       ├── manager.py         #   transformers 模型 + 真实 offload
│       └── node.py            #   Qwen35Native 节点
├── workflows/                 # ComfyUI workflow 模板（含 __TOKEN__ 替换占位符）
│   ├── qwen_image_edit.json          # 单图编辑：Qwen-Image-Edit 2511 + Lightning 4-step
│   ├── qwen_image_edit_multi.json    # 多图编辑：TextEncodeQwenImageEditPlus
│   ├── ideogram4_t2i.json            # 纯 T2I（替换了被删的 qwen_image_t2i.json）
│   ├── qwen35_text.json              # Qwen3.5 文本推理 → ShowText
│   └── qwen35_vision.json            # Qwen3.5 视觉推理 → ShowText
├── tests/                     # e2e + 多轮 offload + agent 冒烟测试
├── examples/demo.py           # 多图搜索-编辑 demo
├── data/
│   ├── memory/                #   JSON 记忆存储（自动创建）
│   └── search_refs/           #   图像搜索下载的参考图（自动创建）
├── outputs/                   # 渲染结果 + trajectory
├── logs/                      # run_webui.sh 启动的 comfyui/llama-server 日志
├── 2606.26907(.txt)           # 论文 PDF + 文本版
├── config.py                  # 环境变量 → typed Settings
├── main.py                    # CLI 入口
├── streamlit_app.py           # Streamlit 多轮聊天 UI
├── run_webui.sh               # 一键拉起 ComfyUI + (可选) llama-server + Streamlit
├── requirements.txt
├── .env.example
└── AGENTS.md / PROGRESS.md / CLAUDE.md / README.md / TUTORIAL.md
```

## 3. 运行时架构

**两个长跑进程，一个 agent 进程**：

| 进程 | 装着什么 | 谁启动 |
|---|---|---|
| ComfyUI (`:8188`) | Qwen-Image-Edit 2511 FP8 + Lightning LoRA；当 `VLM_BACKEND=transformers` 时还驻留 Qwen3.5-4B | `run_webui.sh` 或手动 |
| llama-server (`:8081`) | Qwen3.6-27B + mmproj，仅 `VLM_BACKEND=llamacpp` 时需要 | `run_webui.sh` 或手动 |
| Agent 进程 | `main.py` 或 `streamlit_app.py`；通过 HTTP 驱动上面两个 | 你 |

**关键约束：16GB 显卡装不下 LLM 和扩散模型同时在线。** 每次 VLM 调用前后，agent 都要走一遍 VRAM 仲裁：

```
agent 调 VLM 前：
  POST ComfyUI  /aris/free_soft           # 把扩散模型软卸载到 CPU（对象缓存保留）
  然后：
    transformers 后端: POST /qwen35_native/to_cuda   # LLM 权重 CPU→GPU
    llamacpp 后端:     POST /offload/unpark          # 同上， llama.cpp fork 的 C API
agent 调 VLM 后：
    transformers 后端: POST /qwen35_native/to_cpu
    llamacpp 后端:     POST /offload/park
```

这一来一回约 6 秒，是每次 LLM/VLM 调用的固定开销。`_vlm_session()` 在 `agent/qwen_client.py` 里用上下文管理器封装了。

## 4. 运行时流水线（`agent/core.py::QwenImageAgent.run`）

```
UserContext (text + optional reference images)
  │
  0. Memory grounding                     对话历史 + KB（profile 抽取已移除）
  1. Information-level Planning           识别缺失上下文，给每个问题打 route
  │  └─ classify_scenario()               确定性路由：看用户图 + image_search 问题
  │     → TEXT_TO_IMAGE / EDIT_WITH_USER_IMAGE / SMART_TEXT_TO_EDIT
  2. Context Grounding (并行)             Reason + Search 各开一个线程
  │     ├─ Reason     commonsense / logical / visual（visual 走 VLM）
  │     ├─ Search     web_search → Qwen3.5 摘要；image_search → 逐图 VLM 打分 + 阈值过滤
  │     ├─ Memory     已在 0 步做了
  │     └─ Feedback   仅在生成后用
  3. Content-level Planning
  │     ├─ 有参考图（edit/ST2E）  → 走 Path A：intent 分类 + 短动作模板
  │     └─ 纯 T2I                  → 走 Path B：长 LLM 段落组装
  3b. Ideogram Magic Prompt（仅 T2I 且 API key 配齐时）把 prompt 改写成 Ideogram JSON caption
  4. Render + Feedback loop（最多 N 轮）
  │     workflow 由 scenario + available images 决定（见 _route_by_scenario）
  │     每轮：ComfyUI render → VLM checklist eval → 全 PASS 则停，否则改 prompt 重渲染
  5. Generation-level Planning            单图快路径，多图分配是占位接口
```

**Scenario → workflow 路由**（`core.py::_route_by_scenario`）：

| Scenario | workflow | source image | extras |
|---|---|---|---|
| `TEXT_TO_IMAGE` | `ideogram4_t2i.json`（缺失则降级到 single edit + 占位图） | — | — |
| `EDIT_WITH_USER_IMAGE` | `multi` 若有 attribute 参考图，否则 `single` | 用户上传图 | 搜索到的 attribute 图（≤2） |
| `SMART_TEXT_TO_EDIT` | `multi` 若 subject+attribute 都齐，否则 `single` | subject 图 | attribute 图（≤2） |

## 5. VLM 后端切换

两个后端在 `_BaseQwenClient` 下共享同一套 `chat / chat_json / chat_sync / chat_messages / chat_messages_sync / enabled` 接口；planner 和 grounding 完全 backend-agnostic。

| 后端 | 模型 | 何时用 |
|---|---|---|
| `llamacpp`（默认） | Qwen3.6-27B-Q3_K_S.gguf + mmproj-BF16 | 质量优先；需要独立 llama-server 进程 |
| `transformers` | Qwen3.5-4B BF16（in-process via ComfyUI Qwen35Native） | 显存紧 / 不想再起一个进程 |

切换方式（运行时）：
- Streamlit 侧边栏的单选按钮
- 环境变量 `VLM_BACKEND=llamacpp|transformers`（启动时读）
- 代码里 `make_qwen_client("transformers", comfyui=...)`

## 6. 开发工作流

```bash
# 一键拉起整套服务（推荐）
./run_webui.sh
#   会按需启动 ComfyUI + llama-server，再前台跑 streamlit_app.py
#   常用 flag：--no-llamacpp / --no-comfyui / --keep-comfyui / --keep-llamacpp

# 单跑 CLI（依赖外部 ComfyUI + 可选 llama-server 已起）
python main.py --prompt "Draw a parking lot with 5 red cars, 3 blue cars, and 2 black cars." -v

# 多图搜索-编辑 demo
python -m examples.demo

# e2e 测试（需 ComfyUI 在线）
pytest tests/test_e2e_via_comfyui.py -v

# 单独验证某个 VLM 后端是否能跑通
python -c "from agent.qwen_client import make_qwen_client; c = make_qwen_client('llamacpp'); print(c.chat('you are echo', 'ping'))"
```

日志：
- `logs/comfyui.log` `logs/llama-server.log` —— 由 `run_webui.sh` 写入
- agent 进程日志直接打到 stderr，`-v` 开 DEBUG
- 每次运行的完整轨迹（trajectory）写到 `outputs/last_trajectory.json`

## 7. 代码风格约定

- Python 3.10+，类型注解齐全；dataclass 用 `from __future__ import annotations`
- **不写注释，除非解释「为什么」**（隐藏约束、反直觉的 workaround、某个 bug 的来由）。不解释「做什么」——名字应当自解释。不要写"# 这里改成 X 是因为之前的 Y"这类会腐烂的注释
- 错误处理只在边界做（HTTP、文件 IO、用户输入）。内部信任
- 不写未实现/半成品；不为假想未来设计抽象
- 改完跑一次 webui 端到端再报完成；type-check 通过 ≠ 功能对

## 8. 常见坑（必读）

1. **VRAM 仲裁顺序错就 OOM。** 必须先 `/aris/free_soft` 再 `/to_cuda` 或 `/offload/unpark`。`_vlm_session()` 已经处理，但你自己加新的 VLM 调用点时不要绕过它。
2. **DuckDuckGo 在国内被墙。** `.env.example` 默认 `WEB_SEARCH_DISABLE_DDG=1`：图像搜索直接走 Bing，网页文本搜索返回 `[]`。在海外跑记得取消这个设置。
3. **系统 mihomo/clash `:7890` 代理会让 ddgs 与 httpx 都 TLS 握手失败。** `agent/web_search.py` 和 `agent/grounding.py::_download_image` 默认在每次调用前后清空代理变量；要改回去通过 `WEB_SEARCH_PROXY` 显式指定，而不是直接 export。
4. **多图视觉打分必须一次一张。** 27B 视觉编码器在 LLM 也驻留时，batch=5 的 `clip_image_batch_encode` 会 OOM 崩 llama-server。所以 `_rerank` 是 per-image 串行 VLM 调用，别图省事改成 batch。
5. **用户上传图必须先 VLM 描述再喂给 Information Planner。** planner 调用点是纯文本 LLM，看不到像素；`InformationPlanner._describe_user_images()` 就是干这个的。新增「需要视觉的文本侧规划」时照此模式。
6. **rerank 低于阈值就整组丢弃，让路由自然降级。** 别在 grounding 里强行兜底——`core.py::_route_by_scenario` 会优雅退化到单图编辑或 Ideogram4 T2I。
7. **Path A（参考图路径）的 prompt 要短。** 视觉参考已经在 image 2 里了，再用长文本描述会让 sampler 收到冲突信号；`INTENT_ACTION_TEMPLATES` 是 ~20 token 的短动作模板，保持这个风格。
8. **删除 `qwen_image_t2i.json` 是有意的。** 纯 T2I 改走 Ideogram4（更会画字 + 更真实），老的 Qwen T2I fallback 别加回来。

## 9. 当你想改 X 时，先看这里

| 想改什么 | 先读哪个文件 |
|---|---|
| 调整流水线顺序 / 加新阶段 | `agent/core.py::QwenImageAgent.run` |
| 加一种新的 scenario 或路由规则 | `agent/core.py::classify_scenario` + `_route_by_scenario` |
| 改 Information Planner 的「何时搜索」框架 | `agent/planner.py::INFO_PLANNING_SYSTEM`（一个很长的 system prompt） |
| 改 feedback checklist / eval 风格 | `agent/grounding.py::CHECKLIST_SYSTEM` + `EVAL_SYSTEM` |
| 加新的 VLM 后端（比如 vLLM） | `agent/qwen_client.py`：继承 `_BaseQwenClient`，实现 `_vlm_session` + `_post_chat`，再到 `_BACKEND_ALIASES` 注册 |
| 改 ComfyUI 通信 / 加 HTTP 路由 | `agent/comfyui_client.py` + `comfyui_nodes/qwen35_native/__init__.py` |
| 改图像搜索 rerank 阈值 | `config.py::image_rerank_min_score` 或 env `IMAGE_RERANK_MIN_SCORE` |
| 加新 workflow 模板 | 放进 `workflows/`，用 `__TOKEN__` 占位，在 `config.py` 注册路径，在 `_route_by_scenario` 引用 |

## 10. 论文 ↔ 仓库对照

| 论文（Zhang et al., 2026） | 本仓库 |
|---|---|
| MLLM = GPT-5.5-0424（云端） | 本地 Qwen3.6-27B (llama.cpp) 或 Qwen3.5-4B (transformers)，运行时可切 |
| Google Search API + Jina | DuckDuckGo + Bing 兜底，零 API key |
| Qwen-Image-2.0 主干 | Qwen-Image-Edit 2511 FP8 + Lightning 4-step LoRA（编辑）；Ideogram4（纯 T2I） |
| 多模态记忆检索器 | 纯文本 JSON 存储（user-profile 自动抽取已于 2026-07-14 移除） |
| 训练得到的组件 | 无 —— 纯提示词/工具编排 |
| Generation-level Planning 多图分配 | 接口占位，单图快路径；多图尚未实现 |

## 11. 提交前自检

- [ ] 改动不绕过 `_vlm_session()`（VRAM 仲裁不能漏）
- [ ] 不重新引入被有意删掉的东西（`qwen_image_t2i.json`、profile 抽取）
- [ ] 改了 prompt 模板的话，至少在 webui 上跑一遍三个 scenario 各一次
- [ ] 不留 print() 调试；日志走 `logging`
- [ ] 新文件放对位置（编排层进 `agent/`，自定义节点进 `comfyui_nodes/`，模板进 `workflows/`）
