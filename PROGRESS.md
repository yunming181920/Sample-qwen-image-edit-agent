# PROGRESS.md — 当前进展与待办

> 快照日期：2026-07-14 ｜ 当前分支：`llamaserver` ｜ 最近的稳定基线：`3ab17bd` (VLM backend runtime-switchable)
>
> 这份文件追踪「现在到下一步」的状态；过往历史看 `git log`，架构和约定看 `AGENTS.md`。

## 1. 一句话现状

三个 scenario（`TEXT_TO_IMAGE` / `EDIT_WITH_USER_IMAGE` / `SMART_TEXT_TO_EDIT`）端到端可用，VLM 后端可在 llama.cpp Qwen3.6-27B 与 transformers Qwen3.5-4B 之间运行时切换。`llamaserver` 分支上有一批未提交的改动：新增 Ideogram4 纯 T2I 路径、移除老的 Qwen T2I fallback、移除 user-profile 自动抽取、图像搜索改为按问题逐图打分。

## 2. 已完工（已提交 + 跑通）

- 论文复现骨架：Information / Content / Generation-level Planning + Reason / Search / Memory / Feedback Grounding
- Scenario-aware 路由：根据用户图与 image_search 问题确定性分类，自动选 workflow 与图像槽位
- 双 VLM 后端统一接口（`_BaseQwenClient`），Streamlit 侧边栏运行时切换
- VRAM 仲裁：`/aris/free_soft` + backend-specific park/unpark；round-trip ≈ 6s
- ComfyUI 自定义节点 `Qwen35Native`：in-process transformers 加载 + 真实 PyTorch offload
- 网页搜索：DuckDuckGo + Bing 兜底，零 API key；CN 网络下默认禁用 DDG
- 图像搜索：Bing 抓取 → 逐图 VLM 打分 → 阈值过滤 → 角色路由（subject / attribute）
- 多轮对话：Streamlit UI，`__MESSAGES_JSON__` 透传给 Qwen3.5
- 反馈回路：VLM checklist eval，fail → ContentPlanner 改写 → 重新渲染
- `run_webui.sh` 一键拉起 ComfyUI + llama-server + Streamlit
- 论文 PDF + 文本版入库（`2606.26907` / `2606.26907.txt`）
- **4 条工作流的测试样例**（`tests/cases.py` + `test_routing.py` + `test_pipeline_decisions.py`）：覆盖「双图搜索多图编辑 / 用户图+属性搜索多图编辑 / 用户图+简单属性单图编辑 / 纯 T2I」；17 个 pytest 用例全绿，跑完 ~1.7s，不依赖真实 ComfyUI/LLM/网络
- `pytest.ini` 屏蔽 ROS2 系统插件的 INTERNALERROR，直接 `pytest` 就能跑

## 3. 进行中（未提交，需验证后再 commit）

`git status` 当前显示的改动：

| 文件 | 改动性质 | 风险点 |
|---|---|---|
| `agent/core.py` | 新增 `maybe_enhance_prompt_with_magic_prompt`；`_route_by_scenario` 加 Ideogram4 分支 | Ideogram Magic Prompt 失败时的降级路径要测 |
| `agent/grounding.py` | image_search 改为 per-question 逐图 rerank；加 `IMAGE_RERANK_MIN_SCORE` 质量门 | 阈值默认 6 是否合理需要更多样本验证 |
| `agent/planner.py` | 新增 `_describe_user_images`（VLM 描述用户图）+ Path A 短动作模板 | 描述失败时是否优雅退化到纯文本规划 |
| `agent/state.py` | 删 `image_role` 之外的字段微调 | — |
| `agent/memory_store.py` | 删除 user-profile 自动抽取逻辑 | 老 profile.json 残留是否需要清理 |
| `config.py` | 加 `workflow_ideogram4_path`、`ideogram_*` 字段；默认 `vlm_backend=llamacpp` | — |
| `streamlit_app.py` | 侧边栏加 VLM 后端单选 | — |
| `workflows/qwen_image_edit.json` `_multi.json` | token 微调 | 渲染是否还匹配新 prompt 形态 |
| `workflows/qwen_image_t2i.json` | **删除** | 别无意复活 |
| `workflows/ideogram4_t2i.json` | 新增 | 依赖本地 ideogram4 repo + API key |
| `agent/ideogram_client.py` | 新文件：Magic Prompt 客户端，importlib 绕过 ideogram4 重依赖 | repo 路径错时降级行为 |
| `run_webui.sh` | 加 llama-server 自动拉起逻辑 | — |

**建议下一步**：跑一次 `./run_webui.sh --no-llamacpp`（纯 transformers 后端）+ 一次默认 llamacpp，把三个 scenario 各过一遍，确认上述改动后产物还正常，再统一拆 commit。

## 4. 下一步候选（按价值 / 工作量排序）

1. **IA-Bench / WISE-Verified 复现评测**（高价值）
   论文给出 17 任务 730 实例 1801 binary checklist。先打通 IA-Bench 的 plan/reason/search/memory 四类，跑出本仓库的 baseline 数字。需要：找到 IA-Bench 公开 release（论文里搜 release 信息），写 `eval/ia_bench_runner.py` 调 `QwenImageAgent.run` + checklist eval。
2. **Generation-level Planning 落地**（论文里是核心卖点之一）
   目前 `GenerationPlanner.plan` 走单图快路径。要做多图分配（parallel / sequential / hybrid），需要：扩 `state.AgentState` 多图上下文；改 `core.run` 在反馈回路外再加一层多图调度；workflow 层加多 prompt_id 等待。
3. **Bing 网页文本搜索兜底**
   现在 CN 网络下 `WEB_SEARCH_DISABLE_DDG=1` 时网页搜索直接返回 `[]`。Bing 网页抓取不难加，能让「新闻 / 数据可视化」类提示词在国内也能跑通。
4. **持久化偏好通道（替代被删的 profile 抽取）**
   论文用 multimodal memory retriever，本仓库降级到纯文本历史。若需要"用户口味"记忆，做显式 `/preference` 命令而不是自动抽取（自动抽取污染 prompt 的教训见 `agent/grounding.py` 顶部 NOTE）。
5. **多图视觉 batch 重试**
   `_rerank` 是 per-image 串行，~10s/张 × N 张。若显存允许（≥24GB），可以探测 batch size 上限并切回 batched scoring。
6. **trajectory 可视化**
   `outputs/last_trajectory.json` 已经存了所有 step。加一个 Streamlit tab 展示单次运行的完整轨迹（user prompt → questions → grounded context → render rounds → checklist），方便 debug 与论文图。

## 5. 已知问题

- **16GB 显卡硬约束**：扩散模型 + 任一 VLM 不能同时 GPU 在线。每次 VLM 调用 ~6s round-trip 是地板。换 ≥24GB 卡可以拆掉这个约束。
- **DDG 在 CN 不可达**：默认 `WEB_SEARCH_DISABLE_DDG=1`，网页搜索废一半（见上 #3）。
- **llama-server 必须是带 `/offload` 路由的 fork**：上游 llama.cpp 没有这两个 C API。fork 在 `LLAMACPP_HOME` 指向的目录里，别用上游 binary 替换。
- **Ideogram4 路径依赖外部 repo + API key**：缺任一就静默降级到纯 planner prompt，不会报错但质量打折。
- **VRAM 仲裁对 ComfyUI 版本敏感**：`/aris/free_soft` 来自 `--async-offload` 特性，老版本 ComfyUI 没这个路由。

## 6. 最近的提交（参考用）

```
3ab17bd  Make VLM backend runtime-switchable: llama.cpp Qwen3.6-27B ↔ transformers Qwen3.5-4B
5c838a8  Add Qwen-Image-Agent reference paper text version
74690c2  Add Qwen-Image-Agent reference paper PDF
611e4be  VLM-describe user images before information planning
63f1f7c  Add run_webui.sh launcher with auto ComfyUI startup
d8bd607  Update README for in-process Qwen35Native + 4B BF16 architecture
7acd501  Pass reference images to feedback evaluator
b5a5e86  Replace llama-server subprocess with in-process Qwen35Native node
2d1ad9a  Move llama-server lifecycle from ComfyUI to agent process
35f1fc9  Add Streamlit multi-turn chat UI; extend Qwen3.5 backend with messages list
c866b53  Refactor agent into explicit scenario-based architecture
```

## 7. 更新这份文件的规则

- 完成一个里程碑 → 从「进行中」移到「已完工」
- 新发现的设计坑 → 加到 AGENTS.md「常见坑」，这里只放当前状态
- 「下一步候选」按价值排序，做完一项划掉
- 别把这里当日志用——`git log` 是事实来源；这里只看「接下来要做什么」
