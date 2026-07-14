"""管道级测试：InformationPlanner → SearchGrounding → ContentPlanner → 路由。

不跑真实 LLM，也不连真实 ComfyUI/网络。用 FakeQwen + FakeSearchBackend 驱动整条
决策链，验证 4 条工作流从「用户提示词」一路到「最终 workflow + 图槽位」都对。

测试覆盖的接缝：
  - InformationPlanner 能否把 FakeQwen 返回的 questions JSON 正确解析成 ContextQuestion
  - SearchGrounding 能否按问题逐图 rerank，并按 role 写入 images_by_role
  - ContentPlanner 能否根据 scenario + 是否有参考图自动选 Path A/B
  - 最终 _route_by_scenario 能否落到正确的 workflow 文件 + 图槽位
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.core import QwenImageAgent, classify_scenario
from agent.grounding import SearchGrounding
from agent.planner import ContentPlanner, InformationPlanner
from agent.state import Scenario
from config import settings
from tests.cases import FlowCase
from tests.conftest import (
    FakeQwen,
    FakeSearchBackend,
    build_user_context,
    make_fake_download_candidates,
)


def _ensure_workflow_files_exist(tmp_path: Path, monkeypatch):
    """确保 4 个 workflow 路径都指向真实存在的文件。

    `workflows/ideogram4_t2i.json` 目前在仓库里是未提交的新增文件，干净 checkout
    时可能没有；为了测试稳定，统一在 tmp_path 下造一个占位 JSON 并把
    `settings.workflow_ideogram4_path` 重指过去。其他 workflow 文件在生产代码里
    一直存在，沿用原路径即可。
    """
    for attr, fallback_name in (
        ("workflow_path", "qwen_image_edit.json"),
        ("workflow_multi_path", "qwen_image_edit_multi.json"),
        ("workflow_ideogram4_path", "ideogram4_t2i.json"),
    ):
        p = Path(getattr(settings, attr))
        if not p.exists():
            tmp = tmp_path / fallback_name
            tmp.write_text("{}")
            monkeypatch.setattr(settings, attr, str(tmp))


def test_pipeline_routes_correctly(case: FlowCase, tmp_path, monkeypatch):
    """端到端（mock 化）跑 planner + grounding + content + router。

    对每条 case，断言：
      - 抬起的 image_search 问题数量与角色分布正确
      - SearchGrounding 下载并保留的参考图数量与角色正确
      - 最终 scenario + workflow 文件名 + source + extras 与 case 期望一致
    """
    _ensure_workflow_files_exist(tmp_path, monkeypatch)

    # 1. 替换 SearchGrounding 的下载逻辑 —— 不走 HTTP，按 URL 查 case 的 hit 表
    monkeypatch.setattr(
        SearchGrounding,
        "_download_candidates",
        make_fake_download_candidates(case, tmp_path),
    )

    # 2. 构造 fakes + planners
    qwen = FakeQwen(case)
    search_backend = FakeSearchBackend(case)

    info_planner = InformationPlanner(qwen)
    search_g = SearchGrounding(qwen, qwen, backend=search_backend)
    content_planner = ContentPlanner(qwen)

    # 3. 搭初始 state
    user_ctx = build_user_context(case, tmp_path)
    from agent.state import AgentState
    state = AgentState(user_context=user_ctx)

    # 4. Information-level Planning
    info_planner.plan(state)
    img_search_qs = [q for q in state.questions if q.route.value == "image_search"]
    expected_img_qs = [q for q in case.mock_questions if q.route.value == "image_search"]
    assert len(img_search_qs) == len(expected_img_qs), (
        f"case={case.id}: planner 抬了 {len(img_search_qs)} 个 image_search 问题，"
        f"期望 {len(expected_img_qs)}"
    )
    # 角色分布一一对应（按出现顺序）
    actual_roles = [q.image_role.value for q in img_search_qs]
    expected_roles = [q.image_role.value for q in expected_img_qs]
    assert actual_roles == expected_roles, (
        f"case={case.id}: image_search 问题角色分布 {actual_roles} ≠ 期望 {expected_roles}"
    )

    # 5. Scenario 分类
    state.scenario = classify_scenario(state.user_context, state.questions)
    assert state.scenario == case.expected_scenario, (
        f"case={case.id}: classify_scenario 返回 {state.scenario}, 期望 {case.expected_scenario}"
    )

    # 6. SearchGrounding
    search_g.ground(state)

    # 校验 grounding 写入的 images_by_role 与 case 期望的搜索产物一致
    if case.expected_source and case.expected_source.startswith("search:"):
        role = case.expected_source.split(":", 1)[1]
        assert role in state.search.images_by_role, (
            f"case={case.id}: 期望 images_by_role 含 {role!r}，实际 {dict(state.search.images_by_role)}"
        )
    for spec in case.expected_extras:
        if spec.startswith("search:"):
            role = spec.split(":", 1)[1]
            assert role in state.search.images_by_role, (
                f"case={case.id}: 期望 images_by_role 含 {role!r}，实际 {dict(state.search.images_by_role)}"
            )

    # 7. Content-level Planning —— 不强制断言，但要保证不抛
    content_planner.assemble(state)
    assert state.current_prompt, f"case={case.id}: content_planner 未生成 prompt"

    # 8. 路由
    agent = QwenImageAgent.__new__(QwenImageAgent)
    workflow, source, extras = agent._route_by_scenario(state)

    # 8a. workflow 文件名
    assert Path(workflow).name == case.expected_workflow_filename, (
        f"case={case.id}: workflow {Path(workflow).name} ≠ {case.expected_workflow_filename}"
    )

    # 8b. source
    if case.expected_source is None:
        assert source is None, f"case={case.id}: 期望 source=None，实际 {source!r}"
    elif case.expected_source.startswith("user:"):
        idx = int(case.expected_source.split(":", 1)[1])
        expected = state.user_context.reference_images[idx]
        assert source == expected, f"case={case.id}: source {source!r} ≠ {expected!r}"
    elif case.expected_source.startswith("search:"):
        role = case.expected_source.split(":", 1)[1]
        expected = state.search.images_by_role[role]
        assert source == expected, f"case={case.id}: source {source!r} ≠ {expected!r}"

    # 8c. extras —— 顺序与角色都要对上
    assert len(extras) == len(case.expected_extras), (
        f"case={case.id}: extras 数量 {len(extras)} ≠ 期望 {len(case.expected_extras)}"
    )
    for actual, spec in zip(extras, case.expected_extras):
        if spec.startswith("search:"):
            role = spec.split(":", 1)[1]
            assert actual == state.search.images_by_role[role], (
                f"case={case.id}: extras 项 {actual!r} ≠ 期望 role={role} 的 "
                f"{state.search.images_by_role[role]!r}"
            )


# ----------------------------------------------------------------------
# 补强：当 grounding 阶段所有候选都被 VLM 打低分（< IMAGE_RERANK_MIN_SCORE）
# 时，images_by_role 应当为空，路由自然退化。这条直接钉住「质量门」行为。
# ----------------------------------------------------------------------

def test_low_quality_refs_get_dropped_and_route_degrades(tmp_path, monkeypatch):
    """case 1 的所有候选都打 3 分（低于阈值 6）时，images_by_role 应为空，
    scenario ST2E 退化到 ideogram4 / single-edit。"""
    from tests.cases import CANONICAL_CASES, FlowCase, MockImageHit
    from tests.cases import MockQuestion  # local import to keep top clean
    from agent.state import Route, ImageRole
    from agent.grounding import SearchGrounding
    from agent.planner import InformationPlanner
    from agent.core import QwenImageAgent, classify_scenario

    _ensure_workflow_files_exist(tmp_path, monkeypatch)

    # 用 case 1 的形态但全部低分
    low_quality_case = FlowCase(
        id="low_quality_dropped",
        description="所有 image_search 候选都低于阈值 → 整组丢弃",
        prompt="孙笑川穿五条悟短袖",
        user_image_filenames=(),
        mock_questions=[
            MockQuestion("孙笑川长什么样？", Route.IMAGE_SEARCH, ImageRole.SUBJECT),
            MockQuestion("五条悟短袖设计？", Route.IMAGE_SEARCH, ImageRole.ATTRIBUTE),
        ],
        mock_image_hits={
            "孙笑川长什么样？": [MockImageHit("https://x/sun.jpg", "sun.jpg", 3)],
            "五条悟短袖设计？": [MockImageHit("https://x/shirt.jpg", "shirt.jpg", 2)],
        },
        expected_scenario=Scenario.SMART_TEXT_TO_EDIT,
        # 因为所有候选被丢，路由退化到 ideogram4 T2I（无 user 图）
        expected_workflow_filename="ideogram4_t2i.json",
        expected_source=None,
        expected_extras=[],
    )

    monkeypatch.setattr(
        SearchGrounding,
        "_download_candidates",
        make_fake_download_candidates(low_quality_case, tmp_path),
    )

    qwen = FakeQwen(low_quality_case)
    backend = FakeSearchBackend(low_quality_case)
    info_planner = InformationPlanner(qwen)
    search_g = SearchGrounding(qwen, qwen, backend=backend)

    from agent.state import AgentState
    user_ctx = build_user_context(low_quality_case, tmp_path)
    state = AgentState(user_context=user_ctx)

    info_planner.plan(state)
    state.scenario = classify_scenario(state.user_context, state.questions)
    search_g.ground(state)

    # 关键断言：images_by_role 为空（所有候选被质量门丢掉）
    assert state.search.images_by_role == {}, (
        f"低分候选应当被丢，images_by_role 实际 {dict(state.search.images_by_role)}"
    )
    assert state.search.image_paths == [], (
        f"低分候选应当被丢，image_paths 实际 {state.search.image_paths}"
    )

    # 路由自然退化到 ideogram4 T2I（或 single-edit 兜底）
    agent = QwenImageAgent.__new__(QwenImageAgent)
    workflow, source, extras = agent._route_by_scenario(state)
    assert Path(workflow).name in {"ideogram4_t2i.json", "qwen_image_edit.json"}
    assert source is None
    assert extras == []
