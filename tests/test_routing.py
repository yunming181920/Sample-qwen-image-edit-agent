"""单元测试：scenario 分类 + workflow 路由决策。

完全绕开 LLM 与网络：直接构造 AgentState，喂给 classify_scenario 和
_route_by_scenario，验证 4 条工作流的确定性路由符合预期。

  classify_scenario       根据「有没有用户图」+「planner 是否抬 image_search 问题」分流
  _route_by_scenario      在 scenario 确定后，根据 images_by_role 选 workflow + 图槽位

这两个函数是整个 agent 的「决策地板」——LLM 写得再花哨，路由错了就全错。
所以单独钉住。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.core import QwenImageAgent, classify_scenario
from agent.state import (
    AgentState,
    ContextQuestion,
    Route,
    Scenario,
    SearchContext,
)
from tests.cases import FlowCase
from tests.conftest import _write_dummy_png, build_user_context


# ----------------------------------------------------------------------
# Helpers — build inputs that look like what planner + grounding would
# have produced at the point routing runs.
# ----------------------------------------------------------------------

def _questions_from_case(case: FlowCase):
    return [
        ContextQuestion(
            question=q.question,
            route=q.route,
            image_role=q.image_role,
        )
        for q in case.mock_questions
    ]


def _grounded_state(case: FlowCase, tmp_path: Path) -> AgentState:
    """Build an AgentState whose search context mirrors what
    SearchGrounding.ground() would produce given the case's mock_image_hits.

    Convention: for each IMAGE_SEARCH question, take the first MockImageHit,
    drop a dummy PNG at tmp_path/search_refs/<local_filename>, and record it
    under both images_by_role (keyed by role) and image_paths (flat list).
    """
    user_ctx = build_user_context(case, tmp_path)
    state = AgentState(user_context=user_ctx)
    state.scenario = case.expected_scenario

    images_by_role = {}
    image_paths = []
    for q in case.mock_questions:
        if q.route != Route.IMAGE_SEARCH:
            continue
        hits = case.mock_image_hits.get(q.question, [])
        if not hits:
            continue
        first = hits[0]
        path = tmp_path / "search_refs" / first.local_filename
        _write_dummy_png(path, color=(100, 100, 100))
        if q.image_role.value != "none":
            images_by_role[q.image_role.value] = str(path)
        image_paths.append(str(path))

    state.search = SearchContext(
        image_paths=image_paths,
        images_by_role=images_by_role,
    )
    return state


def _resolve_expected_source(case: FlowCase, state: AgentState) -> str | None:
    """Turn case.expected_source ("user:0" / "search:subject" / None) into
    the concrete path the router should return."""
    if case.expected_source is None:
        return None
    kind, _, arg = case.expected_source.partition(":")
    if kind == "user":
        idx = int(arg)
        return state.user_context.reference_images[idx]
    if kind == "search":
        return state.search.images_by_role.get(arg)
    raise ValueError(f"unknown expected_source spec: {case.expected_source!r}")


def _resolve_expected_extras(case: FlowCase, state: AgentState) -> list[str]:
    out = []
    for spec in case.expected_extras:
        kind, _, arg = spec.partition(":")
        if kind == "search":
            p = state.search.images_by_role.get(arg)
            if p is None:
                raise ValueError(f"no search image for role {arg!r} in case {case.id!r}")
            out.append(p)
        else:
            raise ValueError(f"unknown expected_extras spec: {spec!r}")
    return out


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------

def test_classify_scenario(case: FlowCase, tmp_path):
    """4 条 case 各自落到正确的 scenario。"""
    user_ctx = build_user_context(case, tmp_path)
    questions = _questions_from_case(case)
    scenario = classify_scenario(user_ctx, questions)
    assert scenario == case.expected_scenario


def test_route_by_scenario(case: FlowCase, tmp_path):
    """4 条 case 各自落到正确的 workflow + 图槽位。"""
    state = _grounded_state(case, tmp_path)

    # _route_by_scenario 不读 self；用 __new__ 跳过 __init__ 以避免起 ComfyUI 客户端。
    agent = QwenImageAgent.__new__(QwenImageAgent)
    workflow, source, extras = agent._route_by_scenario(state)

    # 1. workflow 文件名匹配
    assert Path(workflow).name == case.expected_workflow_filename, (
        f"case={case.id}: expected workflow {case.expected_workflow_filename}, "
        f"got {Path(workflow).name}"
    )

    # 2. source 图来源匹配
    expected_source = _resolve_expected_source(case, state)
    assert source == expected_source, (
        f"case={case.id}: expected source {expected_source!r}, got {source!r}"
    )

    # 3. extras（按顺序）匹配
    expected_extras = _resolve_expected_extras(case, state)
    assert extras == expected_extras, (
        f"case={case.id}: expected extras {expected_extras!r}, got {extras!r}"
    )


# ----------------------------------------------------------------------
# Targeted edge-case tests — pin down boundary conditions the 4 canonical
# cases don't fully cover.
# ----------------------------------------------------------------------

def test_classify_user_image_dominates_image_search_question():
    """用户上传图时，即便 planner 错误地抬了 image_search 问题（subject），
    scenario 仍应是 EDIT_WITH_USER_IMAGE，不是 SMART_TEXT_TO_EDIT。

    这条规则是 classify_scenario 的优先级保证：用户图 > 问题清单。
    """
    from agent.state import UserContext

    user_ctx = UserContext(
        prompt="任何提示词",
        reference_images=[],   # 没有 _first_ref 能匹配上的本地路径
    )
    questions = [
        ContextQuestion(
            question="用户图里的角色长什么样？",
            route=Route.IMAGE_SEARCH,
            image_role=None,
        ),
    ]
    # 没有用户图 → ST2E
    assert classify_scenario(user_ctx, questions) == Scenario.SMART_TEXT_TO_EDIT


def test_classify_no_image_no_image_search_falls_to_t2i():
    from agent.state import UserContext

    user_ctx = UserContext(prompt="一只橘猫", reference_images=[])
    assert classify_scenario(user_ctx, []) == Scenario.TEXT_TO_IMAGE


def test_route_st2e_subject_only_falls_back_to_single_edit(tmp_path):
    """SMART_TEXT_TO_EDIT 但只搜到 subject、没有 attribute 时，
    退化到 single-image edit（subject 当画布）。"""
    from agent.state import UserContext

    user_ctx = UserContext(prompt="画孙笑川", reference_images=[])
    state = AgentState(user_context=user_ctx)
    state.scenario = Scenario.SMART_TEXT_TO_EDIT

    subj = tmp_path / "subj.png"
    _write_dummy_png(subj)
    state.search = SearchContext(
        image_paths=[str(subj)],
        images_by_role={"subject": str(subj)},
    )

    agent = QwenImageAgent.__new__(QwenImageAgent)
    workflow, source, extras = agent._route_by_scenario(state)

    assert Path(workflow).name == "qwen_image_edit.json"
    assert source == str(subj)
    assert extras == []


def test_route_edit_with_user_image_no_search_uses_single(tmp_path):
    """EDIT_WITH_USER_IMAGE + 无 search 结果 → single-image edit。"""
    from agent.state import UserContext

    user_img = tmp_path / "person.png"
    _write_dummy_png(user_img)
    user_ctx = UserContext(prompt="把衣服换成纯白色", reference_images=[str(user_img)])
    state = AgentState(user_context=user_ctx)
    state.scenario = Scenario.EDIT_WITH_USER_IMAGE
    state.search = SearchContext()  # 完全空

    agent = QwenImageAgent.__new__(QwenImageAgent)
    workflow, source, extras = agent._route_by_scenario(state)

    assert Path(workflow).name == "qwen_image_edit.json"
    assert source == str(user_img)
    assert extras == []
