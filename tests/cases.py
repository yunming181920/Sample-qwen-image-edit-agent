"""4 条工作流的标准化测试样例。

每一条样例对应一种用户请求形态 → 期望 agent 走的完整决策路径：

  1. multi_search_multi_edit
     纯文本提示词，含「具名角色」+「品牌联名商品」两个具名视觉实体。
     → InformationPlanner 抬 2 条 image_search 问题（subject + attribute）
     → Scenario.SMART_TEXT_TO_EDIT
     → SearchGrounding 每个问题下载并保留 1 张参考图
     → 走 qwen_image_edit_multi.json，source=subject，extras=[attribute]

  2. user_image_with_attribute_search
     用户上传人物图 + 提示词引用一个品牌联名衣装。
     → InformationPlanner 抬 1 条 image_search 问题（attribute only，subject 已在用户图里）
     → Scenario.EDIT_WITH_USER_IMAGE
     → SearchGrounding 只下载 attribute 参考图
     → 走 qwen_image_edit_multi.json，source=用户图，extras=[attribute]

  3. user_image_single_edit
     用户上传人物图 + 提示词只是简单的颜色/风格属性（不需要外部知识）。
     → InformationPlanner 抬 0 条问题（route=none 即可）
     → Scenario.EDIT_WITH_USER_IMAGE
     → 不触发搜索
     → 走 qwen_image_edit.json，source=用户图，extras=[]

  4. text_only_t2i
     纯环境/风格描写，模型训练数据里充分覆盖的常见视觉概念。
     → InformationPlanner 抬 0 条问题
     → Scenario.TEXT_TO_IMAGE
     → 不触发搜索
     → 走 ideogram4_t2i.json（若仓库中存在），source=None，extras=[]
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from agent.state import ImageRole, Route, Scenario


@dataclass
class MockQuestion:
    """InformationPlanner 应当为这条 case 抬起的问题。"""
    question: str
    route: Route
    image_role: ImageRole = ImageRole.NONE


@dataclass
class MockImageHit:
    """FakeSearchBackend.images() 返回的单条候选。"""
    url: str
    local_filename: str   # 在 tmp_path/search_refs 下要生成的占位文件名
    vlm_score: int        # FakeVLM 给这张图打的分（0-10）


@dataclass
class FlowCase:
    """一条工作流样例：从用户输入到期望的路由决策。"""
    id: str
    description: str
    prompt: str
    # 用户上传图的占位文件名（在 tmp_path 下生成）；空元组表示无用户图
    user_image_filenames: Tuple[str, ...] = ()
    # InformationPlanner 的 LLM 应当返回的问题清单
    mock_questions: List[MockQuestion] = field(default_factory=list)
    # 每个 image_search 问题对应的搜索候选 + VLM 打分
    # key = question 文本（与 mock_questions 中的 question 对应）
    mock_image_hits: dict = field(default_factory=dict)
    # 期望
    expected_scenario: Scenario = Scenario.TEXT_TO_IMAGE
    expected_workflow_filename: str = ""
    # source 图的来源：None / "user:0"（第 0 张用户图）/ "search:subject"
    expected_source: Optional[str] = None
    # extras 图的来源列表，每个元素形如 "search:attribute"
    expected_extras: List[str] = field(default_factory=list)


CANONICAL_CASES: List[FlowCase] = [
    # ------------------------------------------------------------------
    # 1. 纯文本 + 具名角色 + 品牌联名 → 双图搜索 + 多图编辑
    # ------------------------------------------------------------------
    FlowCase(
        id="multi_search_multi_edit",
        description="纯文本含具名角色 + 品牌联名商品 → 双图搜索 + 多图编辑",
        prompt="孙笑川穿集英社优衣库联名五条悟短袖",
        user_image_filenames=(),
        mock_questions=[
            MockQuestion(
                question="孙笑川长什么样子？",
                route=Route.IMAGE_SEARCH,
                image_role=ImageRole.SUBJECT,
            ),
            MockQuestion(
                question="集英社优衣库联名五条悟短袖的设计图？",
                route=Route.IMAGE_SEARCH,
                image_role=ImageRole.ATTRIBUTE,
            ),
        ],
        mock_image_hits={
            "孙笑川长什么样子？": [
                MockImageHit("https://example.com/sun_1.jpg", "sun_1.jpg", 9),
                MockImageHit("https://example.com/sun_2.jpg", "sun_2.jpg", 5),
            ],
            "集英社优衣库联名五条悟短袖的设计图？": [
                MockImageHit("https://example.com/shirt_1.jpg", "shirt_1.jpg", 8),
                MockImageHit("https://example.com/shirt_2.jpg", "shirt_2.jpg", 4),
            ],
        },
        expected_scenario=Scenario.SMART_TEXT_TO_EDIT,
        expected_workflow_filename="qwen_image_edit_multi.json",
        expected_source="search:subject",
        expected_extras=["search:attribute"],
    ),

    # ------------------------------------------------------------------
    # 2. 用户人物图 + 品牌衣装 → 搜索单张衣装 + 多图编辑
    # ------------------------------------------------------------------
    FlowCase(
        id="user_image_with_attribute_search",
        description="用户人物图 + 品牌衣装 → 搜索单张衣装 + 多图编辑",
        prompt="让他穿集英社优衣库联名五条悟短袖",
        user_image_filenames=("person.png",),
        mock_questions=[
            MockQuestion(
                question="集英社优衣库联名五条悟短袖的设计图？",
                route=Route.IMAGE_SEARCH,
                image_role=ImageRole.ATTRIBUTE,
            ),
        ],
        mock_image_hits={
            "集英社优衣库联名五条悟短袖的设计图？": [
                MockImageHit("https://example.com/shirt_1.jpg", "shirt_1.jpg", 8),
                MockImageHit("https://example.com/shirt_2.jpg", "shirt_2.jpg", 3),
            ],
        },
        expected_scenario=Scenario.EDIT_WITH_USER_IMAGE,
        expected_workflow_filename="qwen_image_edit_multi.json",
        expected_source="user:0",
        expected_extras=["search:attribute"],
    ),

    # ------------------------------------------------------------------
    # 3. 用户人物图 + 简单颜色属性 → 单图编辑（不搜索）
    # ------------------------------------------------------------------
    FlowCase(
        id="user_image_single_edit",
        description="用户人物图 + 简单颜色属性 → 单图编辑（无搜索）",
        prompt="把人物衣服换成纯白色",
        user_image_filenames=("person.png",),
        mock_questions=[],   # planner 应判断无缺失上下文
        mock_image_hits={},
        expected_scenario=Scenario.EDIT_WITH_USER_IMAGE,
        expected_workflow_filename="qwen_image_edit.json",
        expected_source="user:0",
        expected_extras=[],
    ),

    # ------------------------------------------------------------------
    # 4. 纯环境/风格描写 → 直接文生图（不搜索）
    # ------------------------------------------------------------------
    FlowCase(
        id="text_only_t2i",
        description="纯环境/风格描写 → 直接文生图（无搜索）",
        prompt="赛博朋克霓虹城市天际线，雨夜，反射，电影感构图",
        user_image_filenames=(),
        mock_questions=[],
        mock_image_hits={},
        expected_scenario=Scenario.TEXT_TO_IMAGE,
        expected_workflow_filename="ideogram4_t2i.json",
        expected_source=None,
        expected_extras=[],
    ),
]


def get_case(case_id: str) -> FlowCase:
    for c in CANONICAL_CASES:
        if c.id == case_id:
            return c
    raise KeyError(f"unknown case id: {case_id!r}")
