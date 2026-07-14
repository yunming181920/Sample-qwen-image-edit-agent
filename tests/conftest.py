"""pytest fixtures + fakes for the 4 canonical workflow tests.

设计要点
========
- 测试**不依赖**真实 ComfyUI / llama-server / 网络。所有 LLM 调用由
  FakeQwen 按系统提示词内容路由返回脚本化结果；所有搜索由 FakeSearchBackend
  按问题文本路由返回 case 中预置的 MockImageHit 列表。
- 图像文件用 Pillow 生成 4×4 占位 PNG（routing 判定只看路径是否存在，不看
  内容）。用户上传图放在 tmp_path 根下；搜索下载图放在 tmp_path/search_refs/。
- SearchGrounding._download_candidates 被替换成「按 URL 查 MockImageHit 表 →
  把对应的占位 PNG 复制到 hash 文件名」，这样 _rerank 收到的 local_path 与
  生产代码路径形状完全一致，FakeQwen._lookup_score 据文件名反查分数。
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import pytest

from agent.state import UserContext
from agent.web_search import ImageResult, WebResult
from tests.cases import CANONICAL_CASES, FlowCase, MockImageHit


# ----------------------------------------------------------------------
# Parametrized case fixture — every test runs once per case.
# ----------------------------------------------------------------------

@pytest.fixture(params=CANONICAL_CASES, ids=lambda c: c.id)
def case(request) -> FlowCase:
    return request.param


# ----------------------------------------------------------------------
# Tiny PNG helper — used for both user-image and search-ref files.
# ----------------------------------------------------------------------

def _write_dummy_png(path: Path, color=(128, 64, 200)) -> Path:
    """Write a 4×4 PNG at `path`. Creates parent dirs."""
    from PIL import Image as PILImage
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (4, 4), color).save(path)
    return path


# ----------------------------------------------------------------------
# UserContext builder — materializes the case's user_image_filenames.
# ----------------------------------------------------------------------

def build_user_context(case: FlowCase, tmp_path: Path) -> UserContext:
    refs: List[str] = []
    for fn in case.user_image_filenames:
        p = _write_dummy_png(tmp_path / fn, color=(200, 100, 50))
        refs.append(str(p))
    return UserContext(
        prompt=case.prompt,
        reference_images=refs,
        user_id="test_user",
    )


# ----------------------------------------------------------------------
# FakeQwen — duck-typed _BaseQwenClient.
# ----------------------------------------------------------------------

class FakeQwen:
    """脚本化的 Qwen 客户端：按 system prompt 内容路由返回预设响应。

    实现了 _BaseQwenClient 的全部公开方法（chat / chat_json / chat_sync /
    chat_json_sync / chat_messages / chat_messages_sync / enabled），planner
    和 grounding 完全感知不到这是假的。
    """

    def __init__(self, case: FlowCase):
        self.case = case
        self.enabled = True
        self.calls: List[tuple] = []

    # --- text-only ----------------------------------------------------

    def chat(self, system, user, temperature=0.3, max_tokens=2048, response_format=None):
        self.calls.append(("chat", _sig(system)))
        if "summarize raw search" in system:
            return "fake web summary"
        return "fake chat response"

    def chat_json(self, system, user, temperature=0.2, max_tokens=2048):
        self.calls.append(("chat_json", _sig(system)))
        sig = _sig(system)

        if "Information-level Planner" in system:
            return {
                "questions": [
                    {
                        "question": q.question,
                        "route": q.route.value,
                        "image_role": q.image_role.value,
                        "rationale": "",
                    }
                    for q in self.case.mock_questions
                ]
            }
        if "Extract 1-3 web-search keyword" in system:
            # Echo the question text back as the query — FakeSearchBackend
            # matches on question text to route per-question.
            return {"queries": [user]}
        if "classify the intent" in system:
            # Default to clothes_swap for edit scenarios; tests that need a
            # different intent can override this in their own case.
            return {"intent": "clothes_swap"}
        if "Content-level Planner" in system:
            return {
                "prompt": f"fake assembled generation prompt for: {self.case.prompt}",
                "negative_prompt": "blurry, lowres, watermark",
            }
        return {}

    # --- vision -------------------------------------------------------

    def chat_sync(self, system, prompt, images=(), temperature=None, max_tokens=None):
        self.calls.append(("chat_sync", _sig(system)))
        if "describe what is visible" in system:
            return "A photo of a person."
        return "fake vision response"

    def chat_json_sync(self, system, prompt, images=(), temperature=None, max_tokens=None):
        self.calls.append(("chat_json_sync", _sig(system)))
        if "score ONE candidate image" in system:
            score = self._lookup_score(images[0] if images else None)
            return {"score": score, "reason": "fake rationale"}
        return {}

    # --- multi-turn ---------------------------------------------------

    def chat_messages(self, messages, temperature=0.3, max_tokens=2048):
        return "fake multi-turn"

    def chat_messages_sync(self, messages, images=(), temperature=None, max_tokens=None):
        return "fake multi-turn vision"

    # --- helpers ------------------------------------------------------

    def _lookup_score(self, image_path) -> int:
        """Map a downloaded search-ref file back to its scripted VLM score."""
        if not image_path:
            return 5
        filename = Path(image_path).name
        for _, hits in self.case.mock_image_hits.items():
            for h in hits:
                if h.local_filename == filename:
                    return h.vlm_score
        return 5


def _sig(system: str) -> str:
    """Short signature of a system prompt for call-log readability."""
    return system[:60].replace("\n", " ")


# ----------------------------------------------------------------------
# FakeSearchBackend — replaces WebSearchBackend.
# ----------------------------------------------------------------------

class FakeSearchBackend:
    """按问题文本路由返回 case 中预置的图像候选。"""

    def __init__(self, case: FlowCase):
        self.case = case

    def web(self, query: str) -> List[WebResult]:
        # 4 个 canonical case 都没有 web_search 问题；返回空即可。
        return []

    def images(self, query: str) -> List[ImageResult]:
        # query 由 FakeQwen 在 keyword extraction 步骤回显为问题文本。
        for q_text, hits in self.case.mock_image_hits.items():
            if q_text == query or q_text in query or query in q_text:
                return [
                    ImageResult(title="", url="", image_url=h.url)
                    for h in hits
                ]
        return []


# ----------------------------------------------------------------------
# SearchGrounding._download_candidates patcher — replaces actual HTTP
# downloads with a stash-table lookup + dummy PNG copy.
# ----------------------------------------------------------------------

def make_fake_download_candidates(case: FlowCase, tmp_path: Path):
    """Returns a replacement for SearchGrounding._download_candidates.

    Maps each input URL to the case's MockImageHit, writes a dummy PNG at
    tmp_path/search_refs/<local_filename>, returns {url: that_path}.
    """
    stash_dir = tmp_path / "search_refs"
    stash_dir.mkdir(parents=True, exist_ok=True)

    url_to_hit: dict = {}
    for _, hits in case.mock_image_hits.items():
        for h in hits:
            url_to_hit[h.url] = h

    def fake_download_candidates(_self_sg, urls):
        local_by_url = {}
        for url in urls:
            hit = url_to_hit.get(url)
            if hit is None:
                continue
            dest = stash_dir / hit.local_filename
            if not dest.exists():
                _write_dummy_png(dest, color=(100, 100, 100))
            local_by_url[url] = str(dest)
        return local_by_url

    return fake_download_candidates
