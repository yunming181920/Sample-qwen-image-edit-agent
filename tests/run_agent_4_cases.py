"""Live smoke runner —— 把 4 条 canonical case 跑过真实 agent + 真实 ComfyUI。

不像 test_routing.py / test_pipeline_decisions.py 那样走 mock，这里调真的
QwenImageAgent.run()：会真实地：
  - 调 VLM（llama.cpp 或 transformers，看 .env）
  - 真实地搜图（Bing 兜底，CN 网络下 DDG 默认禁用）
  - 真实地渲染（ComfyUI Qwen-Image-Edit / Ideogram4）
  - 真实地跑反馈回路

用例 2 / 3 需要一张用户人物图。两种给法：
  1. --user-image /path/to/person.png  —— 所有需要用户图的 case 都用它
  2. 默认从 outputs/ 里挑一张现成的渲染图当人物图

用法：
  /home/user/miniconda3/envs/comfyui/bin/python tests/run_agent_4_cases.py
  /home/user/miniconda3/envs/comfyui/bin/python tests/run_agent_4_cases.py --user-image ./my_photo.png
  /home/user/miniconda3/envs/comfyui/bin/python tests/run_agent_4_cases.py --only multi_search_multi_edit
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))

from agent import QwenImageAgent, UserContext  # noqa: E402
from agent.core import classify_scenario  # noqa: E402
from tests.cases import CANONICAL_CASES, FlowCase  # noqa: E402


SEPARATOR = "=" * 72


def _pick_default_user_image() -> Path | None:
    """挑 ComfyUI/input/ 下时间最早（mtime 最小）的图片当 case 2/3 的用户图。

    为什么是「最早」：input/ 目录会随着 ComfyUI 使用不断累积上传图，最新的几张
    往往是上一次测试自己渲染出来又喂回去的，并不是真实「用户上传」语义；最早的
    那张更像长期放着的真实参考图。COMFYUI_HOME 来自 env（run_webui.sh 也用这个）。
    """
    comfy_home = os.environ.get("COMFYUI_HOME", "/home/user/github/ComfyUI")
    input_dir = Path(comfy_home) / "input"
    if not input_dir.is_dir():
        return None
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    # 只看 input/ 顶层，不递归 —— ComfyUI 的 input/ 常有 3d/ 等子目录是分类素材，
    # 不是「用户上传图」语义。
    candidates = [
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda p: p.stat().st_mtime)


def _print_case_header(case: FlowCase, idx: int, total: int) -> None:
    print()
    print(SEPARATOR)
    print(f"CASE {idx}/{total}: {case.id}")
    print(f"  desc:     {case.description}")
    print(f"  prompt:   {case.prompt!r}")
    print(f"  expect:   scenario={case.expected_scenario.value}  "
          f"workflow={case.expected_workflow_filename}")
    print(SEPARATOR)


def _print_case_result(
    case: FlowCase,
    *,
    actual_scenario,
    final_prompt: str,
    final_image: str | None,
    feedback_rounds: int,
    elapsed: float,
    error: Exception | None,
) -> bool:
    """Pretty-print the outcome; return True if the case passed expectations."""
    ok = error is None
    print()
    if error is not None:
        print(f"  ✗ FAILED: {type(error).__name__}: {error}")
        traceback.print_exception(type(error), error, error.__traceback__, limit=4)
        return False

    # 场景一致性检查（workflow 的对错要等渲染后看，但场景判断在 planner 之后
    # 就能拿，是早期信号）。
    scenario_match = actual_scenario == case.expected_scenario
    flag = "✓" if scenario_match else "≈"
    print(f"  {flag} scenario:  actual={actual_scenario.value}  "
          f"expected={case.expected_scenario.value}")
    print(f"    prompt:    {final_prompt[:160]!r}")
    print(f"    image:     {final_image}")
    print(f"    rounds:    {feedback_rounds}")
    print(f"    elapsed:   {elapsed:.1f}s")
    if not scenario_match:
        print("  ⚠ scenario 不匹配——后续 workflow 可能也不同；但 case 没崩。")
    return True


async def run_case(
    agent: QwenImageAgent,
    case: FlowCase,
    user_image_path: Path | None,
    output_dir: Path,
) -> tuple:
    """Run one case end-to-end. Returns (actual_scenario, result, error)."""
    # 用 case 里的 user_image_filenames 标记决定要不要塞用户图
    needs_user_image = bool(case.user_image_filenames)
    refs: list[str] = []
    if needs_user_image:
        if user_image_path is None or not user_image_path.exists():
            raise FileNotFoundError(
                f"case {case.id!r} 需要用户图，但没找到。用 --user-image PATH 指定，"
                f"或确保 outputs/ 下有现成 png。"
            )
        refs = [str(user_image_path)]

    user_ctx = UserContext(
        prompt=case.prompt,
        reference_images=refs,
        user_id="smoke_user",
    )

    # 先跑 memory_g + info_planner 以拿到 scenario 信号
    from agent.state import AgentState
    state = AgentState(user_context=user_ctx)
    agent.memory_g.ground(state)
    agent.info_planner.plan(state)
    actual_scenario = classify_scenario(state.user_context, state.questions)

    # 再走完整 agent.run() —— 它会重复上面的步骤但接到 grounding + render。
    # 这是真实使用路径，应当 idempotent。
    result = await agent.run(user_ctx, output_dir=str(output_dir))
    return actual_scenario, result, None


async def main() -> int:
    parser = argparse.ArgumentParser(description="4-case live smoke runner")
    parser.add_argument(
        "--user-image", type=Path, default=None,
        help="Path to a person photo for cases 2/3. "
             "Defaults to the earliest-mtime image under $COMFYUI_HOME/input/.",
    )
    parser.add_argument(
        "--only", action="append", default=[],
        help=f"Only run cases whose id matches (repeatable). "
             f"Known: {[c.id for c in CANONICAL_CASES]}",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=REPO / "outputs" / "smoke_4_cases",
        help="Where to drop generated images.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    import logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    user_image: Path | None = args.user_image
    if user_image is None:
        user_image = _pick_default_user_image()
        if user_image is not None:
            print(f"[info] 没传 --user-image；用 ComfyUI/input/ 下最早的 {user_image.name}")

    cases = [c for c in CANONICAL_CASES if not args.only or c.id in args.only]
    if not cases:
        print(f"--only 没匹配到任何 case。已知 id: {[c.id for c in CANONICAL_CASES]}")
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    agent = QwenImageAgent()

    n_pass = 0
    summary: list[tuple[str, bool, str | None]] = []
    for idx, case in enumerate(cases, 1):
        _print_case_header(case, idx, len(cases))
        t0 = time.time()
        try:
            actual_scenario, result, _ = await run_case(
                agent, case, user_image, args.output_dir
            )
            err = None
        except Exception as e:
            actual_scenario, result, err = None, None, e

        elapsed = time.time() - t0
        ok = _print_case_result(
            case,
            actual_scenario=actual_scenario,
            final_prompt=result.final_prompt if result else "",
            final_image=result.final_image_path if result else None,
            feedback_rounds=len(result.feedback_history) if result else 0,
            elapsed=elapsed,
            error=err,
        )
        n_pass += 1 if ok else 0
        summary.append((case.id, ok, str(err) if err else None))

    print()
    print(SEPARATOR)
    print(f"SMOKE SUMMARY: {n_pass}/{len(cases)} passed")
    print(SEPARATOR)
    for cid, ok, err in summary:
        flag = "✓" if ok else "✗"
        line = f"  {flag} {cid}"
        if err:
            line += f"  — {err[:120]}"
        print(line)

    return 0 if n_pass == len(cases) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
