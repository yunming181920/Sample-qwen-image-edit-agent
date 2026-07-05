"""Drive QwenImageAgent end-to-end via the same agent.run() path Streamlit uses.

Runs the user's exact prompt "让孙笑川穿上集英社优衣库联名五条悟短袖",
tracks VRAM usage over time, and reports:
  - Total wall time
  - Per-phase breakdown (info_plan / grounding / content_plan / render)
  - Peak VRAM, VRAM at each phase boundary
  - Actual feedback rounds executed
  - Output image path
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import httpx  # noqa: E402

from agent import QwenImageAgent, UserContext  # noqa: E402

PROMPT = "让孙笑川穿上集英社优衣库联名五条悟短袖"
COMFYUI = "http://127.0.0.1:8188"


# --- VRAM sampler --------------------------------------------------------

_samples: list[tuple[float, int, int]] = []  # (t, free_b, used_b)
_stop = threading.Event()


def _sampler() -> None:
    while not _stop.is_set():
        try:
            r = httpx.get(f"{COMFYUI}/system_stats", timeout=5).json()
            d = r["devices"][0]
            free = d["vram_free"]
            total = d["vram_total"]
            _samples.append((time.time(), free, total - free))
        except Exception:
            pass
        time.sleep(2.0)


def qwen_state() -> dict:
    try:
        return httpx.get(f"{COMFYUI}/qwen35_native/state", timeout=5).json()
    except Exception:
        return {}


# --- Phase-timed agent run ----------------------------------------------


async def main() -> int:
    print("=" * 70)
    print(f"Prompt: {PROMPT!r}")
    print("=" * 70)

    # Start VRAM sampler.
    t_start = time.time()
    th = threading.Thread(target=_sampler, daemon=True)
    th.start()

    agent = QwenImageAgent()
    user_ctx = UserContext(
        prompt=PROMPT,
        reference_images=[],
        user_id="cli_user",
        seed=None,
        steps=4,
        cfg=1.0,
    )

    # Hook the agent's planners so we can time each phase.
    phase_times: dict[str, float] = {}
    phase_vram: dict[str, dict] = {}

    def _wrap(name, fn):
        async def wrapper(*a, **k):
            t0 = time.time()
            phase_vram[name + "_start"] = qwen_state()
            try:
                return await fn(*a, **k)
            finally:
                phase_times[name] = time.time() - t0
                phase_vram[name + "_end"] = qwen_state()
        return wrapper

    # Patch the bound methods on the agent instance (in-place).
    agent.info_planner.plan = _wrap("info_plan", agent.info_planner.plan)
    agent.reason_g.ground = _wrap("reason_g", agent.reason_g.ground)
    agent.search_g.ground = _wrap("search_g", agent.search_g.ground)
    agent.content_planner.assemble = _wrap("content_plan", agent.content_planner.assemble.__func__.__get__(agent.content_planner))  # noqa: E501

    print(f"\n[phase] init done at +{time.time()-t_start:.1f}s")
    print(f"  qwen state: {qwen_state()}")

    try:
        result = await agent.run(user_ctx, output_dir=str(REPO / "outputs"))
        ok = True
    except Exception as e:
        import traceback
        print(f"\n!!! Agent failed: {e}")
        traceback.print_exc()
        ok = False
        result = None

    _stop.set()
    th.join(timeout=5)

    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("RESULT")
    print("=" * 70)
    if not ok:
        return 1

    print(f"Final prompt: {result.final_prompt!r}")
    print(f"Final image:  {result.final_image_path}")
    print(f"Feedback rounds: {len(result.feedback_history)}")
    for fb in result.feedback_history:
        print(f"  - {fb}")

    print()
    print("--- Phase timing ---")
    for k, v in phase_times.items():
        print(f"  {k:<25s} {v:>7.2f}s")

    print()
    print("--- VRAM ---")
    if _samples:
        used = [u for _, _, u in _samples]
        print(f"  peak used:    {max(used)/1e9:.2f} GB")
        print(f"  median used:  {statistics.median(used)/1e9:.2f} GB")
        print(f"  end used:     {used[-1]/1e9:.2f} GB")
        print(f"  GPU total:    {_samples[-1][2] + _samples[-1][1]:.0f} B = {_samples[-1][1]/1e9 + _samples[-1][2]/1e9:.2f} GB")
    print(f"  total wall:   {time.time()-t_start:.1f}s")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
