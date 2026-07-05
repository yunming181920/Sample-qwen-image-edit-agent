"""Drive QwenImageAgent end-to-end with a user-supplied image, and verify
that LLM <-> diffusion VRAM offload actually happens across phases.

Prompt:   "让他穿上集英社优衣库联名五条悟短袖"
Image:    latest real image under /home/user/github/ComfyUI/input
          (skipping ComfyUI's auto-generated placeholder_1024.png)

What this records:
  - Per-phase timing (info_plan / reason / search / content_plan / render rounds)
  - VRAM samples (free + used) every 2s
  - Qwen3.5 device transitions (cpu<->cuda) sampled every 1s
  - Every _OffloadSession entry/exit (the agent's explicit offload points)
  - Final prompt, final image path, feedback-round count

Run:
    /home/user/miniconda3/envs/comfyui/bin/python tests/run_agent_gojo.py
"""

from __future__ import annotations

import asyncio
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
import agent.qwen_client as _qwen_client_mod  # noqa: E402

PROMPT = "让他穿上集英社优衣库联名五条悟短袖"
INPUT_IMAGE = "/home/user/github/ComfyUI/input/turn0_1783190846.png"
COMFYUI = "http://127.0.0.1:8188"


# --- samplers -------------------------------------------------------------

_vram_samples: list[tuple[float, int, int]] = []   # (t, free_b, used_b)
_state_samples: list[tuple[float, str]] = []       # (t, device)
_offload_events: list[tuple[float, str, str]] = []  # (t, phase, kind)
_stop = threading.Event()


def _http_get(url: str, timeout: float = 5.0):
    try:
        return httpx.get(url, timeout=timeout).json()
    except Exception:
        return None


def _state() -> str | None:
    r = _http_get(f"{COMFYUI}/qwen35_native/state")
    if isinstance(r, dict):
        return r.get("device") if r.get("loaded") else "unloaded"
    return None


def _sampler() -> None:
    last_dev: str | None = None
    while not _stop.is_set():
        r = _http_get(f"{COMFYUI}/system_stats")
        if r:
            d = r["devices"][0]
            _vram_samples.append((time.time(), d["vram_free"], d["vram_total"] - d["vram_free"]))
        dev = _state()
        if dev is not None:
            _state_samples.append((time.time(), dev))
            if dev != last_dev and last_dev is not None:
                _offload_events.append((time.time(), "qwen_state", f"{last_dev}->{dev}"))
            last_dev = dev
        time.sleep(1.0)


# --- patch _OffloadSession to log explicit enter/exit ----------------------

_OrigOffloadSession = _qwen_client_mod._OffloadSession


class _InstrumentedOffloadSession(_OrigOffloadSession):
    def __enter__(self):
        _offload_events.append((time.time(), "llm_session", "enter"))
        return super().__enter__()

    def __exit__(self, *exc):
        _offload_events.append((time.time(), "llm_session", "exit"))
        return super().__exit__(*exc)


_qwen_client_mod._OffloadSession = _InstrumentedOffloadSession


# --- main -----------------------------------------------------------------

async def main() -> int:
    print("=" * 70)
    print(f"Prompt: {PROMPT!r}")
    print(f"Image:  {INPUT_IMAGE}")
    print("=" * 70)
    print(f"Initial qwen state: {_state()}")

    t_start = time.time()
    th = threading.Thread(target=_sampler, daemon=True)
    th.start()

    agent = QwenImageAgent()
    user_ctx = UserContext(
        prompt=PROMPT,
        reference_images=[INPUT_IMAGE],
        user_id="cli_user",
        seed=None,
        steps=4,
        cfg=1.0,
    )

    phase_times: dict[str, list[float]] = {}

    # Sync wrapper for sync methods (info_plan / grounding / content_plan /
    # feedback_eval). Wrapping these as async coroutines leaks — the caller
    # in agent/core.py doesn't await them.
    def _wrap_sync(name, fn):
        def wrapper(*a, **k):
            t0 = time.time()
            try:
                return fn(*a, **k)
            finally:
                phase_times.setdefault(name, []).append(time.time() - t0)
        return wrapper

    agent.info_planner.plan = _wrap_sync("info_plan", agent.info_planner.plan)
    agent.reason_g.ground = _wrap_sync("ground.reason", agent.reason_g.ground)
    agent.search_g.ground = _wrap_sync("ground.search", agent.search_g.ground)
    agent.content_planner.assemble = _wrap_sync(
        "content_plan",
        agent.content_planner.assemble.__func__.__get__(agent.content_planner),
    )
    agent.feedback_g.evaluate = _wrap_sync(
        "feedback.eval",
        agent.feedback_g.evaluate.__func__.__get__(agent.feedback_g),
    )

    # Diffusion render is async — time each call. core.run() invokes it once
    # per feedback round, so we accumulate per-call timings.
    orig_render = agent.comfyui.render
    render_idx = {"n": 0}

    async def render_wrapped(*a, **k):
        render_idx["n"] += 1
        n = render_idx["n"]
        t0 = time.time()
        try:
            return await orig_render(*a, **k)
        finally:
            phase_times.setdefault(f"render_r{n}", []).append(time.time() - t0)

    agent.comfyui.render = render_wrapped

    print(f"\n[init] done at +{time.time()-t_start:.1f}s")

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

    print()
    print("=" * 70)
    print("RESULT")
    print("=" * 70)
    if not ok:
        return 1

    print(f"Final prompt:   {result.final_prompt[:200]!r}")
    print(f"Final image:    {result.final_image_path}")
    print(f"Feedback rounds: {len(result.feedback_history)}")
    for fb in result.feedback_history:
        print(f"  - {fb[:200]}")

    print()
    print("--- Phase timing ---")
    for k, v in phase_times.items():
        total = sum(v)
        n = len(v)
        suffix = f"  (x{n}, total {total:.2f}s)" if n > 1 else ""
        print(f"  {k:<20s} {v[-1]:>7.2f}s{suffix}")

    print()
    print("--- Offload events (explicit + state transitions) ---")
    # Dedup near-simultaneous events (within 0.5s).
    last_t = 0.0
    for t, phase, kind in _offload_events:
        if t - last_t < 0.3 and phase == "qwen_state":
            continue
        last_t = t
        print(f"  +{t-t_start:6.1f}s  [{phase:<12s}] {kind}")

    print()
    print("--- VRAM ---")
    if _vram_samples:
        used = [u for _, _, u in _vram_samples]
        print(f"  peak used:    {max(used)/1e9:>5.2f} GB")
        print(f"  median used:  {statistics.median(used)/1e9:>5.2f} GB")
        print(f"  end used:     {used[-1]/1e9:>5.2f} GB")
        total = _vram_samples[-1][1] + _vram_samples[-1][2]
        print(f"  GPU total:    {total/1e9:>5.2f} GB")

    # Verify the offload pattern: every explicit LLM session enter must be
    # paired with an exit, and total wall must include time on both sides.
    llm_enters = [e for e in _offload_events if e[1] == "llm_session" and e[2] == "enter"]
    llm_exits = [e for e in _offload_events if e[1] == "llm_session" and e[2] == "exit"]
    print()
    print(f"  llm_session enters: {len(llm_enters)}")
    print(f"  llm_session exits:  {len(llm_exits)}")
    if len(llm_enters) != len(llm_exits):
        print("  WARN: unbalanced enter/exit — agent crashed mid-session?")

    cuda_to_cpu = sum(1 for e in _offload_events if e[2] == "cuda->cpu")
    cpu_to_cuda = sum(1 for e in _offload_events if e[2] == "cpu->cuda")
    print(f"  cuda->cpu transitions: {cuda_to_cpu}")
    print(f"  cpu->cuda transitions: {cpu_to_cuda}")

    print(f"\n  total wall:   {time.time()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
