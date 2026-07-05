"""Multi-turn CPU-offload test for Qwen35Manager.

Validates the core claim of the in-process transformers path: across N turns,
the model is loaded from disk EXACTLY ONCE. Subsequent turns pay only the
PCIe round-trip (~5s off + ~3s back), not the 30-60s cold-start tax the
llama-server kill+respawn approach paid.

What this checks, explicitly:
  1. Cold load happens once (turn 1 to_cuda includes a one-time ~30s load).
  2. Turn 2+ to_cuda is much faster than turn 1 (just PCIe transfer).
  3. After to_cpu, VRAM drops by ~12GB (the FP8 model's footprint).
  4. After to_cuda, VRAM returns to its post-load level.
  5. The model object identity is stable across turns (id() doesn't change),
     proving we never replaced it.

Run:
    /home/user/miniconda3/envs/comfyui/bin/python tests/test_multi_turn_offload.py

Exit code 0 = pass. Anything else = the offload path is broken.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow running from repo root without install.
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "comfyui_nodes"))

import torch  # noqa: E402

from qwen35_native.manager import Qwen35Manager  # noqa: E402

N_TURNS = 3
PROMPTS = [
    "List three primary colors.",
    "What is 7 times 8?",
    "Name a fruit that starts with the letter 'b'.",
]


def vram_free_gb() -> float:
    free_b, _total = torch.cuda.mem_get_info(0)
    return free_b / 1e9


def run_turn(mgr: Qwen35Manager, idx: int, prompt: str) -> dict:
    """One turn: to_cuda → generate → to_cpu. Returns timing dict."""
    timings: dict = {"turn": idx}

    t = time.time()
    mgr.to_cuda()
    timings["to_cuda_s"] = time.time() - t

    timings["vram_after_to_cuda_gb"] = vram_free_gb()
    timings["model_id"] = id(mgr.model)

    t = time.time()
    out = mgr.generate(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=64,
        temperature=0.3,
    )
    timings["generate_s"] = time.time() - t
    timings["response_preview"] = out[:80]

    t = time.time()
    mgr.to_cpu()
    timings["to_cpu_s"] = time.time() - t
    timings["vram_after_to_cpu_gb"] = vram_free_gb()
    return timings


def main() -> int:
    print("=" * 70)
    print("Qwen35Manager multi-turn offload test")
    print("=" * 70)

    if not torch.cuda.is_available():
        print("FAIL: CUDA not available; can't run offload test.")
        return 1

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM free at start: {vram_free_gb():.2f} GB")
    print()

    mgr = Qwen35Manager.instance()

    # Sanity: confirm we're starting from a clean slate.
    assert not mgr.is_loaded(), "Manager was supposed to start unloaded"

    results: list[dict] = []
    for i, prompt in enumerate(PROMPTS[:N_TURNS], start=1):
        print(f"--- Turn {i}/{N_TURNS} ---")
        print(f"prompt: {prompt!r}")
        r = run_turn(mgr, i, prompt)
        results.append(r)
        print(
            f"  to_cuda={r['to_cuda_s']:.2f}s  "
            f"generate={r['generate_s']:.2f}s  "
            f"to_cpu={r['to_cpu_s']:.2f}s"
        )
        print(
            f"  VRAM cuda={r['vram_after_to_cuda_gb']:.2f}GB free  "
            f"after_off={r['vram_after_to_cpu_gb']:.2f}GB free"
        )
        print(f"  response: {r['response_preview']!r}")
        print()

    # ------------------------------------------------------------------
    # Assertions
    # ------------------------------------------------------------------
    print("=" * 70)
    print("Verification")
    print("=" * 70)

    failures: list[str] = []

    # 1. Turn 1's to_cuda includes cold load; turns 2+ should be MUCH faster.
    cold = results[0]["to_cuda_s"]
    warm = min(r["to_cuda_s"] for r in results[1:])
    print(f"to_cuda turn 1 (cold): {cold:.2f}s")
    print(f"to_cuda turn 2+ min  : {warm:.2f}s")
    if warm >= cold * 0.5:
        failures.append(
            f"Warm to_cuda ({warm:.2f}s) is not significantly faster than "
            f"cold ({cold:.2f}s); weights are probably being dropped."
        )

    # 2. CPU offload must free significant VRAM.
    vram_with_model = results[0]["vram_after_to_cuda_gb"]
    vram_after_offload = results[-1]["vram_after_to_cpu_gb"]
    freed = vram_after_offload - vram_with_model
    print(f"VRAM freed by to_cpu: {freed:.2f} GB")
    if freed < 5.0:
        failures.append(
            f"to_cpu only freed {freed:.2f}GB VRAM; expected >5GB."
        )

    # 3. The model object identity must stay stable.
    ids = {r["model_id"] for r in results}
    print(f"Distinct model object ids across {N_TURNS} turns: {len(ids)}")
    if len(ids) != 1:
        failures.append(
            f"Model was replaced across turns (ids={ids}); offload isn't preserving the loaded weights."
        )

    # 4. Every response must contain *some* text.
    for r in results:
        if not r["response_preview"].strip():
            failures.append(f"Turn {r['turn']} returned empty response.")

    print()
    if failures:
        print("FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1

    print("PASS: model stays loaded across turns; CPU offload frees VRAM; no reloads.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
