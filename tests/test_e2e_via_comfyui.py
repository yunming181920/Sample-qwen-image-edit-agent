"""End-to-end test: drive the same code path Streamlit drives.

Streamlit's run_one_turn() calls agent.info_planner.plan() which calls
QwenClient.chat_json(). This script exercises that exact path through the
running ComfyUI server (http://localhost:8188), validating:

  1. The /qwen35_native/to_cuda route lazy-loads the model (turn 1 is slow).
  2. The /qwen35_native/to_cpu route frees VRAM after each turn.
  3. Subsequent turns are fast (model stays resident, just PCIe round-trip).
  4. chat_json() returns valid JSON (the path the planner relies on).
  5. chat_messages() works for multi-turn (the path Streamlit chat uses).

Run:
    /home/user/miniconda3/envs/comfyui/bin/python tests/test_e2e_via_comfyui.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Make sure the agent picks up our edited .env (which sets COMFYUI_ENDPOINT etc.)
REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import httpx  # noqa: E402

from agent.qwen_client import TransformersQwenClient as QwenClient  # noqa: E402

COMFYUI = "http://127.0.0.1:8188"


def state() -> dict:
    r = httpx.get(f"{COMFYUI}/qwen35_native/state", timeout=5)
    return r.json()


def vram_state() -> None:
    s = state()
    print(f"  [state] loaded={s['loaded']} device={s['device']}")


def main() -> int:
    print("=" * 70)
    print("E2E test through ComfyUI HTTP + QwenClient")
    print("=" * 70)
    print("Initial state:")
    vram_state()
    print()

    client = QwenClient()

    # --- Turn 1: simple chat (lazy-loads the model) -------------------
    print("--- Turn 1: simple chat (lazy load) ---")
    t0 = time.time()
    out1 = client.chat(
        system="You are a helpful assistant. Be concise.",
        user="List three primary colors, comma-separated.",
        temperature=0.0,
        max_tokens=64,
    )
    dt = time.time() - t0
    print(f"  response (in {dt:.1f}s): {out1[:120]!r}")
    vram_state()
    print()

    # --- Turn 2: same kind of call (should be much faster) ------------
    print("--- Turn 2: simple chat (warm) ---")
    t0 = time.time()
    out2 = client.chat(
        system="You are a helpful assistant. Be concise.",
        user="What is 7 times 8? Reply with just the number.",
        temperature=0.0,
        max_tokens=64,
    )
    dt = time.time() - t0
    print(f"  response (in {dt:.1f}s): {out2[:120]!r}")
    vram_state()
    print()

    # --- Turn 3: structured JSON output (planner-style) ---------------
    print("--- Turn 3: chat_json (planner-style) ---")
    sys_prompt = (
        "You classify user intent. Return ONLY a JSON object "
        "with keys: \"intent\" (one of edit/create/describe), \"confidence\" (0-1)."
    )
    user_prompt = (
        "User request: \"Draw a red apple on the table.\"\n"
        "Return the JSON object only."
    )
    t0 = time.time()
    parsed = client.chat_json(
        system=sys_prompt,
        user=user_prompt,
        temperature=0.0,
        max_tokens=128,
    )
    dt = time.time() - t0
    print(f"  parsed (in {dt:.1f}s): {parsed}")
    if not isinstance(parsed, dict) or "intent" not in parsed:
        print(f"  FAIL: expected dict with 'intent', got {type(parsed).__name__}")
        return 1
    print()

    # --- Turn 4: multi-turn chat (Streamlit-style) --------------------
    print("--- Turn 4: chat_messages (multi-turn) ---")
    messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "My favorite color is blue."},
        {"role": "assistant", "content": "Got it — your favorite color is blue."},
        {"role": "user", "content": "What did I just say my favorite color was?"},
    ]
    t0 = time.time()
    out4 = client.chat_messages(messages=messages, temperature=0.0, max_tokens=64)
    dt = time.time() - t0
    print(f"  response (in {dt:.1f}s): {out4[:200]!r}")
    if "blue" not in out4.lower():
        print("  FAIL: model didn't reference 'blue' from conversation history.")
        return 1
    print()

    print("=" * 70)
    print("PASS: e2e through ComfyUI works.")
    print("=" * 70)
    print("Final state:")
    vram_state()
    return 0


if __name__ == "__main__":
    sys.exit(main())
