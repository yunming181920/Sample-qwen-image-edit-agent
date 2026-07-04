"""Streamlit chat UI for the Qwen-Image-Agent — multi-turn image editing.

Each chat turn:
  - User types a prompt and (optionally) uploads an image.
  - If no image is uploaded, the previous turn's output image is reused
    (chained editing). If there is no previous turn, the call falls back
    to text-to-image.
  - The agent runs its full pipeline (Information-planning → grounding →
    prompt rewrite → render → VLM feedback) for that turn and streams
    status to the chat panel.
  - The assistant turn records the final image and the rewritten prompt.
  - The full conversation history is appended to the MemoryStore, so the
    next turn's planner has context to disambiguate references like
    "make it brighter" or "now add a hat".

The Qwen3.5 backend itself supports multi-turn via the new
`chat_messages` / `chat_messages_sync` entry points in QwenClient, which
forward a full OpenAI-style `messages` list to llama-server through the
Qwen35Persistent node's `messages_json` input.

Requires:
  - ComfyUI running at COMFYUI_ENDPOINT (hosts both Qwen3.5 and
    Qwen-Image-Edit).
  - Streamlit in the python env (`pip install streamlit`).

Run:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import streamlit as st

from agent import QwenImageAgent, UserContext
from agent.core import classify_scenario
from agent.grounding import VLMNotConfigured
from agent.state import AgentState
from config import settings

logger = logging.getLogger(__name__)

OUTPUT_DIR = os.getenv("AGENT_OUTPUT_DIR", "./outputs")
CHAT_OUTPUT_DIR = Path(OUTPUT_DIR) / "chat"
CHAT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# Session state helpers
# ----------------------------------------------------------------------

@dataclass
class ChatMessage:
    role: str                              # "user" | "assistant"
    text: str                              # the (possibly rewritten) prompt or response text
    image_path: Optional[str] = None       # uploaded (user) or generated (assistant) image
    raw_user_text: Optional[str] = None    # original user prompt verbatim (user turns only)
    status: List[str] = field(default_factory=list)  # log lines for this turn
    done: bool = False


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages: List[ChatMessage] = []
    if "user_id" not in st.session_state:
        st.session_state.user_id = "chat_user"
    if "max_rounds" not in st.session_state:
        st.session_state.max_rounds = int(settings.max_feedback_rounds)


# ----------------------------------------------------------------------
# Formatting helpers (kept short — chat panel is narrow)
# ----------------------------------------------------------------------

def _short(text: str, n: int = 280) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n] + " …"


def _status_md(lines: List[str]) -> str:
    if not lines:
        return ""
    return "\n".join(f"- {ln}" for ln in lines)


# ----------------------------------------------------------------------
# The pipeline runner — single-shot (Streamlit reruns handle UI updates).
# ----------------------------------------------------------------------

async def run_one_turn(
    user_text: str,
    source_image: Optional[str],
    history: List[ChatMessage],
    max_rounds: int,
    user_id: str,
    seed: Optional[int],
    steps: int,
    cfg: float,
    negative: str,
) -> ChatMessage:
    """Run a single agent turn and return the assistant ChatMessage."""

    msg = ChatMessage(role="assistant", text="", raw_user_text=None)
    status: List[str] = []

    def add(line: str) -> None:
        status.append(line)
        msg.status = list(status)

    add("🔧 Initializing QwenImageAgent …")

    agent = QwenImageAgent()
    agent.feedback_g.max_rounds = max_rounds

    refs: List[str] = [source_image] if source_image else []
    user_ctx = UserContext(
        prompt=user_text.strip(),
        reference_images=refs,
        user_id=(user_id or "chat_user").strip(),
        # Conversation turn counter — lets GenerationPlanner pick the
        # non-trivial branch when we're past turn 0.
        conversation_turn=len(history),
        negative_prompt=(negative or "").strip(),
        seed=int(seed) if seed is not None else None,
        steps=int(steps),
        cfg=float(cfg),
    )
    state = AgentState(user_context=user_ctx)
    loop = asyncio.get_running_loop()

    def _run(fn, *a, **k):
        return loop.run_in_executor(None, lambda: fn(*a, **k))

    try:
        add("💾 Memory grounding …")
        await _run(agent.memory_g.ground, state)
        await _run(agent.memory_g.append_turn, user_ctx.user_id, "user",
                   user_ctx.prompt, refs)

        add("🧭 Information-level planning …")
        await _run(agent.info_planner.plan, state)
        state.scenario = classify_scenario(user_ctx, state.questions)
        add(f"🎯 Scenario: {state.scenario.value.replace('_', ' ')}")

        add("🧠🔎 Reason + search grounding (parallel) …")
        await asyncio.gather(
            _run(agent.reason_g.ground, state),
            _run(agent.search_g.ground, state),
        )

        add("✍️ Content-level planning …")
        await _run(agent.content_planner.assemble, state)

        workflow_path, input_image_for_render, extra_refs = agent._route_by_scenario(state)
        wf_name = Path(workflow_path).stem
        src_name = Path(input_image_for_render).name if input_image_for_render else "(T2I)"
        add(f"🗂️ Workflow: {wf_name} | source: {src_name}")

        final_image: Optional[str] = None
        async with agent.comfyui as comfy:
            for round_idx in range(max_rounds + 1):
                add(f"🎨 Rendering round {round_idx + 1} …")
                gen_result = await comfy.render(
                    workflow_template_path=workflow_path,
                    prompt=state.current_prompt,
                    negative_prompt=state.generation.negative_prompt,
                    input_image_path=input_image_for_render,
                    seed=user_ctx.seed,
                    steps=user_ctx.steps,
                    cfg=user_ctx.cfg,
                    output_dir=str(CHAT_OUTPUT_DIR),
                    extra_images=extra_refs,
                )
                last_image = gen_result.image_paths[0] if gen_result.image_paths else None
                state.last_image_path = last_image
                final_image = last_image
                msg.image_path = last_image
                msg.text = state.current_prompt
                add(f"✅ Round {round_idx + 1} rendered.")

                if round_idx >= max_rounds:
                    add(f"⏹️ Reached max rounds ({max_rounds}); stopping.")
                    break
                if not agent.qwen.enabled:
                    add("⏹️ VLM disabled — skipping feedback.")
                    break

                try:
                    fb = await _run(
                        agent.feedback_g.evaluate,
                        state.current_prompt, last_image, round_idx,
                    )
                except VLMNotConfigured:
                    add("⏹️ VLM not configured — skipping feedback.")
                    break

                passed = bool(fb.items) and all(i.passed for i in fb.items)
                add(f"📋 Feedback: {_short(fb.summary, 140)}")
                if passed:
                    add("🎉 All checklist items passed.")
                    break

                feedback_text = agent.feedback_g.feedback_to_text(fb)
                await _run(agent.content_planner.assemble, state, feedback_text)
                add(f"✍️ Prompt rewritten for round {round_idx + 2}.")

        msg.text = state.current_prompt
        msg.image_path = final_image
        msg.done = True

        # Append assistant turn to memory so the next user turn sees it.
        await _run(
            agent.memory_g.append_turn, user_ctx.user_id, "assistant",
            state.current_prompt,
            [final_image] if final_image else [],
        )

        add("🏁 Done.")

    except Exception as e:
        logger.exception("Pipeline failed")
        add(f"❌ Error: {e}")
        msg.done = True

    return msg


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------

def _render_message(idx: int, m: ChatMessage) -> None:
    """Render a single chat bubble."""
    if m.role == "user":
        with st.chat_message("user"):
            if m.raw_user_text:
                st.markdown(m.raw_user_text)
            if m.image_path and Path(m.image_path).exists():
                st.image(m.image_path, use_container_width=True)
    else:
        with st.chat_message("assistant"):
            if m.text:
                st.markdown("**Rewritten prompt:**\n\n" + m.text)
            if m.image_path and Path(m.image_path).exists():
                st.image(m.image_path, use_container_width=True)
            if m.status:
                with st.expander(f"Agent log ({len(m.status)} lines)", expanded=False):
                    st.markdown(_status_md(m.status))


def build_ui() -> None:
    st.set_page_config(
        page_title="Qwen-Image-Agent Chat",
        page_icon="🎨",
        layout="wide",
    )
    _init_state()

    st.title("🎨 Qwen-Image-Agent — Multi-turn Image Editing Chat")
    st.caption(
        "Each turn can edit the previous output. The agent runs planning → "
        "grounding → render → VLM feedback. ComfyUI hosts both Qwen3.5 and "
        f"Qwen-Image-Edit at `{settings.comfyui_endpoint}`."
    )

    # ---------------------------- sidebar ----------------------------
    with st.sidebar:
        st.header("Settings")
        st.session_state.user_id = st.text_input(
            "User ID (memory key)", value=st.session_state.user_id
        )
        st.session_state.max_rounds = st.slider(
            "Max feedback rounds", 0, int(settings.max_feedback_rounds),
            value=st.session_state.max_rounds, step=1,
            help="How many VLM-feedback rewrite rounds the agent can do per turn.",
        )
        negative = st.text_input("Negative prompt (optional)", value="")
        seed = st.number_input(
            "Seed (blank = random)", value=None, min_value=0,
            max_value=2**31 - 1, step=1,
        )
        steps = st.slider(
            "Steps", 1, 50, value=4, step=1,
            help="Qwen-Image-Edit Lightning = 4 steps.",
        )
        cfg = st.slider("CFG", 0.0, 20.0, value=1.0, step=0.1)

        chain_prev = st.checkbox(
            "Use previous output as source (chained edit)",
            value=True,
            help="When ON and the user does not upload an image, the previous "
                 "assistant turn's image is used as the source for the next edit.",
        )

        if st.button("🧹 Clear conversation"):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.markdown(
            f"- Output dir: `{CHAT_OUTPUT_DIR}`\n"
            f"- Max feedback rounds (default): `{settings.max_feedback_rounds}`"
        )

    # ----------------------- chat history panel -----------------------
    for i, m in enumerate(st.session_state.messages):
        _render_message(i, m)

    # ----------------------- input area ------------------------------
    uploaded = st.file_uploader(
        "Upload an image for THIS turn (optional — leave empty to chain from previous turn)",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
        key=None,
    )
    prompt = st.chat_input("Describe the edit / generation you want…")

    if not prompt or not prompt.strip():
        return

    # Resolve source image for this turn.
    source_image: Optional[str] = None
    if uploaded is not None:
        # Persist the upload to disk so ComfyUI can read it.
        upload_dir = CHAT_OUTPUT_DIR / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        suffix = Path(uploaded.name).suffix or ".png"
        upload_path = upload_dir / f"turn{len(st.session_state.messages)}_{ts}{suffix}"
        upload_path.write_bytes(uploaded.getbuffer())
        source_image = str(upload_path)
    elif chain_prev and st.session_state.messages:
        # Find the last assistant message with an image.
        for prev in reversed(st.session_state.messages):
            if prev.role == "assistant" and prev.image_path and Path(prev.image_path).exists():
                source_image = prev.image_path
                break

    # Append the user bubble immediately so it shows up.
    user_msg = ChatMessage(
        role="user",
        text=prompt.strip(),
        raw_user_text=prompt.strip(),
        image_path=source_image,
        done=True,
    )
    st.session_state.messages.append(user_msg)

    # Run the agent turn — display a spinner while it works.
    with st.spinner("Agent is running…"):
        coro = run_one_turn(
            user_text=prompt,
            source_image=source_image,
            history=st.session_state.messages[:-1],
            max_rounds=st.session_state.max_rounds,
            user_id=st.session_state.user_id,
            seed=seed,
            steps=steps,
            cfg=cfg,
            negative=negative,
        )
        try:
            assistant_msg = asyncio.run(coro)
        except RuntimeError:
            # Streamlit sometimes re-enters with a running loop; fall back to
            # a worker thread.
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                assistant_msg = ex.submit(asyncio.run, coro).result()

    st.session_state.messages.append(assistant_msg)
    st.rerun()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    build_ui()
