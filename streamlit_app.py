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

The VLM backend is runtime-switchable from the sidebar:
  - llama.cpp — Qwen3.6-27B + mmproj via external llama-server
  - Transformers — Qwen3.5-4B in-process via the ComfyUI Qwen35Native node
Both backends expose the same `chat_messages` / `chat_messages_sync` API,
so multi-turn context survives a backend switch (the new backend just
won't have seen the prior turns — only what's in `messages` carries over).

Requires:
  - ComfyUI running at COMFYUI_ENDPOINT (hosts Qwen-Image-Edit; also hosts
    Qwen3.5-4B when the Transformers backend is selected).
  - llama-server running at LLAMACPP_ENDPOINT when the llama.cpp backend
    is selected (run_webui.sh brings it up automatically).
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
from typing import Any, Callable, List, Optional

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

# Cap image preview width so renders / uploads don't dominate the chat panel.
# Override via env var if you want them bigger/smaller.
IMAGE_PREVIEW_WIDTH = int(os.getenv("STREAMLIT_IMAGE_WIDTH", "360"))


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
    if "vlm_backend" not in st.session_state:
        st.session_state.vlm_backend = settings.vlm_backend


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
    negative: str,
    vlm_backend: str,
    on_event: Optional[Callable[[str, Any], None]] = None,
) -> ChatMessage:
    """Run a single agent turn and return the assistant ChatMessage."""

    msg = ChatMessage(role="assistant", text="", raw_user_text=None)
    status: List[str] = []

    def emit(event_type: str, payload: Any) -> None:
        if on_event is not None:
            try:
                on_event(event_type, payload)
            except Exception:
                logger.exception("on_event callback failed for %s", event_type)

    def add(line: str) -> None:
        status.append(line)
        msg.status = list(status)
        emit("status", {"text": line})

    add("🔧 Initializing QwenImageAgent …")
    add(f"🧠 VLM backend: {vlm_backend}")

    agent = QwenImageAgent(vlm_backend=vlm_backend)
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
        emit("info_plan", {"questions": list(state.questions)})

        add("🧠🔎 Reason + search grounding (parallel) …")
        await asyncio.gather(
            _run(agent.reason_g.ground, state),
            _run(agent.search_g.ground, state),
        )
        ref_paths = list(state.search.image_paths)
        if ref_paths:
            emit("references", {
                "paths": ref_paths,
                "roles": dict(state.search.images_by_role),
            })

        add("✍️ Content-level planning …")
        await _run(agent.content_planner.assemble, state)
        emit("content_plan", {
            "intent": (state.generation.extra or {}).get("intent", "") if state.generation else "",
            "prompt": state.current_prompt,
        })

        # Ideogram Magic Prompt enhancement — only fires on the pure T2I path.
        # Replaces state.current_prompt with Ideogram's JSON caption so the
        # local ideogram4_t2i workflow gets the format the model is trained on.
        if agent.ideogram_mp.enabled and state.scenario.value == "text_to_image":
            add("✨ Ideogram Magic Prompt enhancement …")
            enhanced = await _run(agent.maybe_enhance_prompt_with_magic_prompt, state)
            if enhanced:
                emit("magic_prompt", {
                    "before_chars": len(enhanced),  # we don't keep the pre-enhanced text here
                    "after_chars": len(enhanced),
                    "preview": _short(enhanced, 400),
                })
                add(f"✨ Magic Prompt: {_short(enhanced, 140)}")
            else:
                add("⏭️ Magic Prompt skipped (disabled or scenario mismatch).")
        else:
            # Still call it so agent.run() (used by main.py) and run_one_turn
            # behave identically; it's a no-op when disabled.
            await _run(agent.maybe_enhance_prompt_with_magic_prompt, state)

        workflow_path, input_image_for_render, extra_refs = agent._route_by_scenario(state)
        wf_name = Path(workflow_path).stem
        src_name = Path(input_image_for_render).name if input_image_for_render else "(T2I)"
        add(f"🗂️ Workflow: {wf_name} | source: {src_name}")
        emit("workflow", {"workflow": wf_name, "source": src_name})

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
                    output_dir=str(CHAT_OUTPUT_DIR),
                    extra_images=extra_refs,
                )
                last_image = gen_result.image_paths[0] if gen_result.image_paths else None
                state.last_image_path = last_image
                final_image = last_image
                msg.image_path = last_image
                msg.text = state.current_prompt
                add(f"✅ Round {round_idx + 1} rendered.")
                emit("render", {
                    "round": round_idx + 1,
                    "image_path": last_image,
                    "final": round_idx >= max_rounds,
                })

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
                emit("feedback", {
                    "round": round_idx + 1,
                    "summary": fb.summary,
                    "items": list(fb.items),
                    "passed": passed,
                })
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


def _render_event(event_type: str, payload: Any) -> None:
    """Render one intermediate event into the active st.status container.

    Called from the main thread between pipeline awaits. Failures are
    swallowed by the caller (emit()) so a UI glitch never kills the run.
    """
    if event_type == "status":
        st.markdown(f"⏳ {payload.get('text', '')}")
    elif event_type == "info_plan":
        questions = payload.get("questions") or []
        if not questions:
            return
        st.markdown(f"**Raised {len(questions)} context questions:**")
        for q in questions:
            route = q.route.value if hasattr(q.route, "value") else str(q.route)
            st.markdown(f"- [`{route}`] {q.question}")
    elif event_type == "references":
        paths = payload.get("paths") or []
        roles = payload.get("roles") or {}
        if not paths:
            return
        st.markdown(f"**Reference images ({len(paths)}):**")
        role_by_path = {p: r for r, p in roles.items()}
        cols = st.columns(min(4, len(paths)))
        for col, p in zip(cols, paths[:4]):
            label = role_by_path.get(p, "")
            col.image(p, caption=label or None, use_container_width=True)
    elif event_type == "content_plan":
        intent = payload.get("intent", "") or "n/a"
        prompt = payload.get("prompt", "")
        st.markdown(f"**Intent:** `{intent}`  •  **Rewritten prompt:** {_short(prompt, 400)}")
    elif event_type == "magic_prompt":
        preview = payload.get("preview", "")
        st.markdown(f"**✨ Ideogram Magic Prompt caption:** `{preview}`")
    elif event_type == "workflow":
        wf = payload.get("workflow", "")
        src = payload.get("source", "")
        st.markdown(f"🗂️ Workflow: `{wf}`  |  source: `{src}`")
    elif event_type == "render":
        round_idx = payload.get("round", "?")
        img = payload.get("image_path")
        final = payload.get("final", False)
        if img and Path(img).exists():
            cap = f"Round {round_idx}" + (" (final)" if final else "")
            st.image(img, caption=cap, width=IMAGE_PREVIEW_WIDTH)
    elif event_type == "feedback":
        round_idx = payload.get("round", "?")
        items = payload.get("items") or []
        summary = payload.get("summary", "")
        passed = payload.get("passed", False)
        head = "✅ All checks passed" if passed else "❌ Some checks failed"
        st.markdown(f"**Round {round_idx} feedback — {head}:**")
        if summary:
            st.caption(_short(summary, 200))
        for it in items:
            mark = "✅" if it.passed else "❌"
            txt = _short(it.checklist_item or "", 140)
            note = f" — {_short(it.note, 160)}" if it.note else ""
            st.markdown(f"{mark} {txt}{note}")


def _render_message(idx: int, m: ChatMessage) -> None:
    """Render a single chat bubble."""
    if m.role == "user":
        with st.chat_message("user"):
            if m.raw_user_text:
                st.markdown(m.raw_user_text)
            if m.image_path and Path(m.image_path).exists():
                st.image(m.image_path, width=IMAGE_PREVIEW_WIDTH)
    else:
        with st.chat_message("assistant"):
            if m.text:
                st.markdown("**Rewritten prompt:**\n\n" + m.text)
            if m.image_path and Path(m.image_path).exists():
                st.image(m.image_path, width=IMAGE_PREVIEW_WIDTH)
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
        "grounding → render → VLM feedback. Pick the VLM backend in the "
        f"sidebar — ComfyUI hosts Qwen-Image-Edit at `{settings.comfyui_endpoint}`."
    )

    # ---------------------------- sidebar ----------------------------
    with st.sidebar:
        st.header("Settings")

        backend_label = {
            "llamacpp": "llama.cpp — Qwen3.6-27B",
            "transformers": "Transformers — Qwen3.5-4B",
        }
        st.session_state.vlm_backend = st.radio(
            "VLM backend",
            options=["llamacpp", "transformers"],
            format_func=lambda b: backend_label[b],
            index=0 if st.session_state.vlm_backend != "transformers" else 1,
            help="Pick the LLM/VLM that powers planning, grounding and feedback. "
                 "Switch any time — the next turn uses the new backend. "
                 "llama.cpp needs llama-server running; Transformers needs the "
                 "ComfyUI Qwen35Native node (already symlinked into custom_nodes).",
        )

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

    # Run the agent turn — surface intermediate state into a live status
    # container so the user sees planning, references, and per-round renders
    # as they happen (instead of a spinner for ~3-5 minutes).
    with st.chat_message("assistant"):
        with st.status("Agent is running…", expanded=True) as status_widget:
            coro = run_one_turn(
                user_text=prompt,
                source_image=source_image,
                history=st.session_state.messages[:-1],
                max_rounds=st.session_state.max_rounds,
                user_id=st.session_state.user_id,
                seed=seed,
                negative=negative,
                vlm_backend=st.session_state.vlm_backend,
                on_event=_render_event,
            )
            try:
                assistant_msg = asyncio.run(coro)
            except RuntimeError:
                # Streamlit sometimes re-enters with a running loop; fall
                # back to a worker thread. Events emitted from the worker
                # thread may be dropped (st.* isn't thread-safe), but the
                # final result still lands in session_state below.
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    assistant_msg = ex.submit(asyncio.run, coro).result()
            status_widget.update(
                label="Agent finished",
                state="complete" if assistant_msg.done else "error",
                expanded=False,
            )

    st.session_state.messages.append(assistant_msg)
    st.rerun()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    build_ui()
