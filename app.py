"""Gradio UI for the Qwen-Image-Agent.

This drives the *same* pipeline as ``agent/core.py:QwenImageAgent.run()``, but
instead of running it to completion and printing the final result, it yields
intermediate state after every phase so the UI can show, round by round:

    1. the reference images web/image search found (already VLM-reranked) —
       the "sorted result" gallery,
    2. the rewritten generation prompt for that round,
    3. the rendered image for that feedback round (and the VLM verdict on it).

The sync planner/grounding components are dispatched onto worker threads via
``loop.run_in_executor`` (mirroring ``core._ground_parallel``), which keeps
Gradio's event loop responsive while they block on ComfyUI. The async render
loop is awaited directly. ``QwenClient._run_sync`` already handles being called
from inside a running loop, so nothing in the agent layer needs to change.

Requires a running ComfyUI at ``COMFYUI_ENDPOINT`` (see ``.env``) — it hosts
both Qwen3.5 (LLM + VLM, via the Qwen35Persistent custom node) and
Qwen-Image-Edit.

Run:
    python app.py        # then open http://127.0.0.1:7860
    gradio app.py        # equivalent, with hot reload
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any, List, Optional

import gradio as gr

from agent import QwenImageAgent, UserContext
from agent.core import classify_scenario
from agent.grounding import VLMNotConfigured
from agent.state import AgentState, Route
from config import settings

logger = logging.getLogger(__name__)

# How many feedback rounds the backend is configured for (env: MAX_FEEDBACK_ROUNDS).
# We pre-allocate this many + 1 output blocks up front so the streaming handler
# can reveal them one round at a time. If you want more rounds in the UI, raise
# MAX_FEEDBACK_ROUNDS in your .env and restart.
MAX_ROUNDS = int(settings.max_feedback_rounds)
ROUND_CAPACITY = MAX_ROUNDS + 1
OUTPUT_DIR = os.getenv("AGENT_OUTPUT_DIR", "./outputs")


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


# ----------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------

def _first_local_ref(refs: List[str]) -> Optional[str]:
    """First existing local path in `refs` (skips URLs). Mirrors core._first_ref."""
    for r in refs or []:
        if not r:
            continue
        if r.startswith(("http://", "https://")):
            continue
        if Path(r).exists():
            return r
    return None


def _route_label(route: Route) -> str:
    return {
        Route.REASON: "🧠 reason",
        Route.WEB_SEARCH: "🔎 web",
        Route.IMAGE_SEARCH: "🖼️ image",
        Route.MEMORY: "💾 memory",
        Route.NONE: "— none",
    }.get(route, str(route))


def _render_grounding_md(state: AgentState) -> str:
    """One markdown block summarising the Information-level + grounding output."""
    lines: List[str] = ["### 🧭 Information-level planning — context gaps"]
    if state.questions:
        for q in state.questions:
            lines.append(f"- {_route_label(q.route)} — `{q.question}`")
    else:
        lines.append("_No missing context — the prompt is fully specified._")

    if state.search.web_summaries:
        lines.append("\n### 🔎 Web search")
        for s in state.search.web_summaries:
            lines.append(f"- {s}")

    reason_parts: List[str] = []
    for kind, items in (
        ("commonsense", state.reason.commonsense),
        ("logical", state.reason.logical),
        ("visual", state.reason.visual),
    ):
        for item in items:
            reason_parts.append(f"_{kind}_: {item}")
    if reason_parts:
        lines.append("\n### 🧠 Reasoning")
        for p in reason_parts:
            lines.append(f"- {p}")

    if state.memory.user_profile:
        lines.append("\n### 💾 Memory — user profile")
        for k, v in state.memory.user_profile.items():
            lines.append(f"- **{k}**: {v}")

    return "\n".join(lines)


def _round_md(index: int, rs: dict) -> str:
    """Per-round markdown: rewritten prompt + (optional) feedback verdict."""
    parts = [f"### 🔁 Round {index + 1}"]
    parts.append("**改写后的提示词 / Rewritten prompt:**\n")
    parts.append("```")
    parts.append((rs.get("prompt") or "").strip())
    parts.append("```")
    if rs.get("negative"):
        parts.append(f"_negative prompt:_ {rs['negative']}")
    fb = rs.get("feedback_summary")
    if fb:
        if rs.get("passed") is True:
            verdict = "✅ all checklist items passed"
        elif rs.get("passed") is False:
            verdict = "⚠️ some items failed → prompt will be rewritten"
        else:
            verdict = ""
        parts.append(f"\n**反馈评估 / Feedback**{(' — ' + verdict) if verdict else ''}:\n")
        parts.append(fb)
    return "\n".join(parts)


def _final_md(round_states: List[dict], final_prompt: str) -> str:
    n = len(round_states)
    parts = ["### ✅ Final result", f"- Feedback rounds executed: **{n}**"]
    if final_prompt:
        parts.append("\n**最终提示词 / Final prompt:**\n")
        parts.append("```")
        parts.append(final_prompt.strip())
        parts.append("```")
    return "\n".join(parts)


def _build_outputs(
    status_text: str,
    gallery: Optional[list],
    grounding_text: str,
    round_states: List[dict],
    final_image: Optional[str],
    final_prompt: str,
) -> tuple:
    """Assemble the full output tuple. Used by both the runner and Clear so the
    shape (component order + arity) is always identical."""
    outs: List[Any] = [status_text, gr.update(value=gallery), grounding_text]
    for i in range(ROUND_CAPACITY):
        if i < len(round_states):
            rs = round_states[i]
            outs.append(gr.update(value=rs.get("image"), visible=True))
            outs.append(gr.update(value=_round_md(i, rs), visible=True))
        else:
            outs.append(gr.update(value=None, visible=False))
            outs.append(gr.update(value="", visible=False))
    outs.append(gr.update(value=final_image))
    outs.append(_final_md(round_states, final_prompt) if (final_image or final_prompt) else "")
    return tuple(outs)


# ----------------------------------------------------------------------
# The streaming pipeline (mirrors QwenImageAgent.run, but yields per phase)
# ----------------------------------------------------------------------

async def run_pipeline(
    prompt: str,
    source_image: Optional[str],
    negative: str,
    seed: Any,
    steps: int,
    cfg: float,
    max_rounds: int,
    user_id: str,
):
    max_rounds = int(max_rounds or 0)
    round_states: List[dict] = []
    status_lines: List[str] = []
    gallery_items: Optional[list] = None
    grounding_text = "_Grounding context will appear here._"
    final_image: Optional[str] = None
    final_prompt = ""

    def status_value() -> str:
        return "\n".join(f"- {s}" for s in status_lines) if status_lines else "_Idle._"

    def snap():
        return _build_outputs(status_value(), gallery_items, grounding_text,
                               round_states, final_image, final_prompt)

    def add(msg: str) -> None:
        status_lines.append(msg)

    # --- input validation -------------------------------------------------
    if not prompt or not prompt.strip():
        add("⚠️ Please provide a prompt first.")
        yield snap()
        return

    refs: List[str] = [source_image] if source_image else []

    add("🔧 Initializing QwenImageAgent …")
    yield snap()

    try:
        agent = QwenImageAgent()
        agent.feedback_g.max_rounds = max_rounds

        user_ctx = UserContext(
            prompt=prompt.strip(),
            reference_images=refs,
            user_id=(user_id or "ui_user").strip(),
            negative_prompt=(negative or "").strip(),
            seed=int(seed) if seed not in (None, "") else None,
            steps=int(steps),
            cfg=float(cfg),
        )
        state = AgentState(user_context=user_ctx)
        loop = asyncio.get_running_loop()

        def _run(fn, *a, **k):
            """Run a sync agent component on a worker thread (keeps the loop free)."""
            return loop.run_in_executor(None, lambda: fn(*a, **k))

        # ===== PHASE 1: planning + grounding ==============================
        add("💾 Memory grounding …")
        await _run(agent.memory_g.ground, state)
        await _run(agent.memory_g.append_turn, user_ctx.user_id, "user",
                   user_ctx.prompt, refs)

        add("🧭 Information-level planning (raising context questions) …")
        await _run(agent.info_planner.plan, state)
        # Classify scenario right after planning — ContentPlanner + render
        # routing both depend on it.
        state.scenario = classify_scenario(user_ctx, state.questions)
        add(f"🎯 Scenario: {state.scenario.value.replace('_', ' ')}")
        grounding_text = _render_grounding_md(state)
        yield snap()

        add("🧠🔎 Reason + search grounding (parallel) …")
        await asyncio.gather(
            _run(agent.reason_g.ground, state),
            _run(agent.search_g.ground, state),
        )
        grounding_text = _render_grounding_md(state)
        # The gallery = the VLM-reranked reference images that will feed generation.
        gallery_items = [(p, f"ref {i + 1}") for i, p in enumerate(state.search.image_paths)]
        add(f"🖼️ Image search selected {len(state.search.image_paths)} sorted reference(s).")
        yield snap()

        add("✍️ Content-level planning (assembling the generation prompt) …")
        await _run(agent.content_planner.assemble, state)
        # Seed round 0's prompt so the UI shows it before the first render.
        while len(round_states) < 1:
            round_states.append({"image": None, "prompt": "", "negative": "",
                                 "feedback_summary": "", "passed": None})
        round_states[0]["prompt"] = state.current_prompt
        round_states[0]["negative"] = state.generation.negative_prompt
        yield snap()

        # Scenario-branched routing — same logic as QwenImageAgent._route_by_scenario.
        # We can't call that method directly because it's an instance method
        # that doesn't depend on instance state, so we re-derive the routing
        # here from `state` (which has been populated by planners/grounding).
        workflow_path, input_image, extra_refs = agent._route_by_scenario(state)
        wf_name = Path(workflow_path).stem
        src_name = Path(input_image).name if input_image else "(T2I/placeholder)"
        ext_names = [Path(p).name for p in extra_refs]
        add(f"🗂️ Workflow: {wf_name} | source: {src_name} | extras: {ext_names}")
        yield snap()

        # ===== PHASE 2: render + feedback loop ============================
        async with agent.comfyui as comfy:
            for round_idx in range(max_rounds + 1):
                # Make sure this round's slot exists (its prompt may have been
                # pre-set by the rewrite at the end of the previous round).
                while len(round_states) <= round_idx:
                    round_states.append({"image": None, "prompt": "", "negative": "",
                                         "feedback_summary": "", "passed": None})

                add(f"🎨 Rendering round {round_idx + 1} …")
                yield snap()

                gen_result = await comfy.render(
                    workflow_template_path=workflow_path,
                    prompt=state.current_prompt,
                    negative_prompt=state.generation.negative_prompt,
                    input_image_path=input_image,
                    seed=user_ctx.seed,
                    steps=user_ctx.steps,
                    cfg=user_ctx.cfg,
                    output_dir=OUTPUT_DIR,
                    extra_images=extra_refs,
                )
                last_image = gen_result.image_paths[0] if gen_result.image_paths else None
                state.last_image_path = last_image
                round_states[round_idx]["image"] = last_image
                round_states[round_idx]["prompt"] = state.current_prompt
                round_states[round_idx]["negative"] = state.generation.negative_prompt
                final_image = last_image
                final_prompt = state.current_prompt
                add(f"✅ Round {round_idx + 1} rendered.")
                yield snap()

                # --- feedback evaluation ----------------------------------
                if round_idx >= max_rounds:
                    add(f"⏹️ Reached max rounds ({max_rounds}); stopping.")
                    yield snap()
                    break
                if not agent.qwen.enabled:
                    add("⏹️ VLM disabled — stopping after first generation.")
                    yield snap()
                    break

                add(f"🧾 Feedback evaluation round {round_idx + 1} …")
                yield snap()
                try:
                    fb = await _run(agent.feedback_g.evaluate,
                                    state.current_prompt, last_image, round_idx)
                except VLMNotConfigured:
                    add("⏹️ VLM not configured — stopping after first generation.")
                    yield snap()
                    break

                passed = bool(fb.items) and all(i.passed for i in fb.items)
                round_states[round_idx]["feedback_summary"] = fb.summary
                round_states[round_idx]["passed"] = passed
                add(f"📋 Round {round_idx + 1} feedback: {fb.summary[:160]}")
                yield snap()

                if passed:
                    add(f"🎉 Round {round_idx + 1} passed all checklist items.")
                    yield snap()
                    break

                # --- rewrite the prompt for the next round -----------------
                feedback_text = agent.feedback_g.feedback_to_text(fb)
                await _run(agent.content_planner.assemble, state, feedback_text)
                while len(round_states) <= round_idx + 1:
                    round_states.append({"image": None, "prompt": "", "negative": "",
                                         "feedback_summary": "", "passed": None})
                round_states[round_idx + 1]["prompt"] = state.current_prompt
                round_states[round_idx + 1]["negative"] = state.generation.negative_prompt
                add(f"✍️ Prompt rewritten for round {round_idx + 2}.")
                yield snap()

        # ===== trailing bookkeeping (mirrors core.run) ====================
        try:
            await _run(agent.gen_planner.plan, state, 1)
        except Exception as e:
            logger.warning(f"generation-level planning skipped: {e}")
        await _run(agent.memory_g.append_turn, user_ctx.user_id, "assistant",
                   state.current_prompt,
                   [state.last_image_path] if state.last_image_path else [])

        add("🏁 Done.")
        yield snap()

    except Exception as e:  # surface failures in the UI instead of crashing
        logger.exception("Pipeline failed")
        add(f"❌ Error: {e}")
        yield snap()


def _clear_outputs() -> tuple:
    return _build_outputs(
        "_Idle._", None, "_Grounding context will appear here._", [], None, "",
    )


# ----------------------------------------------------------------------
# UI layout
# ----------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Qwen-Image-Agent", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# 🎨 Qwen-Image-Agent — Gradio UI\n"
            "输入提示词与（可选）源图，Agent 会先做 **信息规划 → 检索/推理 grounding**，"
            "再把改写后的提示词交给 ComfyUI 生成，并用 VLM 反馈做多轮迭代。\n\n"
            "Enter a prompt and (optional) source image. The agent runs "
            "**Information-planning → grounding → prompt rewrite → generation → VLM feedback** "
            "and streams the result round by round. Requires a running ComfyUI "
            f"at `{settings.comfyui_endpoint}`."
        )

        with gr.Row():
            # --------------------------- inputs ---------------------------
            with gr.Column(scale=1):
                prompt = gr.Textbox(
                    label="Prompt / 提示词",
                    lines=4,
                    placeholder="e.g. Put the person in image 1 into the outfit shown in a Uniqlo UT Gojo Satoru tee",
                )
                source_image = gr.Image(
                    type="filepath",
                    label="Source / reference image (image 1) / 源图（可空）",
                )
                with gr.Accordion("Advanced / 高级设置", open=False):
                    negative = gr.Textbox(label="Negative prompt", value="")
                    seed = gr.Number(label="Seed (blank = random)", value=None)
                    steps = gr.Slider(1, 50, value=4, step=1,
                                      label="Steps (Qwen-Image-Edit Lightning = 4)")
                    cfg = gr.Slider(0.0, 20.0, value=1.0, step=0.1, label="CFG")
                    max_rounds = gr.Slider(0, MAX_ROUNDS, value=MAX_ROUNDS, step=1,
                                           label="Max feedback rounds")
                    user_id = gr.Textbox(label="User ID (memory key)", value="ui_user")
                with gr.Row():
                    run_btn = gr.Button("🚀 Run", variant="primary")
                    clear_btn = gr.Button("🧹 Clear")
                    stop_btn = gr.Button("⏹️ Stop")

            # --------------------------- outputs -------------------------
            with gr.Column(scale=2):
                status_md = gr.Markdown("_Idle._")
                gr.Markdown("## 🔎 Grounding (Phase 1)")
                ref_gallery = gr.Gallery(
                    label="Sorted reference images — web/image search, VLM-reranked",
                    columns=4, height=260, object_fit="contain",
                )
                grounding_md = gr.Markdown("_Grounding context will appear here._")

                gr.Markdown("## 🔁 Round-by-round generation + feedback")
                round_imgs: List[gr.Image] = []
                round_mds: List[gr.Markdown] = []
                for i in range(ROUND_CAPACITY):
                    round_imgs.append(gr.Image(visible=False,
                                               label=f"Round {i + 1} — generated image"))
                    round_mds.append(gr.Markdown(visible=False))

                gr.Markdown("## ✅ Final result")
                final_img = gr.Image(label="Final image")
                final_md = gr.Markdown()

        # Output component order MUST match _build_outputs().
        outputs: List[gr.Component] = [status_md, ref_gallery, grounding_md]
        for ri, rm in zip(round_imgs, round_mds):
            outputs += [ri, rm]
        outputs += [final_img, final_md]

        inputs = [prompt, source_image, negative, seed, steps, cfg, max_rounds, user_id]

        run_event = run_btn.click(fn=run_pipeline, inputs=inputs, outputs=outputs)
        clear_btn.click(fn=_clear_outputs, outputs=outputs)
        stop_btn.click(fn=None, cancels=[run_event])

        gr.Examples(
            examples=[
                ["Generate a stock information card for Amazon (AMZN) on 2023-08-04 "
                 "with opening price, closing price, company name and date.", None],
                ["Redraw image 1 in the art style of Studio Ghibli.", None],
                ["Change the outfit of the person in image 1 to a red Uniqlo UT "
                 "Gojo Satoru anime t-shirt.", None],
                ["Replace the background of image 1 with a snowy mountain at sunset.", None],
            ],
            inputs=[prompt, source_image],
        )

    return demo


if __name__ == "__main__":
    _setup_logging()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    app = build_ui()
    app.queue(default_concurrency_limit=1).launch(
        server_name=os.getenv("GRADIO_HOST", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "").lower() in ("1", "true", "yes"),
    )
