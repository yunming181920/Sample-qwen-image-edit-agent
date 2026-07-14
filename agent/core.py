"""QwenImageAgent — the top-level orchestrator.

Wires planner + grounding + renderer in the order described in the paper:

    Information-level Planning     [QwenClient via ComfyUI]
        ↓
    Context Grounding              [QwenClient via ComfyUI]
        ↓
    Content-level Planning         [QwenClient via ComfyUI]
        ↓
    Generation  (ComfyUI)          [Qwen-Image-Edit workflow]
        ↓
    Feedback Loop                  [QwenClient VLM eval, re-render via ComfyUI]

VRAM orchestration: llama-server (Qwen3.5 LLM + VLM) runs as a sibling of
ComfyUI, spawned by the agent process via VLMServer (agent/vlm_server.py).
By default every QwenClient call does ensure_running → call → stop, so
VRAM is freed for Qwen-Image-Edit between rounds. The Qwen35Persistent
custom node in ComfyUI is now an HTTP forwarder, no subprocess logic.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from agent.comfyui_client import ComfyUIClient
from agent.grounding import (
    FeedbackGrounding,
    MemoryGrounding,
    ReasonGrounding,
    SearchGrounding,
    VLMNotConfigured,
)
from agent.memory_store import MemoryStore
from agent.planner import ContentPlanner, GenerationPlanner, InformationPlanner
from agent.qwen_client import QwenClient, make_qwen_client
from agent.ideogram_client import IdeogramMagicPromptClient
from agent.state import (
    AgentState,
    ContextQuestion,
    ImageRole,
    Route,
    Scenario,
    UserContext,
)
from config import settings

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    final_image_path: Optional[str]
    final_prompt: str
    feedback_history: List[str]
    trajectory: list          # list of TrajectoryStep.__dict__


class QwenImageAgent:
    """Main entry point. Construct once, run many times."""

    def __init__(
        self,
        qwen: Optional[QwenClient] = None,
        comfyui: Optional[ComfyUIClient] = None,
        memory_store: Optional[MemoryStore] = None,
        vlm_backend: Optional[str] = None,
    ):
        self.comfyui = comfyui or ComfyUIClient()
        self.qwen = qwen or make_qwen_client(vlm_backend, comfyui=self.comfyui)
        self.memory_store = memory_store or MemoryStore()

        # Planners — all share the same QwenClient.
        self.info_planner = InformationPlanner(self.qwen)
        self.content_planner = ContentPlanner(self.qwen)
        self.gen_planner = GenerationPlanner(self.qwen)

        # Grounding — QwenClient plays both llm and vlm roles.
        self.reason_g = ReasonGrounding(self.qwen, self.qwen)
        self.search_g = SearchGrounding(self.qwen, self.qwen)
        self.memory_g = MemoryGrounding(self.qwen, self.memory_store)
        self.feedback_g = FeedbackGrounding(self.qwen, self.qwen)

        # Ideogram Magic Prompt — free hosted API that expands the rewritten
        # prompt into Ideogram's structured JSON caption. Only fires on the
        # TEXT_TO_IMAGE path; `enabled` is False when no API key is set or
        # the ideogram4 repo isn't available, so failures degrade gracefully.
        self.ideogram_mp = IdeogramMagicPromptClient()

    async def run(
        self,
        user_context: UserContext,
        output_dir: str | Path = "./outputs",
    ) -> AgentResult:
        """Execute the full agent pipeline once and return the final image path."""
        state = AgentState(user_context=user_context)
        feedback_history: List[str] = []

        # ============================================================
        # PHASE 1: Planning + grounding + content assembly
        # ============================================================
        # 0. Memory grounding (history + profile)
        self.memory_g.ground(state)
        self.memory_g.append_turn(
            user_id=user_context.user_id,
            role="user",
            content=user_context.prompt,
            image_refs=user_context.reference_images,
        )

        # 1. Information-level Planning
        self.info_planner.plan(state)

        # Classify scenario RIGHT AFTER planning — drives downstream routing.
        state.scenario = classify_scenario(user_context, state.questions)
        logger.info(f"Classified scenario: {state.scenario.value}")

        # 2. Reason + Search grounding (parallel)
        await self._ground_parallel(state)

        # 3. Content-level Planning
        self.content_planner.assemble(state)

        # 3b. Ideogram Magic Prompt enhancement — only on the pure T2I path
        # where we'll use the local ideogram4_t2i workflow. The hosted API
        # rewrites the planner's already-good prompt into Ideogram's JSON
        # caption format, which the Ideogram4 model is trained on.
        self.maybe_enhance_prompt_with_magic_prompt(state)

        # ============================================================
        # PHASE 2: Render + feedback loop
        # ============================================================
        # Scenario-branched routing. Each scenario picks its own workflow
        # template and image-slot assignment.
        workflow_path, input_image_for_render, extra_refs = self._route_by_scenario(state)
        logger.info(
            f"Render plan: scenario={state.scenario.value} "
            f"workflow={Path(workflow_path).name} "
            f"source={'(placeholder/T2I)' if input_image_for_render is None else Path(input_image_for_render).name} "
            f"extras={[Path(p).name for p in extra_refs]}"
        )

        async with self.comfyui as comfy:
            gen_result = None
            for round_idx in range(self.feedback_g.max_rounds + 1):
                # 4a. Render
                gen_result = await comfy.render(
                    workflow_template_path=workflow_path,
                    prompt=state.current_prompt,
                    negative_prompt=state.generation.negative_prompt,
                    input_image_path=input_image_for_render,
                    seed=user_context.seed,
                    steps=user_context.steps,
                    cfg=user_context.cfg,
                    output_dir=output_dir,
                    extra_images=extra_refs,
                )
                last_image = gen_result.image_paths[0] if gen_result.image_paths else None
                state.last_image_path = last_image
                state.trajectory.add(
                    action="generation",
                    description=f"round {round_idx} -> {last_image}",
                    inputs={"prompt": state.current_prompt[:200]},
                    outputs={"prompt_id": gen_result.prompt_id, "image": last_image},
                )

                # 4b. Feedback evaluation
                if round_idx >= self.feedback_g.max_rounds:
                    logger.info(f"Reached max feedback rounds ({self.feedback_g.max_rounds}); stopping")
                    break
                if not self.qwen.enabled:
                    logger.info("Qwen VLM disabled — skipping feedback loop after first generation")
                    break

                try:
                    fb = self.feedback_g.evaluate(
                        prompt=state.current_prompt,
                        image_path=last_image,
                        round_index=round_idx,
                        reference_images=extra_refs,
                    )
                except VLMNotConfigured:
                    logger.info("VLM not configured — stopping after first generation")
                    break

                state.feedback_rounds.append(fb)
                feedback_history.append(fb.summary)
                state.trajectory.add(
                    action="grounding.feedback",
                    description=fb.summary[:200],
                    outputs={"round": round_idx, "summary": fb.summary},
                )

                # Empty `items` means the VLM eval failed and produced no
                # judgments — not a pass. Only a non-empty all-pass list is.
                if fb.items and all(i.passed for i in fb.items):
                    logger.info(f"Round {round_idx} passed all {len(fb.items)} checklist items; stopping")
                    break

                # Rewrite the prompt with feedback for the next round.
                feedback_text = self.feedback_g.feedback_to_text(fb)
                self.content_planner.assemble(state, feedback_summary=feedback_text)

            final_result = gen_result

        # 5. Generation-level Planning (recorded; single-image trivial path).
        try:
            self.gen_planner.plan(state, n_images=1)
        except Exception as e:
            logger.warning(f"Generation-level planning skipped: {e}")

        # Append assistant turn to memory.
        self.memory_g.append_turn(
            user_id=user_context.user_id,
            role="assistant",
            content=state.current_prompt,
            image_refs=[state.last_image_path] if state.last_image_path else [],
        )

        return AgentResult(
            final_image_path=state.last_image_path,
            final_prompt=state.current_prompt,
            feedback_history=feedback_history,
            trajectory=[s.__dict__ for s in state.trajectory.steps],
        )

    async def _ground_parallel(self, state: AgentState) -> None:
        """Run reason + search grounding in parallel via threads.

        The underlying QwenClient.chat is sync (uses ThreadPoolExecutor
        internally to drive the async HTTP call)."""
        loop = asyncio.get_event_loop()
        reason_task = loop.run_in_executor(None, self.reason_g.ground, state)
        search_task = loop.run_in_executor(None, self.search_g.ground, state)
        await asyncio.gather(reason_task, search_task)

    def maybe_enhance_prompt_with_magic_prompt(self, state: AgentState) -> Optional[str]:
        """Rewrite `state.current_prompt` via Ideogram Magic Prompt when applicable.

        Only fires when ALL of:
          - scenario is TEXT_TO_IMAGE (the path that uses ideogram4_t2i)
          - the Ideogram4 workflow file exists (so the JSON caption will be
            consumed by a model that actually understands it)
          - magic-prompt is enabled in settings and an API key is configured

        On any failure (network, auth, bad response), logs a warning and
        leaves `state.current_prompt` untouched so the render proceeds with
        the planner's plain rewritten prompt. Returns the enhanced prompt
        (or None when skipped/failed).
        """
        if state.scenario != Scenario.TEXT_TO_IMAGE:
            return None
        ideo_wf = getattr(settings, "workflow_ideogram4_path", None)
        if not (ideo_wf and Path(ideo_wf).exists()):
            return None
        if not self.ideogram_mp.enabled:
            return None

        original = state.current_prompt or ""
        try:
            enhanced = self.ideogram_mp.expand(original)
        except Exception as e:
            logger.warning(
                f"Ideogram Magic Prompt failed; rendering with the planner's "
                f"plain prompt instead. Error: {e}"
            )
            return None
        if not enhanced:
            logger.warning("Ideogram Magic Prompt returned empty; using plain prompt.")
            return None
        logger.info(
            f"Ideogram Magic Prompt enhanced prompt "
            f"({len(original)} chars -> {len(enhanced)} chars)"
        )
        state.current_prompt = enhanced
        return enhanced

    def _route_by_scenario(
        self, state: AgentState
    ) -> tuple[str, Optional[str], list[str]]:
        """Pick (workflow_path, source_image_path, extra_image_paths) per scenario.

        - TEXT_TO_IMAGE: Ideogram4 pure T2I workflow (no LoadImage). source=None,
          extras=[]. The legacy Qwen-Image-Edit T2I fallback was removed —
          Ideogram4 wins on pure text-to-image across photorealism and text
          rendering, so the fallback only added complexity without upside.
          If `workflow_ideogram4_path` is missing we degrade to the single-image
          edit workflow (which still works with a placeholder image + denoise=1).
        - EDIT_WITH_USER_IMAGE: user_image as source; if search found ≥1
          attribute ref, use the multi workflow with that as extra.
        - SMART_TEXT_TO_EDIT: subject image → source; attribute image(s) →
          extras; multi workflow when both roles filled, else single.
        """
        single = settings.workflow_path
        multi = settings.workflow_multi_path

        user_ref = _first_ref(state.user_context.reference_images)
        by_role = state.search.images_by_role  # {"subject": path, "attribute": path}
        subject_path = by_role.get(ImageRole.SUBJECT.value)
        attribute_paths = [
            p for r, p in by_role.items() if r == ImageRole.ATTRIBUTE.value
        ]

        if state.scenario == Scenario.TEXT_TO_IMAGE:
            ideo = getattr(settings, "workflow_ideogram4_path", None)
            if ideo and Path(ideo).exists():
                return ideo, None, []
            # Last-resort degrade: use the single-image edit workflow with a
            # placeholder (render() injects one when input_image_path=None).
            return single, None, []

        if state.scenario == Scenario.EDIT_WITH_USER_IMAGE:
            extras = attribute_paths[:2]
            # If no attribute found but other search refs exist, use them.
            if not extras:
                extras = [
                    p for p in state.search.image_paths
                    if p != user_ref
                ][:2]
            workflow = multi if (extras and Path(multi).exists()) else single
            return workflow, user_ref, extras

        # SMART_TEXT_TO_EDIT
        if subject_path and attribute_paths:
            workflow = multi if Path(multi).exists() else single
            return workflow, subject_path, attribute_paths[:2]
        if subject_path:
            # Only subject found (e.g., "draw Spiderman") — single-image edit
            # treating the subject image as the canvas to refine.
            return single, subject_path, []
        # Planner raised image_search but nothing survived grounding — degrade
        # to Ideogram4 pure T2I (or single-edit with placeholder if Ideogram4
        # workflow file is missing).
        ideo = getattr(settings, "workflow_ideogram4_path", None)
        if ideo and Path(ideo).exists():
            return ideo, None, []
        return single, None, []


def _first_ref(refs: List[str]) -> Optional[str]:
    """Return the first reference image path, or None if empty/URL."""
    for r in refs:
        if not r:
            continue
        if r.startswith(("http://", "https://")):
            continue
        if Path(r).exists():
            return r
    return None


def classify_scenario(
    user_context: UserContext, questions: List[ContextQuestion]
) -> Scenario:
    """Decide which of the 3 scenarios this request falls into.

    Rules (no LLM, deterministic):
      - User uploaded ≥1 image              → EDIT_WITH_USER_IMAGE
      - No user image but ≥1 image_search Q → SMART_TEXT_TO_EDIT
      - Otherwise                           → TEXT_TO_IMAGE

    Called from QwenImageAgent.run() right after InformationPlanner finishes,
    so the planner's analysis drives the scenario.
    """
    if _first_ref(user_context.reference_images) is not None:
        return Scenario.EDIT_WITH_USER_IMAGE
    if any(q.route == Route.IMAGE_SEARCH for q in questions):
        return Scenario.SMART_TEXT_TO_EDIT
    return Scenario.TEXT_TO_IMAGE
