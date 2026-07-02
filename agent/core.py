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

ComfyUI is the single backend. Qwen3.5 (LLM + VLM) runs via the
Qwen35Persistent custom node which keeps a llama-server subprocess alive
inside ComfyUI's process tree. No VRAM orchestrator is needed — ComfyUI
manages its own model memory.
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
from agent.qwen_client import QwenClient
from agent.state import AgentState, UserContext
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
    ):
        self.comfyui = comfyui or ComfyUIClient()
        self.qwen = qwen or QwenClient(comfyui=self.comfyui)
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

        # 2. Reason + Search grounding (parallel)
        await self._ground_parallel(state)

        # 3. Content-level Planning
        self.content_planner.assemble(state)

        # ============================================================
        # PHASE 2: Render + feedback loop
        # ============================================================
        # Choose workflow template based on whether search grounding
        # produced usable reference images. The multi-image template
        # feeds them to TextEncodeQwenImageEditPlus so the model can
        # ground the edit on the actual visual references rather than
        # only on the text prompt's description of them.
        extra_refs = state.search.image_paths[:2]
        workflow_path = (
            settings.workflow_multi_path
            if (extra_refs and Path(settings.workflow_multi_path).exists())
            else settings.workflow_path
        )
        if extra_refs:
            logger.info(
                f"Using multi-image workflow with {len(extra_refs)} reference(s) "
                f"from web search"
            )

        async with self.comfyui as comfy:
            gen_result = None
            for round_idx in range(self.feedback_g.max_rounds + 1):
                # 4a. Render
                gen_result = await comfy.render(
                    workflow_template_path=workflow_path,
                    prompt=state.current_prompt,
                    negative_prompt=state.generation.negative_prompt,
                    input_image_path=_first_ref(user_context.reference_images),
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
