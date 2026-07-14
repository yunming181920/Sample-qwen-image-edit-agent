"""Context-Aware Planning at three levels (paper §3.3).

  Information-level   identify the context gap; route each question to a grounding strategy
  Content-level       assemble grounded context into a detailed generation prompt
  Generation-level    allocate context across multi-image / multi-turn scenarios
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.qwen_client import QwenClient
from agent.state import (
    AgentState,
    ContextQuestion,
    GenerationContext,
    ImageRole,
    MemoryContext,
    ReasonContext,
    Route,
    Scenario,
    SearchContext,
    UserContext,
)

logger = logging.getLogger(__name__)


# =====================================================================
# Information-level Planning
# =====================================================================

INFO_PLANNING_SYSTEM = """\
You are the Information-level Planner of an image generation agent.

Given a user request, your job is to identify what context is MISSING and required
to produce a faithful, well-aligned image. For each missing-context item, raise ONE
explicit question, and route it to exactly one of:

  - "reason"          if the answer can be inferred via commonsense, logical, or visual reasoning
  - "web_search"      if the answer requires up-to-date or precise factual knowledge
                      (numbers, dates, current events, stock prices, named entities)
  - "image_search"    if the answer requires a visual reference (logos, character likenesses,
                      landmarks, IP entities that the renderer cannot generate from text alone)
  - "memory"          if the answer likely appeared in earlier conversation history or
                      the user's stated preferences
  - "none"            if no missing context is needed for this request

USER IMAGE CONTEXT (read this before routing):
  - When "User-uploaded image descriptions" is provided (i.e., not "(none)"), the user
    has supplied reference image(s) and the description tells you what is in them.
    You do NOT see the pixels — the description is your only source of visual context.
  - The user image supplies the SUBJECT. Do NOT raise image_search questions for
    entities already visible in it. Example: if the description says "a photo of a pet
    dog", do NOT image_search "what does a dog look like" — the renderer will use the
    user's photo directly.
  - Focus your questions on what is STILL missing: typically the ATTRIBUTE / STYLE /
    EDIT direction (e.g., "which art style to apply", "what new background", "what new
    outfit"), not subject identity.
  - Use the description to write sharper, more targeted questions: "which Van Gogh
    painting as the style reference?" beats "what does the user want?".
  - If the description shows MULTIPLE distinct subjects, you may still need an
    image_search for a named entity NOT present (e.g., user photo has a person, the
    request asks to add "Gojo" — that's still an image_search for Gojo as ATTRIBUTE).

For every image_search question you MUST also assign an `image_role`:

  - "subject"     the entity is the PRIMARY character/object being drawn or edited.
                  It will fill the renderer's source canvas (LoadImage node 5).
                  Examples: "TOTK Link", "Spiderman", "my pet dog".
  - "attribute"   the entity is a reference attribute to apply TO the subject —
                  an outfit, hairstyle, background scene, art style, or object-to-add.
                  It will fill an `__EXTRA_IMAGE_N__` slot.
                  Examples: "Uniqlo UT Gojo Satoru t-shirt", "Van Gogh's Starry Night",
                  "the lamp from the user's living room".
  - "none"        non-image_search questions.

Return JSON: {"questions": [{"question": str, "route": str, "rationale": str, "image_role": str}]}

Guidelines:
  - Be precise. "What is the closing price of AMZN on 2023-08-04?" beats "stock info?".
  - Prefer reasoning over search when the fact is well-known commonsense.

  --------------------------------------------------------------------------
  SEARCH VS. NO-SEARCH FRAMEWORK (applies to every scenario, incl. pure T2I)
  --------------------------------------------------------------------------
  Default action is "none" (no search). Raise at least one search question
  (web_search or image_search) ONLY when the prompt falls into one of the
  MUST-search categories below — otherwise the generated image is likely to
  "look right but get details wrong". Once the framework says search IS
  warranted, also apply the DECOMPOSE-FIRST rule further down.

  MUST search:
    A. Specific named entities / proper nouns
       - Real people / characters: "Taylor Swift at the Eiffel Tower",
         "Sun Wukong in cyberpunk style". The model may not know someone's
         current hairstyle or signature accessories, or may conflate
         different characters. → image_search for the likeness.
       - Specific landmarks / buildings with precise geometry: "I.M. Pei's
         geometric windows at Suzhou Museum", "Olympus Mons on Mars".
         Architecture / geology must be exact, not improvised. → image_search.
       - Specific products with strict industrial design: "Porsche 911 GT3
         RS front grille", "iPhone 15 Pro titanium frame", "Uniqlo UT Gojo
         Satoru t-shirt design". The model easily gets headlight shapes,
         button positions, proportions, or print artwork wrong. →
         image_search for that exact product.
    B. Strong time-sensitivity / news events
       - "2024 Paris Olympics purple track", "the latest SpaceX Starship
         explosion". Training data has a cutoff; the model doesn't know what
         happened yesterday or the latest livery. → web_search for facts,
         optionally image_search for current visuals.
    C. Cross-domain / obscure historical-cultural knowledge
       - "Ming Dynasty Wanli-era official robe patch patterns", "Aztec
         Quetzalcoatl sacrifice scene". Easy to mis-attribute dynasty or
         religious symbol (e.g., a Qing-era hat on a Ming figure). →
         web_search + image_search.
    D. Precise text / data visualization
       - "2023 Q4 earnings bar chart, revenue 12B, profit 1.5B". Image
         models are bad at arithmetic and tight layouts. → web_search for
         the numbers; the renderer needs literal digits in the prompt.

  MUST NOT search (route=none, empty questions list) — search adds latency,
  noise, and over-constrains the renderer:
    A. Pure style / art exploration
       - "cyberpunk neon street", "a coffee cup in Van Gogh's Starry Night
         brushstrokes", "minimalist white room". These are common in the
         training set; search results bring watermarks, low-res, and bad
         composition that pollute the prompt.
    B. Abstract / mood / atmosphere
       - "loneliness", "time passing made concrete", "dreamlike colors".
         Search engines return literal interpretations (sad faces) that
         constrain rather than help. Let the renderer improvise from text.
    C. Common-knowledge / basic objects
       - "an orange cat sleeping", "an apple on the grass". The model
         already handles these well; search only adds latency and cost.
    D. User explicitly asks for random / surprise
       - "give me a random fantasy creature", "imagine a future city". The
         user wants the model's hallucination / creativity; search anchors
         the result in reality and kills the surprise.

  --------------------------------------------------------------------------
  DECOMPOSE FIRST, THEN ROUTE (applies once the framework above says search
  IS needed)
  --------------------------------------------------------------------------
  List every distinct named visual entity in the request and emit ONE
  image_search question PER entity. Examples of entities that ALWAYS need
  their own image_search query:
    * Named characters from games/anime/movies ("TOTK Link", "Gojo Satoru",
      "Kingdom Hearts Sora") — each character gets its own query.
    * Branded products / collab items / specific clothing designs
      ("Uniqlo UT Gojo Satoru t-shirt", "Nike Air Jordan 1 Chicago") — the
      product gets its own query.
    * Logos, landmarks, packaging, posters, official artwork.
  A multi-entity edit (e.g., "character X wearing Y", "X redrawn in style
  of Y", "X holding Y") almost ALWAYS needs SEPARATE image_search queries —
  one query for X (the subject) and one for Y (the attribute/style/object).
  A single query will not return both, and the renderer cannot combine what
  it has not seen.

  ROLE EXAMPLES:
    "TOTK Link wearing Uniqlo Gojo t-shirt"
      → Q1 (image_search, role=subject)   "What does TOTK Link look like?"
      → Q2 (image_search, role=attribute) "What is the design of the Uniqlo Gojo t-shirt?"
    "Redraw my photo in Van Gogh's Starry Night style"
      → Q1 (image_search, role=attribute) "Visual reference of Van Gogh's Starry Night"
      (subject = user's photo; no image_search needed for it)
    "Spiderman"
      → Q1 (image_search, role=subject)   "What does Spiderman look like?"
    "Draw the Eiffel Tower at sunset"
      → Q1 (image_search, role=subject)   "Visual reference of the Eiffel Tower"
  - 0-6 questions is typical. Empty list is valid for fully-specified prompts.
  - "Fully-specified" means the prompt contains enough descriptive detail about
    subject, style, framing, and context that the renderer can produce it
    faithfully from text alone. A detailed 50+ word prompt describing a fashion
    photoshoot (subject, outfit, lighting, lens, color grading) is fully
    specified — return an empty questions list, not a list of nitpicks. The
    planner's job is to surface MISSING required context, not to invent
    optional refinements.
"""

INFO_PLANNING_USER_TMPL = """\
User request:
\"\"\"{prompt}\"\"\"

Reference images provided: {n_refs}
User-uploaded image descriptions: {image_description}
Conversation turn index: {turn}

Return the JSON object only.
"""


USER_IMAGE_DESCRIBE_SYSTEM = """\
You briefly describe what is visible in the user-uploaded reference image(s) for an \
image-editing agent. The description is fed to a downstream planner that does NOT see \
the pixels, so be concrete.

Focus on what matters for planning:
  - Subject: who/what is in the image (person, character, animal, object, landscape). \
If a named entity is recognizable (celebrity, known character, branded product), name it.
  - Count and position: how many subjects and their arrangement.
  - Distinguishing features: hair color, clothing, pose, expression, art style, \
background — anything an edit might want preserved or changed.
  - Literal text: quote any text visible in the image verbatim.

Do NOT speculate about intent or mood. Be concrete and image-actionable.

When multiple images are provided, label each one ("Image 1: ...", "Image 2: ...").

Return a single short paragraph (<= 120 words total).
"""


class InformationPlanner:
    def __init__(self, llm: QwenClient):
        self.llm = llm

    def plan(self, state: AgentState) -> List[ContextQuestion]:
        user_ctx = state.user_context

        # VLM-describe user-uploaded reference images before planning. The
        # planner LLM below is text-only at the call site — without this
        # step, "redraw my photo in Van Gogh style" leaves the planner blind
        # to whether the photo is a person, a landscape, or a still life,
        # so it can't decide what's actually missing. The description (or
        # an empty string) is fed both to the planner prompt and to the
        # trajectory for debugging.
        image_description = self._describe_user_images(user_ctx)

        user_text = INFO_PLANNING_USER_TMPL.format(
            prompt=user_ctx.prompt,
            n_refs=len(user_ctx.reference_images),
            image_description=image_description or "(none)",
            turn=user_ctx.conversation_turn,
        )
        data = self.llm.chat_json(
            system=INFO_PLANNING_SYSTEM,
            user=user_text,
            temperature=0.0,
            max_tokens=2048,
        )
        questions: List[ContextQuestion] = []
        for q in data.get("questions", []):
            try:
                route = Route(q.get("route", "none"))
            except ValueError:
                route = Route.NONE
            # image_role only meaningful for IMAGE_SEARCH; coerce otherwise.
            try:
                role = ImageRole(q.get("image_role", "none"))
            except ValueError:
                role = ImageRole.NONE
            if route != Route.IMAGE_SEARCH:
                role = ImageRole.NONE
            questions.append(
                ContextQuestion(
                    question=q.get("question", "").strip(),
                    route=route,
                    rationale=q.get("rationale", "").strip(),
                    image_role=role,
                )
            )
        questions = [q for q in questions if q.question]
        state.questions = questions
        state.trajectory.add(
            action="information_planning",
            description=f"raised {len(questions)} context questions",
            inputs={
                "user_prompt": user_ctx.prompt,
                "user_image_description": image_description,
            },
            outputs={"questions": [q.__dict__ for q in questions]},
        )
        logger.info(f"Information-level plan: {len(questions)} questions")
        return questions

    def _describe_user_images(self, user_ctx: UserContext) -> str:
        """VLM-describe user-uploaded reference images so the text-only
        planner LLM below has visual context. Returns "" when no usable
        images exist or the VLM call fails — the planner treats "(none)"
        as "no image context, plan from text alone".

        Filters to local-file references only. URLs would need a separate
        download step, and the rest of the pipeline (renderer, feedback
        evaluator) also assumes local paths.
        """
        local_refs: List[str] = []
        for r in user_ctx.reference_images or []:
            if not r:
                continue
            if r.startswith(("http://", "https://")):
                continue
            if Path(r).exists():
                local_refs.append(r)
        if not local_refs:
            return ""
        if not self.llm.enabled:
            logger.info("VLM disabled — skipping user image description for planner")
            return ""
        try:
            text = self.llm.chat_sync(
                system=USER_IMAGE_DESCRIBE_SYSTEM,
                prompt=(
                    f"User's edit request: {user_ctx.prompt}\n\n"
                    f"Describe what is visible in the uploaded image(s) so the "
                    f"planner can decide what context is still missing."
                ),
                images=local_refs,
                temperature=0.1,
                max_tokens=300,
            ).strip()
            if text:
                logger.info(
                    f"Described {len(local_refs)} user image(s) for planner: "
                    f"{len(text)} chars"
                )
            return text
        except Exception as e:
            logger.warning(f"user image description failed: {e}")
            return ""


# =====================================================================
# Content-level Planning
# =====================================================================

# =====================================================================
# Reference-anchored Content Planning (Path A)
# =====================================================================
#
# When the grounding phase produced usable reference images (image_paths),
# the renderer's job is a VISION task: read source image 1, read reference
# image 2, and combine them per a short action instruction. The text prompt
# should NOT re-describe what's already in the reference — describing the
# reference in text causes the model to follow two conflicting signals
# (visual + textual) and usually degrades the output.
#
# So instead of the long LLM-assembled paragraph, we classify the user's
# intent into one of a small set of action templates and emit a ~20-token
# instruction. The reference images do the rest.

INTENT_CLASSIFIER_SYSTEM = """\
You classify the intent of an image-edit request that has reference images available.

Pick exactly one label:
  - clothes_swap       the user wants the subject in image 1 to wear the outfit / garment
                       shown in a reference image
  - style_transfer     the user wants image 1 redrawn in the art style / medium of a
                       reference image, with subject and composition preserved
  - background_swap    the user wants the background / environment of image 1 replaced
                       with the scene shown in a reference image
  - hair_makeup_swap   the user wants the subject's hair, makeup, or accessories in image 1
                       replaced with those shown in a reference image
  - object_add         the user wants a specific object shown in a reference image added
                       into image 1
  - generic            none of the above; fall back to a generic "use as reference" instruction

Return JSON: {"intent": str}
"""

# Canonical Qwen-Image-Edit-2511 prompt patterns.
#
# Sources:
#   - NextDiffusion "Consistent Outfit Changes with Multi Qwen Image Edit 2511"
#     https://www.nextdiffusion.ai/tutorials/consistent-outfit-changes-with-multi-qwen-image-edit-2511-in-comfyui
#   - ComfyUI official 2511 docs
#     https://docs.comfy.org/tutorials/image/qwen/qwen-image-edit-2511
#   - Stable Diffusion Art "Qwen Image Edit: Multiple-image workflow"
#     https://stable-diffusion-art.com/qwen-image-edit-multiple-images/
#
# Key conventions:
#   1. The model edits image 1 (latent is initialized from it via VAEEncode),
#      so it is *already* biased toward preserving image 1's identity,
#      layout, and background. Do NOT spell out "keep face/pose/background
#      unchanged" — that reads as conflicting guidance and confuses the
#      sampler (we tried; it made things worse).
#   2. The role of image 2 is conveyed by the verb ("change ... to ...",
#      "redraw ... in ..."). One short sentence is the canonical form.
#   3. Negative prompts in flow-matching edit models have weak effect
#      compared to SD-style CFG. Keep them to quality terms only.
INTENT_ACTION_TEMPLATES: Dict[str, str] = {
    "clothes_swap":     "Change the outfit of image 1 to the outfit in image 2.",
    "style_transfer":   "Redraw image 1 in the art style of image 2.",
    "background_swap":  "Change the background of image 1 to the background in image 2.",
    "hair_makeup_swap": "Change the hairstyle of image 1 to the hairstyle in image 2.",
    "object_add":       "Add the object from image 2 into image 1.",
    "generic":          "Edit image 1 using image 2 as the reference.",
}

# Quality-only negative prompts. Identity-bleed blockers were trimmed because
# (a) they had no measurable effect on a flow-matching sampler and (b) heavy
# "no second person / no different face" negatives seemed to over-suppress
# and produce artefacts. If character pollution persists, the real fix is
# upstream — pick a reference image that doesn't contain a face.
INTENT_NEGATIVE_PROMPTS: Dict[str, str] = {
    "clothes_swap":     "blurry, lowres, deformed hands, extra fingers, watermark, text",
    "style_transfer":   "blurry, lowres, deformed hands, extra fingers, watermark, text",
    "background_swap":  "blurry, lowres, deformed hands, extra fingers, watermark, text",
    "hair_makeup_swap": "blurry, lowres, deformed hands, extra fingers, watermark, text",
    "object_add":       "blurry, lowres, deformed hands, extra fingers, watermark, text",
    "generic":          "blurry, lowres, deformed hands, extra fingers, watermark, text",
}


CONTENT_PLANNING_SYSTEM = """\
You are the Content-level Planner of an image generation agent.

Inputs:
  - The original user request.
  - Grounded context fragments from reasoning, web search, image search, memory, and feedback.

Goal: assemble ALL of these into ONE polished, detailed generation prompt that the
renderer (Qwen-Image-Edit) can execute. The output must explicitly specify:

  - Subject:        the main entity / entities (with attributes)
  - Layout:         spatial arrangement, count, positions, alignment
  - Style:          art direction, medium, lighting, color palette
  - Text elements:  any literal text strings that must appear in the image (use quotes)

Rules:
  - Be concrete. Don't say "include the company logo" — say "place the ACME logo top-left".
  - Preserve every literal number, date, and quoted text from the grounded context exactly.
  - When reference images exist, mention them by role: "use image 1 as the style reference".
  - The result should be ONE generation prompt (paragraph form), not a JSON object.
  - Also emit a one-line negative_prompt to suppress common failure modes.

Return JSON: {"prompt": str, "negative_prompt": str}
"""

CONTENT_PLANNING_USER_TMPL = """\
Original user request:
\"\"\"{prompt}\"\"\"

Reference images: {n_refs}

Reasoning context:
{reason}

Web search context:
{web}

Image search references:
{image_refs}

Memory context:
{memory}

Feedback context (from prior round, if any):
{feedback}

Return the JSON object only.
"""


class ContentPlanner:
    def __init__(self, llm: QwenClient):
        self.llm = llm

    def assemble(self, state: AgentState, feedback_summary: str = "") -> GenerationContext:
        # Path A (edit scenarios): when there is at least one reference image
        # available — either from search grounding OR uploaded by the user —
        # the renderer's job is vision-led. Bypass the long LLM paragraph and
        # emit a short action instruction so the text doesn't compete with
        # the visual reference.
        #
        # Path B (pure T2I): no references at all → long-form LLM assembler.
        has_any_ref = bool(state.search.image_paths) or bool(
            state.user_context.reference_images
        )
        if state.scenario != Scenario.TEXT_TO_IMAGE and has_any_ref:
            return self._assemble_with_refs(state, feedback_summary=feedback_summary)
        return self._assemble_text_only(state, feedback_summary=feedback_summary)

    def _assemble_with_refs(
        self, state: AgentState, feedback_summary: str = ""
    ) -> GenerationContext:
        """Reference-anchored path: classify intent, emit a short action template.

        The prompt handed to the renderer is short on purpose. When the visual
        reference is already in image 2, describing it again in text gives the
        model two conflicting signals (visual + textual) and the result is
        usually worse, not better. The renderer (Qwen-Image-Edit-Plus) reads
        the reference pixels directly; the text just says *how* to combine.
        """
        user_ctx = state.user_context

        # On feedback rounds we keep the same template (the reference hasn't
        # changed); only the negative_prompt gets amended below.
        if feedback_summary:
            # Carry the previous prompt forward and let the feedback drive a
            # small negative_prompt tweak rather than rewriting the instruction.
            prev = state.generation.final_prompt if state.generation else ""
            if prev:
                gen = GenerationContext(
                    final_prompt=prev,
                    negative_prompt=f"{state.generation.negative_prompt if state.generation else ''} {feedback_summary}".strip(),
                    reference_images=list(user_ctx.reference_images),
                    extra={
                        "intent": "feedback_carry",
                        "questions_raised": [q.question for q in state.questions],
                        "feedback_round": len(state.feedback_rounds),
                    },
                )
                state.generation = gen
                state.current_prompt = gen.final_prompt
                state.trajectory.add(
                    action="content_planning.refs.feedback_carry",
                    description="kept short action prompt; appended feedback to negative_prompt",
                    inputs={"feedback_summary": feedback_summary},
                    outputs={"prompt": gen.final_prompt, "negative_prompt": gen.negative_prompt},
                )
                logger.info(
                    f"Content-level plan (refs, feedback carry) — "
                    f"prompt kept at {len(gen.final_prompt)} chars"
                )
                return gen

        intent = self._classify_intent(user_ctx.prompt)
        action = INTENT_ACTION_TEMPLATES.get(intent, INTENT_ACTION_TEMPLATES["generic"])
        # Per-intent negative prompt — see INTENT_NEGATIVE_PROMPTS docstring
        # for why clothes_swap / hair_makeup_swap need identity-bleed blockers.
        default_negative = INTENT_NEGATIVE_PROMPTS.get(intent, INTENT_NEGATIVE_PROMPTS["generic"])
        negative = user_ctx.negative_prompt or default_negative

        gen = GenerationContext(
            final_prompt=action,
            negative_prompt=negative,
            reference_images=list(user_ctx.reference_images),
            extra={
                "intent": intent,
                "n_refs": len(state.search.image_paths),
                "questions_raised": [q.question for q in state.questions],
                "feedback_round": len(state.feedback_rounds),
            },
        )
        state.generation = gen
        state.current_prompt = gen.final_prompt
        state.trajectory.add(
            action="content_planning.refs",
            description=f'intent="{intent}" -> short action prompt ({len(action)} chars)',
            inputs={"user_prompt": user_ctx.prompt, "n_refs": len(state.search.image_paths)},
            outputs={"intent": intent, "prompt": action, "negative_prompt": negative},
        )
        logger.info(
            f"Content-level plan (refs path): intent={intent}, "
            f"prompt={len(action)} chars ({len(state.search.image_paths)} refs)"
        )
        return gen

    def _classify_intent(self, user_prompt: str) -> str:
        """Classify user intent into one of INTENT_ACTION_TEMPLATES.

        Falls back to 'generic' on any error so we always have a usable prompt.
        """
        try:
            data = self.llm.chat_json(
                system=INTENT_CLASSIFIER_SYSTEM,
                user=user_prompt,
                temperature=0.0,
                max_tokens=64,
            )
            intent = (data.get("intent") or "").strip().lower()
            if intent in INTENT_ACTION_TEMPLATES:
                return intent
            logger.warning(f"intent classifier returned unknown label {intent!r}; using generic")
            return "generic"
        except Exception as e:
            logger.warning(f"intent classification failed ({e}); using generic")
            return "generic"

    def _assemble_text_only(
        self, state: AgentState, feedback_summary: str = ""
    ) -> GenerationContext:
        """Original detailed-assembler path, used when no reference images exist."""
        user_ctx = state.user_context
        user_text = CONTENT_PLANNING_USER_TMPL.format(
            prompt=user_ctx.prompt,
            n_refs=len(user_ctx.reference_images),
            reason=_format_reason(state.reason),
            web=_format_search(state.search),
            image_refs=_format_image_refs(state.search),
            memory=_format_memory(state.memory),
            feedback=feedback_summary or "(none)",
        )
        data = self.llm.chat_json(
            system=CONTENT_PLANNING_SYSTEM,
            user=user_text,
            temperature=0.2,
            max_tokens=1500,
        )
        gen = GenerationContext(
            final_prompt=data.get("prompt", user_ctx.prompt).strip(),
            negative_prompt=(data.get("negative_prompt", "") or user_ctx.negative_prompt).strip(),
            reference_images=list(user_ctx.reference_images),
            extra={
                "questions_raised": [q.question for q in state.questions],
                "feedback_round": len(state.feedback_rounds),
            },
        )
        state.generation = gen
        state.current_prompt = gen.final_prompt
        state.trajectory.add(
            action="content_planning.text_only",
            description="assembled grounded context into detailed prompt (no refs)",
            inputs={"feedback_summary": feedback_summary},
            outputs={"prompt": gen.final_prompt, "negative_prompt": gen.negative_prompt},
        )
        logger.info(f"Content-level plan (text-only path) ready ({len(gen.final_prompt)} chars)")
        return gen


# =====================================================================
# Generation-level Planning
# =====================================================================

GENLEVEL_PLANNING_SYSTEM = """\
You are the Generation-level Planner of an image generation agent.

You decide how to allocate generation context across multiple images and multiple
conversation turns. For single-image single-turn requests, output a trivial plan.

Modes for multi-image:
  - "parallel"    images are independent and can be generated simultaneously
  - "sequential"  image N depends on the output of image N-1
  - "hybrid"      mix of the above

For multi-turn: select which pieces of memory/history to carry forward to avoid
context explosion.

Return JSON: {"mode": str, "plan": [{"image_index": int, "depends_on": [int], "prompt": str, "carry_context": [str]}]}
"""

GENLEVEL_PLANNING_USER_TMPL = """\
User request: {prompt}

Number of target images: {n_images}
Conversation turn: {turn}

Assembled final prompt for image 1:
\"\"\"{final_prompt}\"\"\"

Memory summary available:
{memory_summary}

Return the JSON object only.
"""


class GenerationPlanner:
    """Currently only used to record the plan; multi-image allocation is a thin
    wrapper that defers to ContentPlanner for the single-image case. Real
    multi-image orchestration would extend this."""

    def __init__(self, llm: QwenClient):
        self.llm = llm

    def plan(
        self,
        state: AgentState,
        n_images: int = 1,
    ) -> List[Dict[str, Any]]:
        user_ctx = state.user_context
        if n_images <= 1 and user_ctx.conversation_turn == 0:
            # Trivial fast path.
            plan = [{
                "image_index": 0,
                "depends_on": [],
                "prompt": state.current_prompt,
                "carry_context": [],
            }]
            state.trajectory.add(
                action="generation_planning",
                description="single-image, single-turn — trivial plan",
                outputs={"plan": plan},
            )
            return plan

        memory_summary = _format_memory(state.memory)
        user_text = GENLEVEL_PLANNING_USER_TMPL.format(
            prompt=user_ctx.prompt,
            n_images=n_images,
            turn=user_ctx.conversation_turn,
            final_prompt=state.current_prompt,
            memory_summary=memory_summary or "(none)",
        )
        data = self.llm.chat_json(
            system=GENLEVEL_PLANNING_SYSTEM,
            user=user_text,
            temperature=0.1,
            max_tokens=1500,
        )
        plan = data.get("plan", []) or []
        state.trajectory.add(
            action="generation_planning",
            description=f"mode={data.get('mode', 'parallel')} n_images={n_images}",
            outputs={"mode": data.get("mode"), "plan": plan},
        )
        return plan


# ----------------------------------------------------------------------
# Formatters used by Content-level Planning
# ----------------------------------------------------------------------

def _format_reason(r: ReasonContext) -> str:
    parts = []
    if r.commonsense:
        parts.append("commonsense: " + " | ".join(r.commonsense))
    if r.logical:
        parts.append("logical: " + " | ".join(r.logical))
    if r.visual:
        parts.append("visual: " + " | ".join(r.visual))
    return "\n".join(parts) if parts else "(none)"


def _format_search(s: SearchContext) -> str:
    if not s.web_summaries:
        return "(none)"
    return "\n".join(f"- {x}" for x in s.web_summaries)


def _format_image_refs(s: SearchContext) -> str:
    if not s.image_refs:
        return "(none)"
    return "\n".join(f"- {x}" for x in s.image_refs)


def _format_memory(m: MemoryContext) -> str:
    parts = []
    if m.history_snippets:
        parts.append("history: " + " | ".join(m.history_snippets))
    if m.kb_excerpts:
        parts.append("kb: " + json.dumps(m.kb_excerpts, ensure_ascii=False))
    return "\n".join(parts) if parts else "(none)"
