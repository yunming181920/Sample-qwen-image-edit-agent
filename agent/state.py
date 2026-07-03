"""Dataclasses representing agent state and the trajectory of actions.

Mirrors §3.1 of the paper: the agent maintains state s_t = (c_t, O_{t-1})
where c_t is the partial generation context under construction and O_{t-1}
is the set of accumulated observations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class Route(str, Enum):
    """Where a missing-context question should be routed."""
    REASON = "reason"
    WEB_SEARCH = "web_search"
    IMAGE_SEARCH = "image_search"
    MEMORY = "memory"
    NONE = "none"           # nothing missing


class Scenario(str, Enum):
    """What kind of task the user is asking for.

    Determined after Information-level planning by `classify_scenario`
    in agent.core. Drives workflow selection, image routing, and which
    content-planning path fires.

    TEXT_TO_IMAGE         user gave only text, no specific named visual entities
                          requiring search → generate from scratch.
    EDIT_WITH_USER_IMAGE  user gave prompt + image(s) → edit the user's image;
                          the agent may still search the web for material.
    SMART_TEXT_TO_EDIT    user gave only text, but the prompt references specific
                          named entities (characters, branded products) that the
                          renderer cannot draw from text alone → agent must
                          search for them, then perform a 1-image or 2-image edit.
    """
    TEXT_TO_IMAGE = "text_to_image"
    EDIT_WITH_USER_IMAGE = "edit_with_user_image"
    SMART_TEXT_TO_EDIT = "smart_text_to_edit"


class ImageRole(str, Enum):
    """Role of an image_search question's reference image in the edit.

    SUBJECT   the primary character/object being drawn or edited — fills
              LoadImage node 5 (the source canvas).
    ATTRIBUTE a reference attribute to apply TO the subject (outfit, hairstyle,
              background, art style, object-to-add) — fills __EXTRA_IMAGE_N__.
    NONE      non-image_search questions, or image_search questions whose
              role is ambiguous.
    """
    SUBJECT = "subject"
    ATTRIBUTE = "attribute"
    NONE = "none"


@dataclass
class UserContext:
    """The raw user request — what the paper calls c_u."""
    prompt: str
    reference_images: List[str] = field(default_factory=list)   # local paths or URLs
    user_id: str = "default"
    conversation_turn: int = 0
    negative_prompt: str = ""
    seed: Optional[int] = None
    steps: int = 4              # Qwen-Image-Edit-2511-Lightning-4steps default
    cfg: float = 1.0            # Lightning 4-step distilled recipe


@dataclass
class ContextQuestion:
    """A single missing-context question identified at Information-level."""
    question: str
    route: Route
    rationale: str = ""
    # Only meaningful when route == IMAGE_SEARCH. Set by InformationPlanner
    # via LLM. SUBJECT → fills the source canvas (LoadImage node 5);
    # ATTRIBUTE → fills an __EXTRA_IMAGE_N__ slot.
    image_role: ImageRole = ImageRole.NONE


@dataclass
class ReasonContext:
    """Outputs of grounding via reason."""
    commonsense: List[str] = field(default_factory=list)
    logical: List[str] = field(default_factory=list)
    visual: List[str] = field(default_factory=list)   # empty when VLM disabled


@dataclass
class SearchContext:
    """Outputs of grounding via search."""
    web_summaries: List[str] = field(default_factory=list)
    image_refs: List[str] = field(default_factory=list)   # URLs of selected images
    # Local file paths of the top reference images downloaded for multi-image
    # generation. Empty when no image search ran, when VLM rerank rejected all
    # candidates, or when downloads failed. The renderer checks this list to
    # decide between the single-image and multi-image workflow templates.
    #
    # Order: subject first (if any), then attribute(s). For ST2E scenarios
    # the renderer reads `images_by_role` directly to route each image to
    # the right LoadImage slot.
    image_paths: List[str] = field(default_factory=list)
    # Per-question best image path, keyed by the originating ContextQuestion.
    # Populated by SearchGrounding.ground() during per-question rerank.
    images_by_question: Dict[str, str] = field(default_factory=dict)
    # Role-keyed map: {"subject": path, "attribute": path}. Drives ST2E routing
    # in core.run(). When a question has image_role=NONE it falls back to
    # appearing only in image_paths, not here.
    images_by_role: Dict[str, str] = field(default_factory=dict)


@dataclass
class MemoryContext:
    """Outputs of grounding via memory."""
    history_snippets: List[str] = field(default_factory=list)
    user_profile: Dict[str, str] = field(default_factory=dict)
    kb_excerpts: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FeedbackItem:
    """A single checklist evaluation result from a feedback round."""
    checklist_item: str
    passed: bool
    note: str = ""


@dataclass
class FeedbackContext:
    """Outputs of grounding via feedback (one round)."""
    round_index: int
    checklist: List[str] = field(default_factory=list)
    items: List[FeedbackItem] = field(default_factory=list)
    summary: str = ""


@dataclass
class GenerationContext:
    """The complete c_g that is handed to the renderer."""
    final_prompt: str = ""
    negative_prompt: str = ""
    reference_images: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectoryStep:
    """A single (action, observation) pair recorded for traceability."""
    step_index: int
    action: str                                  # e.g. "information_planning", "grounding.web_search"
    description: str = ""
    inputs: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def __repr__(self) -> str:
        return f"[{self.step_index:02d}] {self.action}: {self.description}"


@dataclass
class Trajectory:
    """τ = {(s_t, a_t, o_t)}. We store just (a_t, o_t) and reconstruct state on demand."""
    steps: List[TrajectoryStep] = field(default_factory=list)

    def add(self, action: str, description: str = "", **fields) -> TrajectoryStep:
        step = TrajectoryStep(
            step_index=len(self.steps),
            action=action,
            description=description,
            inputs=fields.get("inputs", {}),
            outputs=fields.get("outputs", {}),
        )
        self.steps.append(step)
        return step


@dataclass
class AgentState:
    """Convenience container carrying the live state across modules."""
    user_context: UserContext
    questions: List[ContextQuestion] = field(default_factory=list)
    # Set by `classify_scenario` in core.run() right after InformationPlanner
    # finishes. Read by ContentPlanner.assemble() and the render-router in
    # core.run() to pick the workflow + image routing.
    scenario: Optional[Scenario] = None
    reason: ReasonContext = field(default_factory=ReasonContext)
    search: SearchContext = field(default_factory=SearchContext)
    memory: MemoryContext = field(default_factory=MemoryContext)
    feedback_rounds: List[FeedbackContext] = field(default_factory=list)
    generation: GenerationContext = field(default_factory=GenerationContext)
    trajectory: Trajectory = field(default_factory=Trajectory)

    # Working copy of the assembled generation prompt; updated across feedback rounds.
    current_prompt: str = ""
    last_image_path: Optional[str] = None
