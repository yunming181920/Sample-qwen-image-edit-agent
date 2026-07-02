"""Qwen-Image-Agent: an agentic image generation/editing framework.

Architecture (mirrors arXiv:2606.26907):
    UserContext
        -> Information-level Planning  (identify context gap, route questions)
        -> Context Grounding          (reason / search / memory / feedback)
        -> Content-level Planning     (assemble + rewrite into detailed prompt)
        -> Generation                 (ComfyUI Qwen-Image-Edit)
        -> Feedback Loop              (VLM checklist evaluation, up to N rounds)
        -> Generation-level Planning  (multi-image / multi-turn allocation)
"""
from agent.core import QwenImageAgent
from agent.state import UserContext, GenerationContext, Trajectory, AgentState

__all__ = [
    "QwenImageAgent",
    "UserContext",
    "GenerationContext",
    "Trajectory",
    "AgentState",
]
