"""Qwen35Native — ComfyUI node wrapping Qwen35Manager (in-process transformers).

Same INPUT_TYPES shape as the old Qwen35Persistent node so workflows only
need to swap the `class_type`. The node itself is a thin pass-through: it
parses `messages_json` (multi-turn) or falls back to system+user (single-
turn), then calls Qwen35Manager.instance().generate().

The agent is responsible for calling /qwen35_native/to_cuda before this
node executes and /qwen35_native/to_cpu after — see __init__.py for routes.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from .manager import Qwen35Manager

log = logging.getLogger("qwen35_native_node")


class Qwen35Native:
    """Qwen3.5 inference via in-process transformers (no subprocess)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "system_prompt": ("STRING", {"default": "", "multiline": True}),
                "user_prompt": ("STRING", {"default": "", "multiline": True}),
                "max_tokens": ("INT", {"default": 1024, "min": 64, "max": 32768}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05}),
                "top_k": ("INT", {"default": 20, "min": 1, "max": 100}),
                "repeat_penalty": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Optional image (or batch) for vision tasks"}),
                "messages_json": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": (
                            "JSON-encoded OpenAI-style messages list for multi-turn chat. "
                            "When non-empty, overrides system_prompt + user_prompt."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "process"
    CATEGORY = "Qwen3.5"

    def process(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repeat_penalty: float,
        enable_thinking: bool,
        image: Optional[Any] = None,
        messages_json: str = "",
    ) -> tuple:
        mgr = Qwen35Manager.instance()

        # Multi-turn path: caller supplied a messages list.
        messages: list[dict] = []
        if messages_json and messages_json.strip():
            try:
                parsed = json.loads(messages_json)
            except json.JSONDecodeError as e:
                log.warning("messages_json invalid (%s); falling back to single-turn", e)
                parsed = None
            if isinstance(parsed, list):
                messages = [
                    m for m in parsed
                    if isinstance(m, dict) and "role" in m and "content" in m
                ]

        if not messages:
            messages = [
                {"role": "system", "content": (system_prompt or "").strip()},
                {"role": "user", "content": user_prompt or ""},
            ]

        # ComfyUI IMAGE tensors can be batched [N,H,W,C]; split into a list
        # so each frame becomes its own image entry in the user turn.
        images: list = []
        if image is not None:
            try:
                import torch  # type: ignore
                if isinstance(image, torch.Tensor) and image.dim() == 4 and image.shape[0] > 1:
                    images = [image[i] for i in range(image.shape[0])]
                else:
                    images = [image]
            except ImportError:
                images = [image]

        # Wire `enable_thinking` straight into the chat template. Qwen3.5's
        # default is thinking ON, which doubles response time and prepends a
        # <think> block to every output — wrong for structured JSON paths
        # (planner / grounding) where we want the model to answer directly.
        text = mgr.generate(
            messages=messages,
            images=images or None,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            enable_thinking=enable_thinking,
        )
        return (text,)


NODE_CLASS_MAPPINGS = {"Qwen35Native": Qwen35Native}
NODE_DISPLAY_NAME_MAPPINGS = {"Qwen35Native": "Qwen 3.5 4B (Native BF16)"}
