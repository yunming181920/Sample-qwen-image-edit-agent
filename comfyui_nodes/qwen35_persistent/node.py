"""Qwen35Persistent — ComfyUI node forwarding to the agent-owned llama-server.

The llama-server subprocess is no longer spawned by ComfyUI; the agent
process owns it (see agent/vlm_server.py). This node just forwards the
call over HTTP to whatever's running at QWEN35_HOST:QWEN35_PORT. If the
server isn't up, the HTTP request fails with a clear connection error
telling the caller to start it via VLMServer.ensure_running().

Text-only when `image` is None; multimodal when an IMAGE is wired in.

Two ways to drive the node:

  1. Single-turn: leave `messages_json` empty, fill `system_prompt` + `user_prompt`.
     Backwards-compatible with workflows that predate multi-turn support.
  2. Multi-turn: pass a JSON-encoded list of {role, content} dicts via
     `messages_json`. When non-empty, this OVERRIDES system_prompt + user_prompt
     and is sent straight to llama-server's /v1/chat/completions as the
     `messages` array.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from .server import Qwen35HTTPClient

log = logging.getLogger("qwen35_persistent")


class Qwen35Persistent:
    """Qwen3.5 inference via the agent-owned llama-server (HTTP forward only)."""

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
                "image": ("IMAGE", {"tooltip": "Optional image for vision tasks"}),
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
        server = Qwen35HTTPClient.instance()
        images: list = []
        if image is not None:
            # ComfyUI IMAGE tensors can be batched [N,H,W,C]. A batch is the
            # standard way to pass multiple images to one node. Split it into
            # a list of single-image tensors so each one becomes its own
            # image_url entry in the OpenAI vision payload.
            try:
                import torch  # type: ignore
                if isinstance(image, torch.Tensor) and image.dim() == 4 and image.shape[0] > 1:
                    images = [image[i] for i in range(image.shape[0])]
                else:
                    images = [image]
            except ImportError:
                images = [image]

        # Multi-turn path: parse the messages JSON and bypass system_prompt/user_prompt.
        # We accept the substitution token pre-resolution (empty string) as "no override".
        messages_payload: list[dict] = []
        if messages_json and messages_json.strip():
            try:
                parsed = json.loads(messages_json)
            except json.JSONDecodeError as e:
                log.warning(
                    "messages_json provided but not valid JSON (%s); "
                    "falling back to single-turn system+user", e
                )
                parsed = None
            if isinstance(parsed, list):
                messages_payload = [
                    m for m in parsed
                    if isinstance(m, dict) and "role" in m and "content" in m
                ]

        if messages_payload:
            text = server.chat_messages(
                messages=messages_payload,
                images=images,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
            )
        else:
            text = server.chat(
                system=system_prompt,
                user=user_prompt,
                images=images,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
            )
        return (text,)


NODE_CLASS_MAPPINGS = {"Qwen35Persistent": Qwen35Persistent}
NODE_DISPLAY_NAME_MAPPINGS = {"Qwen35Persistent": "Qwen 3.5 (Persistent Server)"}
