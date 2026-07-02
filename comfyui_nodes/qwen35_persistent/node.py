"""Qwen35Persistent — ComfyUI node exposing the persistent llama-server.

First call starts the subprocess (~30-60s model load); subsequent calls reuse
the loaded model (~3s each). Text-only when `image` is None; multimodal when
an IMAGE is wired in.
"""

from __future__ import annotations

from typing import Any, Optional

from .server import PersistentServer


class Qwen35Persistent:
    """Qwen3.5 inference via a persistent llama-server subprocess."""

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
    ) -> tuple:
        server = PersistentServer.instance()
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
