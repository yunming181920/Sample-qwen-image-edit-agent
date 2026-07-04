"""Qwen35HTTPClient — ComfyUI-side HTTP client for llama-server.

Architecture change (2026-07): this used to be `PersistentServer`, which
spawned llama-server as a child of the ComfyUI process. The subprocess
lifecycle has moved to the agent process (`agent/vlm_server.py`). What's
left here is a thin HTTP client: read QWEN35_HOST/QWEN35_PORT, talk to
whatever llama-server the agent has spawned at that endpoint.

If you call this node and the agent hasn't started llama-server yet (or
has offloaded it), the HTTP request fails with a connection error. The
agent is responsible for calling `VLMServer.ensure_running()` before
each VLM/LLM call.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import httpx

log = logging.getLogger("qwen35_http")

DEFAULT_PORT = 8082
DEFAULT_HOST = "127.0.0.1"

ImageInput = Union[str, bytes, Path, Any]


class Qwen35HTTPClient:
    """Talks to a llama-server that someone else (the agent) owns.

    Singleton per ComfyUI process. Holds no subprocess state — just the
    host/port pair and an httpx session.
    """

    _instance: Optional["Qwen35HTTPClient"] = None

    @classmethod
    def instance(cls) -> "Qwen35HTTPClient":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self.host = os.getenv("QWEN35_HOST", DEFAULT_HOST)
        self.port = int(os.getenv("QWEN35_PORT", str(DEFAULT_PORT)))

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def chat(
        self,
        system: str,
        user: str,
        images: Sequence[ImageInput] = (),
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repeat_penalty: float = 1.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
    ) -> str:
        """Single-turn convenience wrapper around chat_messages()."""
        messages = [
            {"role": "system", "content": (system or "").strip()},
            {"role": "user", "content": user or ""},
        ]
        return self.chat_messages(
            messages=messages,
            images=images,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )

    def chat_messages(
        self,
        messages: Sequence[dict],
        images: Sequence[ImageInput] = (),
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repeat_penalty: float = 1.0,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
    ) -> str:
        """Multi-turn entry: pass a full message list straight to llama-server.

        - `messages` is an OpenAI-style list of {role, content} dicts. The
          last message should normally be role=user.
        - `images`, when provided, are attached to the LAST user message as
          image_url entries (vision). They override any string content of
          that last user message with a multimodal content list.
        - Reasoning control: when enable_thinking is False we prepend
          "/no_think" to the last user text; "/think" otherwise.
        """
        if not messages:
            raise ValueError("chat_messages requires a non-empty messages list")

        # Defensive copy so we don't mutate caller's list.
        msgs = [dict(m) for m in messages]

        think_prefix = "/think" if enable_thinking else "/no_think"
        last_user_idx = None
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i].get("role") == "user":
                last_user_idx = i
                break
        if last_user_idx is not None:
            user_text = msgs[last_user_idx].get("content")
            if isinstance(user_text, str):
                user_text = f"{think_prefix}\n{user_text}" if user_text else think_prefix
            else:
                user_text = user_text or ""

            if images:
                content: list = []
                if isinstance(user_text, str):
                    if user_text:
                        content.append({"type": "text", "text": user_text})
                elif isinstance(user_text, list):
                    content.extend(user_text)
                for img in images:
                    content.append(
                        {"type": "image_url", "image_url": {"url": _to_data_url(img)}}
                    )
                msgs[last_user_idx]["content"] = content
            else:
                msgs[last_user_idx]["content"] = user_text

        payload: dict[str, Any] = {
            "model": "qwen3.5",
            "messages": msgs,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repeat_penalty": float(repeat_penalty),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        try:
            r = httpx.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=300,
            )
            r.raise_for_status()
            data = r.json()
        except httpx.ConnectError as e:
            raise RuntimeError(
                f"llama-server not reachable at {self.base_url} "
                f"(agent must spawn it via VLMServer.ensure_running()): {e}"
            ) from e

        msg = data["choices"][0]["message"]
        text = msg.get("content") or msg.get("reasoning_content") or ""
        return text.strip()


# Backwards-compat alias — keeps old imports (`from .server import PersistentServer`)
# working. New code should use Qwen35HTTPClient.
PersistentServer = Qwen35HTTPClient


# ----------------------------------------------------------------------
# Image encoding helpers — accept str path / bytes / ComfyUI tensor
# ----------------------------------------------------------------------


def _to_data_url(image: ImageInput) -> str:
    if isinstance(image, str):
        if image.startswith(("http://", "https://", "data:")):
            return image
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image}")
        mime = _guess_mime(path.suffix)
        b64 = base64.b64encode(path.read_bytes()).decode()
        return f"data:{mime};base64,{b64}"
    if isinstance(image, (bytes, bytearray)):
        b64 = base64.b64encode(image).decode()
        return f"data:image/png;base64,{b64}"
    if isinstance(image, Path):
        mime = _guess_mime(image.suffix)
        b64 = base64.b64encode(image.read_bytes()).decode()
        return f"data:{mime};base64,{b64}"
    # ComfyUI IMAGE tensor: [B, H, W, C] float in [0, 1]
    try:
        import torch  # type: ignore
        if isinstance(image, torch.Tensor):
            return _tensor_to_data_url(image)
    except ImportError:
        pass
    raise TypeError(f"Unsupported image input: {type(image)}")


def _tensor_to_data_url(tensor: Any) -> str:
    """Convert a ComfyUI IMAGE tensor (B,H,W,C or H,W,C, float [0,1]) to a PNG data URL."""
    from PIL import Image  # type: ignore
    import numpy as np  # type: ignore

    arr = tensor.cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
    arr = (arr * 255).clip(0, 255).astype("uint8")
    pil = Image.fromarray(arr)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def _guess_mime(suffix: str) -> str:
    suffix = suffix.lower().lstrip(".")
    return {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "gif": "image/gif",
    }.get(suffix, "image/png")
