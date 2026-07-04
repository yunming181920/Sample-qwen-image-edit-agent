"""PersistentServer — process-wide singleton managing a llama-server subprocess.

Lifecycle:
  ensure_running()   lazy-start on first chat() call; reuse thereafter
  chat()             OpenAI-compatible /v1/chat/completions over HTTP
  stop()             SIGTERM at ComfyUI exit via atexit

Configuration is read from os.environ so the ComfyUI process can pick it up
directly (ComfyUI does not import our project's config.py):

  QWEN35_LLBIN          path to llama-server binary
  QWEN35_MODEL          path to Qwen3.5 GGUF
  QWEN35_MMPROJ         path to mmproj projector weights
  QWEN35_HOST           bind host (default 127.0.0.1)
  QWEN35_PORT           HTTP port (default 8082, avoids 8188=ComfyUI, 8080=legacy)
  QWEN35_NGL            GPU layers (-ngl, default 99)
  QWEN35_CTX            context size (-c, default 8192)
  QWEN35_START_TIMEOUT  health-probe timeout in seconds (default 180)
"""

from __future__ import annotations

import atexit
import base64
import io
import logging
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import httpx

log = logging.getLogger("qwen35_persistent")

DEFAULT_LLBIN = "/home/user/github/llama.cpp/build/bin/llama-server"
DEFAULT_MODEL = "/home/user/github/ComfyUI/models/LLM/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_MMPROJ = "/home/user/github/ComfyUI/models/LLM/Qwen3.5-9B-GGUF/mmproj-BF16.gguf"
DEFAULT_PORT = 8082
DEFAULT_HOST = "127.0.0.1"
DEFAULT_NGL = 99
DEFAULT_CTX = 8192
DEFAULT_START_TIMEOUT = 180

ImageInput = Union[str, bytes, Path, Any]


class PersistentServer:
    """Single-process manager for a local llama-server instance."""

    _instance: Optional["PersistentServer"] = None
    _singleton_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "PersistentServer":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        self.bin_path = os.getenv("QWEN35_LLBIN", DEFAULT_LLBIN)
        self.model_path = os.getenv("QWEN35_MODEL", DEFAULT_MODEL)
        self.mmproj_path = os.getenv("QWEN35_MMPROJ", DEFAULT_MMPROJ)
        self.host = os.getenv("QWEN35_HOST", DEFAULT_HOST)
        self.port = int(os.getenv("QWEN35_PORT", str(DEFAULT_PORT)))
        self.ngl = int(os.getenv("QWEN35_NGL", str(DEFAULT_NGL)))
        self.ctx = int(os.getenv("QWEN35_CTX", str(DEFAULT_CTX)))
        self.start_timeout = int(os.getenv("QWEN35_START_TIMEOUT", str(DEFAULT_START_TIMEOUT)))

        self._proc: Optional[subprocess.Popen] = None
        self._start_lock = threading.Lock()
        self._call_lock = threading.Lock()  # serialize chat() — server runs -np 1
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def ensure_running(self) -> None:
        if self.is_running():
            return
        with self._start_lock:
            if self.is_running():
                return
            self._start()

    def _start(self) -> None:
        if not self.model_path or not Path(self.model_path).exists():
            raise FileNotFoundError(f"QWEN35_MODEL not found: {self.model_path!r}")
        if not Path(self.bin_path).exists():
            raise FileNotFoundError(f"QWEN35_LLBIN not found: {self.bin_path!r}")
        if not self.mmproj_path or not Path(self.mmproj_path).exists():
            raise FileNotFoundError(f"QWEN35_MMPROJ not found: {self.mmproj_path!r}")

        # Adopt an existing healthy llama-server on the port instead of spawning.
        if not self._port_free(self.port):
            if self._health_probe():
                log.info("Adopting existing llama-server on port %d", self.port)
                return
            raise RuntimeError(f"Port {self.port} occupied by non-llama-server process")

        cmd = [
            self.bin_path,
            "-m", self.model_path,
            "--mmproj", self.mmproj_path,
            "-ngl", str(self.ngl),
            "-c", str(self.ctx),
            "--host", self.host,
            "--port", str(self.port),
            # Single slot: agent calls are sequential; -np N divides -c by N
            # per slot which starves vision requests (a 1440x1920 PNG is
            # ~2700 image tokens).
            "-np", "1",
            "-fa", "on",
            # Qwen-VL grounding accuracy needs >=1024 image tokens per image.
            "--image-min-tokens", "1024",
            # Force thinking off at server level — without this, the entire
            # response lands in `reasoning_content` and `content` stays empty.
            "-rea", "off",
            "--reasoning-format", "deepseek",
        ]
        log_path = Path("/tmp/qwen35-llama-server.log")
        log_file = log_path.open("w")
        self._proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        log.info("Started llama-server PID=%d, log -> %s", self._proc.pid, log_path)
        self._wait_ready(self.start_timeout)

    def _wait_ready(self, timeout: int) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server died at startup (code={self._proc.returncode}); "
                    f"see /tmp/qwen35-llama-server.log"
                )
            if self._health_probe():
                return
            time.sleep(2)
        raise TimeoutError(
            f"llama-server didn't become healthy in {timeout}s; "
            f"see /tmp/qwen35-llama-server.log"
        )

    def _health_probe(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    @staticmethod
    def _port_free(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is not None:
            self._proc = None
            return
        try:
            os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            self._proc = None
            return
        try:
            self._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._proc.wait()
        self._proc = None
        log.info("llama-server stopped")

    # ------------------------------------------------------------------
    # OpenAI-compatible chat (text + vision)
    # ------------------------------------------------------------------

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
        self.ensure_running()
        if not messages:
            raise ValueError("chat_messages requires a non-empty messages list")

        # Defensive copy so we don't mutate caller's list.
        msgs = [dict(m) for m in messages]

        think_prefix = "/think" if enable_thinking else "/no_think"
        # Attach the think toggle + optional vision content to the last user turn.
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

        with self._call_lock:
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
            r = httpx.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=300,
            )
            r.raise_for_status()
            data = r.json()

        msg = data["choices"][0]["message"]
        text = msg.get("content") or msg.get("reasoning_content") or ""
        return text.strip()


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
