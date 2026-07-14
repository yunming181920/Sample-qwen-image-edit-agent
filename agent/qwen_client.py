"""Unified Qwen LLM/VLM client — supports two runtime-switchable backends.

Both backends expose the same duck-typed interface (chat / chat_json /
chat_messages / chat_messages_sync / chat_sync / chat_json_sync / enabled)
so planners and groundings can stay backend-agnostic.

  - TransformersQwenClient
      Drives the in-process Qwen35Native ComfyUI node (Qwen3.5-4B BF16
      loaded via transformers). ComfyUI is told when to move weights
      between GPU and CPU RAM via:
          POST /qwen35_native/to_cuda  — promote weights to GPU
          POST /qwen35_native/to_cpu   — demote back to CPU RAM
      This is real PyTorch-level offload (model.to('cpu') / model.to('cuda')):
      the model object stays alive across turns, so the next call pays only
      the PCIe transfer cost (~3-5s for a 12GB FP8 model).

  - LlamaCppQwenClient
      Drives an external llama-server process running Qwen3.6-27B + mmproj.
      OpenAI-compatible chat at POST /v1/chat/completions; vision via the
      standard `image_url` content entries. VRAM is shared with the diffusion
      model via custom routes wrapping the llama_model_offload_to_cpu /
      reload_to_gpu C APIs:
          POST /offload/park      — GPU -> host pinned RAM
          POST /offload/unpark    — host pinned RAM -> GPU
          GET  /offload/state     — {"parked": bool, ...}

Both backends free ComfyUI's diffusion model (POST /aris/free_soft) before
promoting the LLM to GPU, because on a 16GB GPU the diffusion model and
either LLM cannot coexist.

Use `make_qwen_client(backend, ...)` to pick; backend=None reads
`settings.vlm_backend` (env var `VLM_BACKEND`).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import httpx

from agent.comfyui_client import ComfyUIClient
from config import settings

logger = logging.getLogger(__name__)


ImageInput = Union[str, bytes, Path]


# ======================================================================
# Base — shared chat* entry points; subclasses implement _vlm_session +
# _post_chat. This keeps the public surface identical across backends.
# ======================================================================


class _BaseQwenClient:
    """Common chat entry points. Subclasses provide transport hooks."""

    def __init__(
        self,
        comfyui: Optional[ComfyUIClient] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
    ):
        self.comfyui = comfyui or ComfyUIClient()
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        self.top_p = top_p if top_p is not None else settings.llm_top_p
        self.top_k = top_k if top_k is not None else settings.llm_top_k
        self.repeat_penalty = (
            repeat_penalty if repeat_penalty is not None else settings.llm_repeat_penalty
        )

    # ------------------------------------------------------------------
    # Hooks — subclass provides these two.
    # ------------------------------------------------------------------

    def _vlm_session(self):
        raise NotImplementedError

    def _post_chat(
        self,
        messages: list[dict],
        images: list[ImageInput],
        temperature: float,
        max_tokens: int,
    ) -> str:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Text-only
    # ------------------------------------------------------------------

    def chat(
        self,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        response_format: Optional[dict] = None,
    ) -> str:
        del response_format  # legacy kwarg; ignored (no native JSON mode)
        messages = [
            {"role": "system", "content": (system or "").strip()},
            {"role": "user", "content": user or ""},
        ]
        with self._vlm_session():
            return self._post_chat(messages, [], temperature, max_tokens)

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Any:
        messages = [
            {"role": "system", "content": (system or "").strip()},
            {"role": "user", "content": user or ""},
        ]
        with self._vlm_session():
            text = self._post_chat(messages, [], temperature, max_tokens)
        try:
            return _parse_json_lenient(text)
        except Exception as e:
            logger.error(f"chat_json parse failed: {e}")
            logger.error(f"--- raw LLM response (len={len(text)}) ---")
            logger.error(text[:2000] if text else "(empty)")
            logger.error("--- end raw ---")
            raise

    # ------------------------------------------------------------------
    # Multi-turn entry points
    # ------------------------------------------------------------------

    def chat_messages(
        self,
        messages: Sequence[dict],
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        """Text-only multi-turn chat. `messages` is OpenAI-style.

        Falls back to a single-turn call when `messages` is empty.
        """
        if not messages:
            return self.chat(system="", user="", temperature=temperature, max_tokens=max_tokens)
        with self._vlm_session():
            return self._post_chat(list(messages), [], temperature, max_tokens)

    def chat_messages_sync(
        self,
        messages: Sequence[dict],
        images: Sequence[ImageInput] = (),
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Multi-turn chat with optional vision input."""
        if not messages:
            return self.chat_sync(
                system="", prompt="", images=images,
                temperature=temperature, max_tokens=max_tokens,
            )
        temp = temperature if temperature is not None else self.temperature
        toks = max_tokens if max_tokens is not None else self.max_tokens
        with self._vlm_session():
            return self._post_chat(list(messages), list(images), temp, toks)

    # ------------------------------------------------------------------
    # Vision — single-turn with images.
    # ------------------------------------------------------------------

    def chat_sync(
        self,
        system: str,
        prompt: str,
        images: Sequence[ImageInput] = (),
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        temp = temperature if temperature is not None else self.temperature
        toks = max_tokens if max_tokens is not None else self.max_tokens
        messages = [
            {"role": "system", "content": (system or "").strip()},
            {"role": "user", "content": prompt or ""},
        ]
        with self._vlm_session():
            return self._post_chat(messages, list(images), temp, toks)

    def chat_json_sync(
        self,
        system: str,
        prompt: str,
        images: Sequence[ImageInput] = (),
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        text = self.chat_sync(
            system=system,
            prompt=prompt,
            images=images,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return _parse_json_lenient(text)

    @property
    def enabled(self) -> bool:
        return True


# ======================================================================
# Transformers backend — in-process Qwen3.5-4B via ComfyUI Qwen35Native.
# =====================================================================


class TransformersQwenClient(_BaseQwenClient):
    """Qwen3.5-4B (LLM + VLM) via ComfyUI → Qwen35Native node → in-process model."""

    def _vlm_session(self):
        """Promote Qwen3.5 to GPU on enter, demote on exit.

        1. /aris/free_soft on ComfyUI — soft-offload diffusion model.
        2. /qwen35_native/to_cuda — promote LLM (lazy-loads first call ~30s;
           ~3s PCIe transfer thereafter).
        3. /qwen35_native/to_cpu on exit — demote so next render has VRAM.
        """
        return _ComfyUIOffloadSession(self.comfyui)

    def _post_chat(
        self,
        messages: list[dict],
        images: list[ImageInput],
        temperature: float,
        max_tokens: int,
    ) -> str:
        subs = self._base_subs("", "", temperature, max_tokens)
        subs["__MESSAGES_JSON__"] = json.dumps(messages, ensure_ascii=False)

        if not images:
            coro = self.comfyui.run_text_workflow(
                workflow_template_path=settings.qwen35_text_workflow_path,
                substitutions=subs,
                input_image_path=None,
            )
            return _run_sync(coro).strip()

        if len(images) == 1:
            image_path = str(images[0]) if isinstance(images[0], (str, Path)) else None
            coro = self.comfyui.run_text_workflow(
                workflow_template_path=settings.qwen35_vision_workflow_path,
                substitutions=subs,
                input_image_path=image_path,
            )
            return _run_sync(coro).strip()

        # Multi-image: build dynamic workflow.
        local_paths: list[str] = []
        for img in images:
            if isinstance(img, (str, Path)):
                p = str(img)
                if not Path(p).exists():
                    raise FileNotFoundError(f"Image not found: {p}")
                local_paths.append(p)
            else:
                raise TypeError(
                    "Multi-image vision currently requires local file paths "
                    f"(got {type(img)})."
                )
        workflow = _build_multi_image_vision_workflow(len(local_paths))
        coro = self.comfyui.run_text_workflow_dict(
            workflow=workflow,
            substitutions=subs,
            input_image_paths=local_paths,
        )
        return _run_sync(coro).strip()

    def _base_subs(
        self,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> dict:
        return {
            "__SYSTEM__": system or "",
            "__USER__": user or "",
            "__MAX_TOKENS__": str(int(max_tokens)),
            "__TEMPERATURE__": f"{float(temperature):.3f}",
            "__TOP_P__": f"{float(self.top_p):.3f}",
            "__TOP_K__": str(int(self.top_k)),
            "__REPEAT_PENALTY__": f"{float(self.repeat_penalty):.3f}",
            "__MESSAGES_JSON__": "",
        }


class _ComfyUIOffloadSession:
    """Promote Qwen3.5 to GPU on enter, demote on exit (Transformers backend)."""

    def __init__(self, comfyui: ComfyUIClient):
        self.comfyui = comfyui

    def __enter__(self) -> "_ComfyUIOffloadSession":
        _run_sync(self._post("/aris/free_soft"))
        _run_sync(self._post("/qwen35_native/to_cuda"))
        return self

    def __exit__(self, *exc) -> None:
        try:
            _run_sync(self._post("/qwen35_native/to_cpu"))
        except Exception as e:
            logger.error(f"to_cpu failed (VRAM may not be freed for diffusion): {e}")

    async def _post(self, path: str) -> dict:
        url = f"{self.comfyui.endpoint}{path}"
        async with httpx.AsyncClient(timeout=self.comfyui.timeout) as http:
            r = await http.post(url)
            r.raise_for_status()
            return r.json()


def _build_multi_image_vision_workflow(n: int) -> dict:
    """Build a ComfyUI workflow that loads `n` images and batches them.

    Layout:
      100..100+n-1   LoadImage (one per image; token __INPUT_IMAGE_<i>__)
      200..200+n-2   ImageBatch (chain: batch[i] = ImageBatch(batch[i-1] | load[i+1]))
      1              Qwen35Native (image input <- last batch output)
      2              ShowText|pysssss
    """
    if n < 1:
        raise ValueError(f"need at least 1 image, got {n}")

    workflow: dict = {}

    load_ids: list[str] = []
    for i in range(n):
        node_id = str(100 + i)
        workflow[node_id] = {
            "class_type": "LoadImage",
            "inputs": {f"__INPUT_IMAGE_{i+1}__": True},
        }
        load_ids.append(node_id)

    if n == 1:
        image_input = [load_ids[0], 0]
    else:
        prev: list = [load_ids[0], 0]
        for i in range(1, n):
            batch_id = str(200 + i - 1)
            workflow[batch_id] = {
                "class_type": "ImageBatch",
                "inputs": {
                    "image1": prev,
                    "image2": [load_ids[i], 0],
                },
            }
            prev = [batch_id, 0]
        image_input = prev

    workflow["1"] = {
        "class_type": "Qwen35Native",
        "inputs": {
            "system_prompt": "__SYSTEM__",
            "user_prompt": "__USER__",
            "max_tokens": "__MAX_TOKENS__",
            "temperature": "__TEMPERATURE__",
            "top_p": "__TOP_P__",
            "top_k": "__TOP_K__",
            "repeat_penalty": "__REPEAT_PENALTY__",
            "enable_thinking": False,
            "messages_json": "__MESSAGES_JSON__",
            "image": image_input,
        },
    }
    workflow["2"] = {
        "class_type": "ShowText|pysssss",
        "inputs": {"text": ["1", 0]},
    }
    return workflow


# ======================================================================
# llama.cpp backend — external llama-server running Qwen3.6-27B + mmproj.
# =====================================================================


class LlamaCppQwenClient(_BaseQwenClient):
    """Qwen3.6-27B (LLM + VLM) via llama-server + the /offload park/unpark API."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.endpoint = settings.llamacpp_endpoint.rstrip("/")
        # llama-server's park/unpark can take ~5s on a 12GB model; the chat
        # call itself can take 30-60s on long generations. Use a generous
        # default; callers can override per-call via httpx timeouts if needed.
        self.timeout = 300.0

    def _vlm_session(self):
        """Free ComfyUI diffusion model, promote Qwen to GPU; reverse on exit.

        Enter:
          1. POST /aris/free_soft to ComfyUI — soft-offload diffusion model.
          2. POST /offload/unpark on llama-server — host pinned RAM -> GPU.
             First call after server start is a no-op (model already resident).
        Exit:
          3. POST /offload/park on llama-server — GPU -> host pinned RAM (~4s).
        """
        return _LlamaCppOffloadSession(self.comfyui, self.endpoint, self.timeout)

    def _post_chat(
        self,
        messages: list[dict],
        images: list[ImageInput],
        temperature: float,
        max_tokens: int,
    ) -> str:
        # Deep-enough copy so we can rewrite the last user message content
        # into the multimodal list shape without mutating the caller's list.
        msgs = [dict(m) for m in messages]
        if images:
            last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
            if last_user is None:
                last_user = {"role": "user", "content": ""}
                msgs.append(last_user)
            text_content = last_user.get("content", "") if isinstance(
                last_user.get("content"), str
            ) else ""
            parts: list = [{"type": "text", "text": text_content or ""}]
            for img in images:
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": _image_to_data_url(img)},
                })
            last_user["content"] = parts

        # transformers-style temperature=0 -> greedy. llama-server treats
        # temperature=0 the same way (do_sample=false / greedy).
        body = {
            "messages": msgs,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "top_p": float(self.top_p),
            "top_k": int(self.top_k),
            "repeat_penalty": float(self.repeat_penalty),
            "stream": False,
            # Qwen3.6 defaults to emitting a reasoning trace that lands in
            # `reasoning_content`. Planners want the answer directly, not its
            # thoughts — turn reasoning off per request. The ComfyUI
            # Qwen35Native node does the equivalent via enable_thinking=False
            # in the chat template.
            "reasoning": "off",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        logger.debug(
            f"POST /v1/chat/completions  messages={len(msgs)}  images={len(images)}  toks={max_tokens}"
        )
        text = _run_sync(self._post_completions(body))
        return _strip_think_blocks(text).strip()

    async def _post_completions(self, body: dict) -> str:
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            r = await http.post(f"{self.endpoint}/v1/chat/completions", json=body)
            if r.status_code == 503:
                # Should not happen given _OffloadSession unparked first,
                # but surface a clear error if it does.
                raise RuntimeError(
                    f"llama-server returned 503 for chat (model is parked or sleeping): "
                    f"{r.text}"
                )
            r.raise_for_status()
            payload = r.json()
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            logger.error(f"unexpected llama-server response: {json.dumps(payload)[:1000]}")
            raise RuntimeError(f"could not parse llama-server response: {e}") from e


class _LlamaCppOffloadSession:
    """Free ComfyUI diffusion model and promote Qwen to GPU (llama.cpp backend)."""

    def __init__(self, comfyui: ComfyUIClient, llamacpp_endpoint: str, timeout: float):
        self.comfyui = comfyui
        self.llamacpp = llamacpp_endpoint
        self.timeout = timeout

    def __enter__(self) -> "_LlamaCppOffloadSession":
        _run_sync(self._post_comfyui("/aris/free_soft"))
        _run_sync(self._post_llamacpp("/offload/unpark"))
        return self

    def __exit__(self, *exc) -> None:
        try:
            _run_sync(self._post_llamacpp("/offload/park"))
        except Exception as e:
            logger.error(f"park failed (VRAM may not be freed for diffusion): {e}")

    async def _post_comfyui(self, path: str) -> None:
        url = f"{self.comfyui.endpoint}{path}"
        async with httpx.AsyncClient(timeout=self.comfyui.timeout) as http:
            r = await http.post(url)
            r.raise_for_status()

    async def _post_llamacpp(self, path: str) -> dict:
        url = f"{self.llamacpp}{path}"
        async with httpx.AsyncClient(timeout=self.timeout) as http:
            r = await http.post(url)
            if r.status_code >= 400:
                raise RuntimeError(f"{path} -> HTTP {r.status_code}: {r.text}")
            return r.json()


# ======================================================================
# Factory + backwards-compatible alias.
# =====================================================================


# Accept a few spellings so users don't have to remember the exact token.
_BACKEND_ALIASES = {
    "llamacpp": "llamacpp",
    "llama.cpp": "llamacpp",
    "llama-cpp": "llamacpp",
    "27b": "llamacpp",
    "qwen36": "llamacpp",
    "qwen3.6": "llamacpp",
    "transformers": "transformers",
    "qwen35": "transformers",
    "qwen3.5": "transformers",
    "4b": "transformers",
    "native": "transformers",
}


def make_qwen_client(
    backend: Optional[str] = None,
    comfyui: Optional[ComfyUIClient] = None,
    **kwargs,
) -> _BaseQwenClient:
    """Construct a QwenClient for the chosen backend.

    `backend=None` reads `settings.vlm_backend` (env var `VLM_BACKEND`,
    default "llamacpp"). Unrecognised spellings raise ValueError with the
    list of accepted tokens.
    """
    backend = (backend or settings.vlm_backend or "llamacpp").strip().lower()
    canonical = _BACKEND_ALIASES.get(backend)
    if canonical is None:
        accepted = sorted(set(_BACKEND_ALIASES.keys()))
        raise ValueError(
            f"Unknown VLM backend {backend!r}. Accepted spellings: {accepted}"
        )
    if canonical == "llamacpp":
        return LlamaCppQwenClient(comfyui=comfyui, **kwargs)
    return TransformersQwenClient(comfyui=comfyui, **kwargs)


# Backwards-compatible name. Existing imports (`from agent.qwen_client import
# QwenClient`) and type hints keep working; runtime default is llama.cpp.
QwenClient = LlamaCppQwenClient


# ======================================================================
# Module-level helpers (shared by both backends).
# =====================================================================


_MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


def _image_to_data_url(img: ImageInput) -> str:
    """Convert a path | bytes | Path to a `data:<mime>;base64,...` URL."""
    if isinstance(img, (str, Path)):
        p = Path(img)
        if not p.exists():
            raise FileNotFoundError(f"Image not found: {p}")
        mime = _MIME_BY_EXT.get(p.suffix.lower(), "image/jpeg")
        data = p.read_bytes()
    elif isinstance(img, (bytes, bytearray)):
        mime = "image/jpeg"
        data = bytes(img)
    else:
        raise TypeError(f"Unsupported image type: {type(img)}")
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> sequences some chat templates emit even
    when enable_thinking is off."""
    return re.sub(r"<think[^>]*>.*?</think>\s*", "", text, flags=re.DOTALL | re.IGNORECASE)


def _run_sync(coro):
    """Run a coroutine from sync code, even inside a running event loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is None or not loop.is_running():
        return asyncio.run(coro)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


def _parse_json_lenient(text: str) -> Any:
    """Tolerant JSON parser for slightly-broken LLM output."""
    s = text.strip()
    if s.startswith("```"):
        s = s.split("```", 2)[1] if s.count("```") >= 2 else s
        if s.lower().startswith("json"):
            s = s[4:]
    s = s.strip()

    for opener, closer in (("{", "}"), ("[", "]")):
        start = s.find(opener)
        end = s.rfind(closer)
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
            break

    s = _sanitize_json_strings(s)

    try:
        return json.loads(s)
    except json.JSONDecodeError:
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(f"_parse_json_lenient final failure: {e}")
            logger.error(f"sanitized snippet (first 600): {s[:600]}")
            raise


def _sanitize_json_strings(s: str) -> str:
    """Escape literal control characters that appear *inside* JSON string values."""
    out = []
    in_str = False
    escape = False
    for ch in s:
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            continue
        if escape:
            out.append(ch)
            escape = False
            continue
        if ch == "\\":
            out.append(ch)
            escape = True
            continue
        if ch == '"':
            out.append(ch)
            in_str = False
            continue
        if ch == "\n":
            out.append("\\n")
            continue
        if ch == "\r":
            out.append("\\r")
            continue
        if ch == "\t":
            out.append("\\t")
            continue
        out.append(ch)
    return "".join(out)
