"""Unified Qwen3.5 client — routes text and vision calls through ComfyUI.

Replaces the old LLMClient + VLMClient pair. Same call shapes so planner.py
and grounding.py keep working unchanged. ComfyUI runs the Qwen35Persistent
custom node (in comfyui_nodes/qwen35_persistent/) which keeps a llama-server
subprocess alive for the lifetime of the ComfyUI process — first call pays
the model-load, subsequent calls are ~3s each.

Multi-turn: callers that maintain an OpenAI-style `messages` list (e.g. the
Streamlit chat UI) can use `chat_messages()` / `chat_messages_sync()` — they
pass the full conversation straight to llama-server via the
`__MESSAGES_JSON__` substitution token, which the Qwen35Persistent node
detects and forwards verbatim. When `messages` is empty the call falls back
to the legacy single-turn `system + user` shape.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from agent.comfyui_client import ComfyUIClient
from config import settings

logger = logging.getLogger(__name__)


ImageInput = Union[str, bytes, Path]


class QwenClient:
    """Single backend for text and vision Qwen3.5 calls via ComfyUI."""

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
    # Text-only — drop-in for the old LLMClient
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
        return self._run_text(system, user, temperature, max_tokens)

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Any:
        text = self.chat(
            system=system,
            user=user,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        try:
            return _parse_json_lenient(text)
        except Exception as e:
            logger.error(f"chat_json parse failed: {e}")
            logger.error(f"--- raw LLM response (len={len(text)}) ---")
            logger.error(text[:2000] if text else "(empty)")
            logger.error("--- end raw ---")
            raise

    # ------------------------------------------------------------------
    # Multi-turn entry points — pass a full messages list straight through.
    # Use these when the caller maintains conversation history (chat UI,
    # chained edits). The legacy (system, user) calls above remain unchanged
    # for the existing single-turn planner/grounding code.
    # ------------------------------------------------------------------

    def chat_messages(
        self,
        messages: Sequence[dict],
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        """Text-only multi-turn chat. `messages` is OpenAI-style.

        Falls back to the legacy single-turn path when `messages` is empty,
        so callers that aren't tracking history yet keep working.
        """
        if not messages:
            return self.chat(system="", user="", temperature=temperature, max_tokens=max_tokens)
        subs = self._base_subs("", "", temperature, max_tokens)
        subs["__MESSAGES_JSON__"] = json.dumps(list(messages), ensure_ascii=False)
        coro = self.comfyui.run_text_workflow(
            workflow_template_path=settings.qwen35_text_workflow_path,
            substitutions=subs,
            input_image_path=None,
        )
        return _run_sync(coro).strip()

    def chat_messages_sync(
        self,
        messages: Sequence[dict],
        images: Sequence[ImageInput] = (),
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Multi-turn chat with optional vision input.

        When `images` is non-empty, the call is routed through the vision
        workflow (single image) or the multi-image vision workflow (N>1).
        The `messages` list is still what the LLM sees as conversation history;
        images are attached to the final user turn.
        """
        if not messages:
            return self.chat_sync(
                system="", prompt="", images=images,
                temperature=temperature, max_tokens=max_tokens,
            )
        temp = temperature if temperature is not None else self.temperature
        toks = max_tokens if max_tokens is not None else self.max_tokens
        subs = self._base_subs("", "", temp, toks)
        subs["__MESSAGES_JSON__"] = json.dumps(list(messages), ensure_ascii=False)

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

    # ------------------------------------------------------------------
    # Vision — drop-in for the old VLMClient.chat_sync / chat_json_sync.
    # Multi-image `images` lists are scored sequentially (one image per call);
    # callers that want batch judgment should loop themselves and aggregate.
    # ------------------------------------------------------------------

    def chat_sync(
        self,
        system: str,
        prompt: str,
        images: Sequence[ImageInput] = (),
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        if not images:
            return self._run_text(
                system, prompt,
                temperature if temperature is not None else self.temperature,
                max_tokens if max_tokens is not None else self.max_tokens,
            )
        if len(images) == 1:
            return self._run_vision(
                system, prompt, images[0],
                temperature if temperature is not None else self.temperature,
                max_tokens if max_tokens is not None else self.max_tokens,
            )
        return self._run_vision_multi(
            system, prompt, list(images),
            temperature if temperature is not None else self.temperature,
            max_tokens if max_tokens is not None else self.max_tokens,
        )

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
        return True  # always enabled if ComfyUI is up

    # ------------------------------------------------------------------
    # Internal — drive ComfyUI text-output workflows
    # ------------------------------------------------------------------

    def _run_text(self, system: str, user: str, temperature: float, max_tokens: int) -> str:
        subs = self._base_subs(system, user, temperature, max_tokens)
        coro = self.comfyui.run_text_workflow(
            workflow_template_path=settings.qwen35_text_workflow_path,
            substitutions=subs,
            input_image_path=None,
        )
        return _run_sync(coro).strip()

    def _run_vision(
        self,
        system: str,
        prompt: str,
        image: ImageInput,
        temperature: float,
        max_tokens: int,
    ) -> str:
        subs = self._base_subs(system, prompt, temperature, max_tokens)
        image_path = str(image) if isinstance(image, (str, Path)) else None
        coro = self.comfyui.run_text_workflow(
            workflow_template_path=settings.qwen35_vision_workflow_path,
            substitutions=subs,
            input_image_path=image_path,
        )
        return _run_sync(coro).strip()

    def _run_vision_multi(
        self,
        system: str,
        prompt: str,
        images: list[ImageInput],
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Run a vision call with N>1 images.

        Builds a workflow that loads each image via a separate LoadImage node,
        chains them through ImageBatch nodes into one batched tensor
        [N,H,W,C], and feeds the batch to a single Qwen35Persistent node.
        The node splits the batch back into N image_url entries in the
        OpenAI vision payload, so Qwen3.5 sees all images at once — used
        for comparative ranking in image rerank.
        """
        # All images must be local paths — ComfyUI uploads them.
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
                    f"(got {type(img)}). Write bytes to disk first."
                )

        subs = self._base_subs(system, prompt, temperature, max_tokens)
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
            # Single-turn callers leave this empty so the node falls back to
            # the system_prompt + user_prompt pair. Multi-turn callers inject
            # the JSON-encoded messages list, which overrides the pair.
            "__MESSAGES_JSON__": "",
        }


def _build_multi_image_vision_workflow(n: int) -> dict:
    """Build a ComfyUI workflow that loads `n` images and batches them.

    Layout:
      100..100+n-1   LoadImage (one per image; token __INPUT_IMAGE_<i>__)
      200..200+n-2   ImageBatch (chain: batch[i] = ImageBatch(batch[i-1] | load[i+1]))
      1              Qwen35Persistent (image input <- last batch output)
      2              ShowText|pysssss

    For n=1 the LoadImage output goes straight to Qwen35Persistent (no batch).
    """
    if n < 1:
        raise ValueError(f"need at least 1 image, got {n}")

    workflow: dict = {}

    # LoadImage nodes (numeric-string IDs keep ComfyUI's API format happy).
    load_ids: list[str] = []
    for i in range(n):
        node_id = str(100 + i)
        workflow[node_id] = {
            "class_type": "LoadImage",
            "inputs": {f"__INPUT_IMAGE_{i+1}__": True},
        }
        load_ids.append(node_id)

    # Chain ImageBatch nodes to fold all loads into one [N,H,W,C] tensor.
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

    # Qwen35Persistent — substitutions match _base_subs() plus the implicit
    # image input wired above.
    workflow["1"] = {
        "class_type": "Qwen35Persistent",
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


# ----------------------------------------------------------------------
# Helpers — moved verbatim from the deleted agent/llm_client.py
# ----------------------------------------------------------------------


def _run_sync(coro):
    """Run a coroutine from sync code, even inside a running event loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is None or not loop.is_running():
        return asyncio.run(coro)
    # Inside a running loop — run the coroutine on a worker thread.
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


def _parse_json_lenient(text: str) -> Any:
    """Tolerant JSON parser.

    Qwen3.5 (and most local LLMs) emit slightly broken JSON: literal newlines
    inside string values, smart quotes, trailing commas. We sanitize the
    string before handing it to the strict stdlib parser.
    """
    import json

    s = text.strip()
    if s.startswith("```"):
        s = s.split("```", 2)[1] if s.count("```") >= 2 else s
        if s.lower().startswith("json"):
            s = s[4:]
    s = s.strip()

    # Find the outermost {...} or [...] span (skip leading prose)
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
    """Escape literal control characters that appear *inside* JSON string values.

    Walks the string char by char, tracking whether we're inside a `"..."` literal.
    Inside a string, converts raw \\n / \\r / \\t to their escaped forms.
    """
    out = []
    in_str = False
    escape = False
    for ch in s:
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            continue
        # We're inside a string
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
