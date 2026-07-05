"""Unified Qwen3.5 client — drives the in-process Qwen35Native ComfyUI node.

The model lives inside the ComfyUI process (loaded via transformers — see
comfyui_nodes/qwen35_native/). The agent tells ComfyUI when to move the
weights between GPU and CPU RAM via two HTTP routes:

    POST /qwen35_native/to_cuda  — promote weights to GPU before an LLM call
    POST /qwen35_native/to_cpu   — demote weights to CPU RAM after, freeing
                                    VRAM for the diffusion model

This is real PyTorch-level offload (model.to('cpu') / model.to('cuda')) —
the model object stays alive in process memory across turns, so the next
call pays only the PCIe transfer cost (~3-5s for a 12GB FP8 model), not
the 30-60s disk reload the previous llama-server kill+respawn approach did.

Multi-turn: callers that maintain an OpenAI-style `messages` list (e.g. the
Streamlit chat UI) can use `chat_messages()` / `chat_messages_sync()` — they
pass the full conversation straight to the node via the `__MESSAGES_JSON__`
substitution token. When `messages` is empty the call falls back to the
legacy single-turn `system + user` shape.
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
    """Qwen3.5 (LLM + VLM) via ComfyUI → Qwen35Native node → in-process model."""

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
    # Offload orchestration
    # ------------------------------------------------------------------

    def _vlm_session(self):
        """Context manager: promote weights to GPU around each LLM call.

        Before: ask the Qwen35Native manager to move its model to CUDA. The
          manager lazy-loads on the first call (~30s one-time cost).
        After: demote back to CPU RAM so the diffusion model has full VRAM.

        Both calls are HTTP POSTs to ComfyUI. They block until the move is
        done, so by the time the LLM workflow runs the model is resident
        on GPU.
        """
        return _OffloadSession(self.comfyui)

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
            return self._post_chat_to_comfyui(messages, [], temperature, max_tokens)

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
            text = self._post_chat_to_comfyui(messages, [], temperature, max_tokens)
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
    # ------------------------------------------------------------------

    def chat_messages(
        self,
        messages: Sequence[dict],
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        """Text-only multi-turn chat. `messages` is OpenAI-style.

        Falls back to the legacy single-turn path when `messages` is empty.
        """
        if not messages:
            return self.chat(system="", user="", temperature=temperature, max_tokens=max_tokens)
        with self._vlm_session():
            return self._post_chat_to_comfyui(list(messages), [], temperature, max_tokens)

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
        """
        if not messages:
            return self.chat_sync(
                system="", prompt="", images=images,
                temperature=temperature, max_tokens=max_tokens,
            )
        temp = temperature if temperature is not None else self.temperature
        toks = max_tokens if max_tokens is not None else self.max_tokens
        with self._vlm_session():
            return self._post_chat_to_comfyui(list(messages), list(images), temp, toks)

    # ------------------------------------------------------------------
    # Vision — drop-in for the old VLMClient.chat_sync / chat_json_sync.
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
            return self._post_chat_to_comfyui(messages, list(images), temp, toks)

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

    # ------------------------------------------------------------------
    # Internal — drive ComfyUI text-output workflows
    # ------------------------------------------------------------------

    def _post_chat_to_comfyui(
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


class _OffloadSession:
    """Context manager that promotes Qwen3.5 to GPU on enter, demotes on exit.

    Sequence on enter:
      1. POST /aris/free_soft to ComfyUI — soft-offload every loaded
         diffusion model (moves weights GPU→CPU, keeps model objects in
         ComfyUI's cache). On a 16GB GPU the diffusion model (~12GB) and
         Qwen3.5 (~12GB) cannot coexist; without this step /to_cuda OOMs.
         The stock /free endpoint would also work but it drops models
         entirely, forcing a multi-minute disk reload on the next render.
      2. POST /qwen35_native/to_cuda — promote the LLM to GPU (lazy-loads
         on first call, ~30s one-time cost; ~3s PCIe transfer thereafter).

    Sequence on exit:
      3. POST /qwen35_native/to_cpu — demote the LLM back to CPU RAM so the
         next render has full VRAM again. ComfyUI will move the diffusion
         model back to GPU on demand when the next render starts.
    """

    def __init__(self, comfyui: ComfyUIClient):
        self.comfyui = comfyui

    def __enter__(self) -> "_OffloadSession":
        _run_sync(self._post("/aris/free_soft"))
        _run_sync(self._post("/qwen35_native/to_cuda"))
        return self

    def __exit__(self, *exc) -> None:
        _run_sync(self._post("/qwen35_native/to_cpu"))

    async def _post(self, path: str) -> dict:
        import httpx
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


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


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
    import json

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
