"""ComfyUI HTTP client.

Fixes the bugs in the reference implementation:
  - Uploads the input image via /upload/image before submitting the workflow.
  - Parses the actual output filename from /history/{prompt_id}.outputs, instead
    of guessing /output/{prompt_id}.
  - Substitutes template variables in the workflow JSON so the same template
    works across different prompts/seeds/images.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import httpx

from config import settings

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    prompt_id: str
    image_paths: list[str]   # absolute local paths to downloaded outputs
    image_urls: list[str]    # URLs pointing at ComfyUI's /view endpoint
    metadata: Dict[str, Any]


class ComfyUIClient:
    """Async client for ComfyUI's HTTP API."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        timeout: Optional[int] = None,
    ):
        self.endpoint = (endpoint or settings.comfyui_endpoint).rstrip("/")
        self.timeout = timeout or settings.comfyui_timeout
        self._client: Optional[httpx.AsyncClient] = None
        self._client_loop = None  # the event loop self._client was created on

    async def __aenter__(self) -> "ComfyUIClient":
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self) -> None:
        if self._client:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None
            self._client_loop = None

    @property
    def http(self) -> httpx.AsyncClient:
        """Return an AsyncClient bound to the *current* event loop.

        QwenClient drives sync planners/grounding via _run_sync(asyncio.run),
        which spins a fresh event loop per call. httpx's connection pool
        binds to the loop that created it, so a client cached across loops
        blows up with "Event loop is closed" on the second call. We detect
        the loop switch and rebuild the client.
        """
        try:
            current_loop = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if self._client is None or self._client_loop is not current_loop:
            self._client = httpx.AsyncClient(timeout=self.timeout)
            self._client_loop = current_loop
        return self._client

    # ------------------------------------------------------------------
    # Image upload
    # ------------------------------------------------------------------

    async def free_models(self) -> None:
        """Tell ComfyUI to unload every loaded model and free its VRAM.

        POST /free with unload_models=true. Used by QwenClient before
        spawning llama-server so the diffusion model and the LLM never
        fight over VRAM on small GPUs (16 GB). On large GPUs (24 GB+)
        the call is still safe — just a no-op when nothing's loaded.
        """
        try:
            resp = await self.http.post(
                f"{self.endpoint}/free",
                json={"unload_models": True, "free_memory": True},
            )
            resp.raise_for_status()
            logger.info("ComfyUI models unloaded (VRAM freed for llama-server)")
        except Exception as e:
            # Don't fail the LLM call just because we couldn't free —
            # llama-server might still fit. Log and move on.
            logger.warning(f"ComfyUI /free failed (continuing anyway): {e}")

    async def upload_image(self, local_path: str | Path, subfolder: str = "") -> str:
        """Upload a local image and return the server-side filename.

        The default subfolder is empty so the file lands in the *root* of
        ComfyUI's input directory, which is where LoadImage looks it up by
        bare filename. Earlier versions defaulted to subfolder="input",
        which saved the file to <input_dir>/input/<name> while LoadImage
        read from <input_dir>/<name> — source images worked only because
        the user had pre-staged them in <input_dir>/, masking the bug.
        """
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        with path.open("rb") as f:
            files = {"image": (path.name, f, "application/octet-stream")}
            data = {"subfolder": subfolder, "type": "input", "overwrite": "true"}
            resp = await self.http.post(
                f"{self.endpoint}/upload/image",
                files=files,
                data=data,
            )
            resp.raise_for_status()
            payload = resp.json()
        name = payload.get("name")
        if not name:
            raise RuntimeError(f"ComfyUI upload returned no name: {payload}")
        logger.info(f"Uploaded {path.name} -> {name} (subfolder={subfolder!r})")
        return name

    # ------------------------------------------------------------------
    # Workflow submission + polling
    # ------------------------------------------------------------------

    async def submit_workflow(self, workflow: Dict[str, Any]) -> str:
        """POST a workflow (API-format dict) and return the prompt_id."""
        resp = await self.http.post(
            f"{self.endpoint}/api/prompt",
            json={"prompt": workflow},
        )
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise RuntimeError(f"ComfyUI rejected workflow: {payload}")
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"No prompt_id in response: {payload}")
        logger.info(f"Workflow submitted: prompt_id={prompt_id}")
        return prompt_id

    async def wait_for_completion(
        self,
        prompt_id: str,
        poll_interval: float = 2.0,
    ) -> Dict[str, Any]:
        """Poll /history until the prompt_id appears, then return its full record."""
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            resp = await self.http.get(f"{self.endpoint}/history/{prompt_id}")
            if resp.status_code == 200:
                history = resp.json()
                if prompt_id in history:
                    record = history[prompt_id]
                    status = record.get("status", {})
                    # status.completed=true (v2) or status.status_str='success'
                    if status.get("completed") or status.get("status_str") == "success":
                        return record
                    if status.get("status_str") == "error":
                        raise RuntimeError(f"ComfyUI execution error: {status}")
            await asyncio.sleep(poll_interval)
        raise TimeoutError(f"ComfyUI prompt {prompt_id} did not finish in {self.timeout}s")

    # ------------------------------------------------------------------
    # Output retrieval
    # ------------------------------------------------------------------

    def parse_outputs(self, history_record: Dict[str, Any]) -> list[Dict[str, Any]]:
        """Walk the outputs structure and yield every saved image's filename + subfolder."""
        files = []
        outputs = history_record.get("outputs", {}) or {}
        for node_id, node_out in outputs.items():
            images = node_out.get("images") or []
            for img in images:
                files.append(
                    {
                        "filename": img["filename"],
                        "subfolder": img.get("subfolder", ""),
                        "type": img.get("type", "output"),
                        "node_id": node_id,
                    }
                )
        return files

    def parse_text_outputs(self, history_record: Dict[str, Any]) -> list[str]:
        """Extract text/string outputs from history.

        ComfyUI stores string UI outputs under various keys depending on the
        producing node (`text`, `results`, `ui.text`, ...). We walk all output
        nodes and collect any list-of-strings or single-string we find, since
        the AILab_QwenVL and ShowText|pysssss conventions differ.
        """
        results: list[str] = []
        outputs = history_record.get("outputs", {}) or {}
        for node_id, node_out in outputs.items():
            for value in _walk_text_values(node_out):
                if value:
                    results.append(value)
        return results

    def view_url(self, filename: str, subfolder: str = "", folder_type: str = "output") -> str:
        params = urllib.parse.urlencode(
            {"filename": filename, "subfolder": subfolder, "type": folder_type}
        )
        return f"{self.endpoint}/view?{params}"

    async def download_output(self, url: str, dest_dir: str | Path) -> str:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("filename", ["out.png"])[0]
        dest = dest_dir / filename
        async with self.http.stream("GET", url) as resp:
            resp.raise_for_status()
            with dest.open("wb") as f:
                async for chunk in resp.aiter_bytes():
                    f.write(chunk)
        logger.info(f"Downloaded: {dest}")
        return str(dest)

    # ------------------------------------------------------------------
    # High-level: render an edited image
    # ------------------------------------------------------------------

    async def render(
        self,
        workflow_template_path: str | Path,
        prompt: str,
        negative_prompt: str = "",
        input_image_path: Optional[str | Path] = None,
        seed: Optional[int] = None,
        steps: int = 20,
        cfg: float = 7.0,
        output_dir: str | Path = "./outputs",
        extra_substitutions: Optional[Dict[str, Any]] = None,
        extra_images: Optional[list[str | Path]] = None,
    ) -> GenerationResult:
        """Run a single render.

        Loads the workflow template, applies substitutions, uploads the input
        image (if any) plus any `extra_images` (used as additional reference
        frames by multi-image workflows like TextEncodeQwenImageEditPlus),
        submits, polls, and downloads outputs.

        extra_images: local paths to reference images beyond the source. When
        provided, the caller should pass the *_multi.json workflow template
        which references `__EXTRA_IMAGE_1__` and `__EXTRA_IMAGE_2__`. Up to
        2 extras are used; extras beyond that are ignored. If fewer than 2
        are provided, the source image is reused for the empty slots (harmless
        — the model just sees the source twice).
        """
        workflow = _load_workflow(workflow_template_path)

        if input_image_path is None:
            input_image_path = _get_placeholder_input_image()
            logger.info(
                "No input image provided; using 1024x1024 placeholder for LoadImage "
                "(KSampler denoise=1.0 ignores its pixels; only the canvas shape matters)."
            )
        server_image_name: Optional[str] = await self.upload_image(input_image_path)

        # Upload extra reference images (if any). The caller is now responsible
        # for choosing the right workflow template — single-image when 0 extras,
        # multi when ≥1 extra. We no longer pad with the source image, since
        # that double-counts it (T-shirt appearing in both source and extra
        # slots is noise that confuses TextEncodeQwenImageEditPlus).
        extra_server_names: list[str] = []
        if extra_images:
            for extra_path in extra_images[:2]:
                try:
                    extra_server_names.append(await self.upload_image(extra_path))
                except Exception as e:
                    logger.warning(f"Failed to upload extra image {extra_path}: {e}")
        # If multi template was chosen with only 1 extra, fill the 2nd extra
        # slot with the SAME extra (better than double-using the source).
        while len(extra_server_names) < 2 and extra_server_names:
            extra_server_names.append(extra_server_names[0])

        subs: Dict[str, Any] = {
            "__PROMPT__": prompt,
            "__NEGATIVE_PROMPT__": negative_prompt,
            "__SEED__": int(seed) if seed is not None else __import__("random").randint(0, 2**31 - 1),
            "__STEPS__": int(steps),
            "__CFG__": float(cfg),
            "__INPUT_IMAGE__": server_image_name or "",
        }
        if len(extra_server_names) >= 1:
            subs["__EXTRA_IMAGE_1__"] = extra_server_names[0]
        if len(extra_server_names) >= 2:
            subs["__EXTRA_IMAGE_2__"] = extra_server_names[1]
        if extra_substitutions:
            subs.update(extra_substitutions)
        workflow = _substitute_workflow(workflow, subs)

        prompt_id = await self.submit_workflow(workflow)
        record = await self.wait_for_completion(prompt_id)
        files = self.parse_outputs(record)
        if not files:
            raise RuntimeError(f"No output images found in history for {prompt_id}")

        image_urls = [self.view_url(f["filename"], f["subfolder"], f["type"]) for f in files]
        image_paths: list[str] = []
        for url in image_urls:
            try:
                image_paths.append(await self.download_output(url, output_dir))
            except Exception as e:
                logger.warning(f"Failed to download {url}: {e}")

        return GenerationResult(
            prompt_id=prompt_id,
            image_paths=image_paths,
            image_urls=image_urls,
            metadata={
                "files": files,
                "raw_history": record,
                "extra_images_used": len(extra_server_names) if extra_images else 0,
            },
        )

    # ------------------------------------------------------------------
    # High-level: run a text-output workflow (e.g., Qwen-VL inference)
    # ------------------------------------------------------------------

    async def run_text_workflow(
        self,
        workflow_template_path: str | Path,
        substitutions: Dict[str, Any],
        input_image_path: Optional[str | Path] = None,
        poll_interval: float = 2.0,
    ) -> str:
        """Run a workflow whose final output is text (not an image).

        Substitutions are applied to the template; if `input_image_path` is
        provided the image is uploaded first and `__INPUT_IMAGE__` is set to
        the server-side filename. Returns the concatenated text output(s).
        """
        workflow = _load_workflow(workflow_template_path)
        return await self.run_text_workflow_dict(
            workflow=workflow,
            substitutions=substitutions,
            input_image_paths=[input_image_path] if input_image_path else [],
            poll_interval=poll_interval,
        )

    async def run_text_workflow_dict(
        self,
        workflow: Dict[str, Any],
        substitutions: Dict[str, Any],
        input_image_paths: Optional[list[str | Path]] = None,
        poll_interval: float = 2.0,
    ) -> str:
        """Run a pre-built workflow dict (no template file).

        QwenClient uses this for multi-image vision workflows, where the
        number of LoadImage + ImageBatch nodes depends on the candidate
        count and is built dynamically.

        `input_image_paths` is a list of local paths matching the
        `__INPUT_IMAGE_<N>__` tokens (1-based) in the workflow. Each is
        uploaded and substituted; missing tokens stay empty (LoadImage
        nodes that reference an empty name will fail at execution time —
        caller must ensure counts match).
        """
        subs = dict(substitutions)
        if input_image_paths:
            for i, path in enumerate(input_image_paths, start=1):
                token = f"__INPUT_IMAGE_{i}__"
                if token in subs:
                    continue  # caller pre-resolved
                subs[token] = await self.upload_image(path)
            # Backwards-compat: the legacy single-image workflow template
            # (qwen35_vision.json) uses __INPUT_IMAGE__ (no suffix) as the
            # LoadImage marker. When the caller passes one image via
            # input_image_paths but the template uses the unnumbered marker,
            # alias __INPUT_IMAGE__ to the first uploaded name.
            if "__INPUT_IMAGE__" not in subs:
                subs["__INPUT_IMAGE__"] = subs.get("__INPUT_IMAGE_1__", "")
        elif "__INPUT_IMAGE__" not in subs:
            subs["__INPUT_IMAGE__"] = ""

        workflow = _substitute_workflow(workflow, subs)
        prompt_id = await self.submit_workflow(workflow)
        record = await self.wait_for_completion(prompt_id, poll_interval=poll_interval)
        texts = self.parse_text_outputs(record)
        if not texts:
            raise RuntimeError(
                f"No text output found in history for {prompt_id}. "
                f"Install ComfyUI-Custom-Scripts (pysssss) for the ShowText node, "
                f"or check that the workflow's terminal node exposes a text UI output. "
                f"Raw outputs: {record.get('outputs')}"
            )
        return "\n".join(texts)


# ----------------------------------------------------------------------
# Workflow JSON helpers (module-level so they're easy to test)
# ----------------------------------------------------------------------

def _load_workflow(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


_placeholder_image_path: Optional[str] = None


def _get_placeholder_input_image() -> str:
    """Return path to a 1024x1024 gray PNG, creating it lazily on first call.

    Used as a stand-in for `LoadImage` when the caller has no source image
    (text-only prompt). The edit workflows use `KSampler denoise=1.0`, so the
    placeholder's pixels are ignored — only the latent shape (i.e. the output
    canvas size) matters.
    """
    global _placeholder_image_path
    if _placeholder_image_path and Path(_placeholder_image_path).exists():
        return _placeholder_image_path
    from PIL import Image
    cache_dir = Path.home() / ".cache" / "qwen-image-agent"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / "placeholder_1024.png"
    Image.new("RGB", (1024, 1024), (128, 128, 128)).save(p, format="PNG")
    _placeholder_image_path = str(p)
    return _placeholder_image_path


def _substitute_workflow(workflow: Dict[str, Any], subs: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively replace template tokens like __PROMPT__ inside the workflow JSON.

    Handles two cases that show up in ComfyUI API-format workflows:
      1. Plain string substitution in any field value.
      2. A special {"__INPUT_IMAGE__": True} or {"__INPUT_IMAGE_<N>__": True}
         marker that splits into {"image": "<uploaded name>", "type": "input"}
         for LoadImage nodes. The numbered form is used by multi-image vision
         workflows built dynamically by QwenClient._run_vision_multi.
    """
    import re

    if isinstance(workflow, dict):
        # Special case: marker for image upload field (single or numbered).
        for key, val in workflow.items():
            if val is True and key in subs and (
                key == "__INPUT_IMAGE__" or re.fullmatch(r"__INPUT_IMAGE_\d+__", key)
            ):
                return {
                    "image": subs[key],
                    "type": "input",
                }
        return {k: _substitute_workflow(v, subs) for k, v in workflow.items()}
    if isinstance(workflow, list):
        return [_substitute_workflow(v, subs) for v in workflow]
    if isinstance(workflow, str):
        for token, value in subs.items():
            if token in workflow:
                # If the entire string is the token, preserve native type.
                if workflow == token:
                    return value
                workflow = workflow.replace(token, str(value))
        return workflow
    return workflow


def _walk_text_values(node: Any) -> list[str]:
    """Yield plausible text/string contents from a ComfyUI history output node.

    The history structure for string outputs varies: `ShowText|pysssss` puts
    text under `{"text": ["..."]}`, some custom nodes use `{"string": [...]}`,
    and a few emit `{"results": [{"text": "..."}]}`. We pick up any list whose
    elements are strings, plus bare string values, plus `text`/`value` keys.
    """
    found: list[str] = []

    if isinstance(node, str):
        if node.strip():
            found.append(node)
        return found

    if isinstance(node, list):
        # Direct list of strings (e.g. {"text": ["a", "b"]}).
        if all(isinstance(x, str) for x in node) and node:
            found.extend(s for s in node if s and s.strip())
            return found
        for item in node:
            found.extend(_walk_text_values(item))
        return found

    if isinstance(node, dict):
        # Preferred keys first (more reliable across node variants).
        for key in ("text", "string", "value", "response", "RESPONSE"):
            if key in node:
                found.extend(_walk_text_values(node[key]))
        # Then walk any remaining lists/dicts to catch nested shapes.
        for k, v in node.items():
            if k in ("text", "string", "value", "response", "RESPONSE"):
                continue
            if isinstance(v, (list, dict)):
                found.extend(_walk_text_values(v))
        return found

    return found
