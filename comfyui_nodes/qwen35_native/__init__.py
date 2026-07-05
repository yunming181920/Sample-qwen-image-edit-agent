"""Qwen35Native — ComfyUI custom node + HTTP routes for in-process Qwen3.5.

Replaces the llama-server subprocess approach. The model (Qwen3.5-4B BF16,
~9GB) is loaded once into the ComfyUI process via transformers, then kept
resident for the process's lifetime. CPU offload moves weights between VRAM
and system RAM (~3s each way) instead of killing+respawning a subprocess
(30-60s cold-start tax).

HTTP routes (added to ComfyUI's PromptServer):
  GET  /qwen35_native/state   -> {"loaded": bool, "device": "cpu"|"cuda"|null}
  POST /qwen35_native/to_cpu  -> moves model to CPU RAM (frees VRAM)
  POST /qwen35_native/to_cuda -> moves model to GPU (lazy-loads if needed)
  POST /qwen35_native/unload  -> fully drops the model (next call reloads)

The agent's QwenClient calls these around each LLM call to coordinate VRAM
sharing with the diffusion model.
"""

from __future__ import annotations

import asyncio
import logging

from aiohttp import web

from .node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Qwen35Native
from .manager import Qwen35Manager

log = logging.getLogger("qwen35_native_init")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "Qwen35Native"]


# Register HTTP routes on ComfyUI's PromptServer. The `try` block lets the
# module import cleanly outside ComfyUI (e.g. when running unit tests).
try:
    from server import PromptServer  # type: ignore

    mgr = Qwen35Manager.instance()

    @PromptServer.instance.routes.get("/qwen35_native/state")  # type: ignore[misc]
    async def _state(request: web.Request) -> web.Response:
        return web.json_response(mgr.state())

    @PromptServer.instance.routes.post("/qwen35_native/to_cpu")  # type: ignore[misc]
    async def _to_cpu(request: web.Request) -> web.Response:
        dt = await asyncio.to_thread(mgr.to_cpu)
        return web.json_response({"ok": True, "device": mgr.device, "elapsed_s": dt})

    @PromptServer.instance.routes.post("/qwen35_native/to_cuda")  # type: ignore[misc]
    async def _to_cuda(request: web.Request) -> web.Response:
        try:
            dt = await asyncio.to_thread(mgr.to_cuda)
            return web.json_response({"ok": True, "device": mgr.device, "elapsed_s": dt})
        except Exception as e:
            log.exception("/qwen35_native/to_cuda failed")
            return web.json_response({"ok": False, "error": str(e)}, status=500)

    @PromptServer.instance.routes.post("/qwen35_native/unload")  # type: ignore[misc]
    async def _unload(request: web.Request) -> web.Response:
        await asyncio.to_thread(mgr.unload)
        return web.json_response({"ok": True, **mgr.state()})

    log.info("Qwen35Native routes registered on PromptServer")
except ImportError:
    log.debug("Not running inside ComfyUI; routes skipped")
except Exception as e:  # pragma: no cover
    log.warning("Failed to register Qwen35Native routes: %s", e)
