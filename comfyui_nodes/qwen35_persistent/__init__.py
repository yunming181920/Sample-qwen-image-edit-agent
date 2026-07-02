"""Qwen35Persistent — ComfyUI custom node that keeps a llama-server subprocess
alive inside ComfyUI's process tree.

First inference call lazily spawns `llama-server` with the Qwen3.5 GGUF model;
subsequent calls reuse the loaded model (~3s vs 30-60s cold load).
"""

from .node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Qwen35Persistent

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "Qwen35Persistent"]
