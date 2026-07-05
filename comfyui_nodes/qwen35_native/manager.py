"""Qwen35Manager — singleton holding Qwen3.5 in-process, with real CPU offload.

Replaces the llama-server subprocess. The model is a torch nn.Module held by
this singleton; offload means `model.to('cpu')` (weights move to system RAM,
~3s for a 9GB BF16 4B model on PCIe gen4) instead of killing the process and
paying a 30-60s disk reload.

VRAM math on a 16GB GPU: Qwen3.5-4B (BF16) takes ~9GB; the diffusion model
(Qwen-Image-Edit) needs ~12-14GB. They cannot safely coexist. So the agent
calls `to_cuda()` before each LLM call and `to_cpu()` after — round trip ~6s,
vs the 30-60s cold-start tax of the old kill+respawn approach.

Thread-safety: every public method acquires `_lock`. ComfyUI's worker
threads, the HTTP route handlers, and any background idle-timer thread all
serialize on it, so we never race a `to(cpu)` against a `generate()`.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import torch

log = logging.getLogger("qwen35_native")

DEFAULT_MODEL_DIR = "/home/user/github/ComfyUI/models/LLM/Qwen3.5-4B"


class Qwen35Manager:
    _instance: Optional["Qwen35Manager"] = None
    _singleton_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "Qwen35Manager":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        self.model_dir = os.getenv("QWEN35_NATIVE_MODEL_DIR", DEFAULT_MODEL_DIR)
        self.model: Optional[Any] = None
        self.processor: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self._device: str = "cpu"  # virtual; truthful once model is loaded
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @property
    def device(self) -> str:
        return self._device

    def is_loaded(self) -> bool:
        return self.model is not None

    def state(self) -> dict:
        return {
            "loaded": self.is_loaded(),
            "device": self._device if self.is_loaded() else None,
            "model_dir": self.model_dir,
        }

    def ensure_loaded(self) -> None:
        """Lazy-load on first call. Subsequent calls are a no-op."""
        with self._lock:
            if self.model is not None:
                return
            self._load_locked()

    def _load_locked(self) -> None:
        # Force offline mode for HF Hub — the model is local; don't phone
        # home for trust/version checks (fails behind GFW).
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
        )

        if not Path(self.model_dir).exists():
            raise FileNotFoundError(f"Qwen3.5 model dir not found: {self.model_dir}")

        t0 = time.time()
        log.info("Qwen35Manager: loading from %s ...", self.model_dir)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_dir,
            dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_dir, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)
        self._device = "cuda"
        log.info("Qwen35Manager: loaded in %.1fs (now on %s)", time.time() - t0, self._device)

    def unload(self) -> None:
        """Drop the model entirely. Next call to ensure_loaded() reloads from disk."""
        with self._lock:
            self.model = None
            self.processor = None
            self.tokenizer = None
            self._device = "cpu"
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        log.info("Qwen35Manager: unloaded")

    # ------------------------------------------------------------------
    # Offload
    # ------------------------------------------------------------------

    def to_cpu(self) -> float:
        """Move weights GPU → CPU RAM. Returns elapsed seconds.

        No-op if already on CPU or not loaded. Frees VRAM for the diffusion
        model; the model itself stays alive in process memory (no disk reload
        on the next call).
        """
        with self._lock:
            if self.model is None or self._device == "cpu":
                return 0.0
            t0 = time.time()
            with torch.no_grad():
                self.model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            self._device = "cpu"
            dt = time.time() - t0
            log.info("Qwen35Manager: GPU→CPU in %.2fs", dt)
            return dt

    def to_cuda(self) -> float:
        """Move weights CPU → GPU. Returns elapsed seconds.

        Lazy-loads on first call. No-op if already on GPU.
        """
        with self._lock:
            if self.model is None:
                self._load_locked()
                return 0.0  # _load_locked already on cuda
            if self._device == "cuda":
                return 0.0
            t0 = time.time()
            with torch.no_grad():
                self.model.to("cuda")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._device = "cuda"
            dt = time.time() - t0
            log.info("Qwen35Manager: CPU→GPU in %.2fs", dt)
            return dt

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        messages: list[dict],
        images: Optional[list] = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repeat_penalty: float = 1.0,
        enable_thinking: bool = False,
    ) -> str:
        """Run one generation. `messages` is OpenAI-style; images are PIL or paths.

        Caller is responsible for calling `to_cuda()` first — we do NOT
        auto-promote the model to GPU here, because that would hide the
        cold-start cost from the agent's telemetry.
        """
        with self._lock:
            self.ensure_loaded()
            if self._device != "cuda":
                # Defensive: caller forgot to move to GPU. Move now.
                self.to_cuda()

            assert self.processor is not None and self.tokenizer is not None
            assert self.model is not None

            # Build chat messages, injecting images into the last user turn.
            chat = []
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                chat.append({"role": role, "content": content})

            # If images were passed, attach them to the LAST user message.
            pil_images: list = []
            if images:
                last_user = next(
                    (mm for mm in reversed(chat) if mm["role"] == "user"),
                    None,
                )
                if last_user is not None:
                    parts: list = []
                    for img in images:
                        pil = _to_pil(img)
                        pil_images.append(pil)
                        parts.append({"type": "image", "image": pil})
                    parts.append({"type": "text", "text": last_user["content"]})
                    last_user["content"] = parts

            prompt_text = self.processor.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            inputs = self.processor(
                text=prompt_text,
                images=pil_images or None,
                return_tensors="pt",
            )
            model_device = next(self.model.parameters()).device
            inputs = {
                k: v.to(model_device) if torch.is_tensor(v) else v
                for k, v in inputs.items()
            }

            stop_tokens = [self.tokenizer.eos_token_id]
            eot = getattr(self.tokenizer, "eot_id", None)
            if eot is not None:
                stop_tokens.append(eot)

            # transformers 5.x rejects temperature=0 with do_sample=True.
            # Callers in planner/grounding pass temperature=0.0 to request
            # deterministic (greedy) decoding — translate that intent.
            temp = float(temperature)
            if temp <= 0.0:
                gen_kwargs = dict(do_sample=False)
            else:
                gen_kwargs = dict(
                    do_sample=True,
                    temperature=temp,
                    top_p=float(top_p),
                    top_k=int(top_k),
                )

            out = self.model.generate(
                **inputs,
                max_new_tokens=int(max_tokens),
                repetition_penalty=float(repeat_penalty),
                eos_token_id=stop_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                **gen_kwargs,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            in_len = inputs["input_ids"].shape[-1]
            gen = out[0, in_len:]
            text = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
            # Qwen3.5 may still emit a <think>...</think> block even with
            # enable_thinking=False on some chat-template versions. Strip it
            # so the planner sees clean JSON / text.
            import re
            text = re.sub(r"<think[^>]*>.*?</think>\s*", "", text, flags=re.DOTALL | re.IGNORECASE)
            return text.strip()


def _to_pil(tensor_or_path: Any) -> Any:
    """Accept a ComfyUI IMAGE tensor [N,H,W,C] in [0,1], a file path, or a PIL.Image."""
    from PIL import Image
    import numpy as np

    if isinstance(tensor_or_path, Image.Image):
        return tensor_or_path
    if isinstance(tensor_or_path, (str, Path)):
        return Image.open(tensor_or_path).convert("RGB")
    if isinstance(tensor_or_path, torch.Tensor):
        t = tensor_or_path
        if t.dim() == 4:
            t = t[0]
        arr = (t.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    raise TypeError(f"Unsupported image type: {type(tensor_or_path)}")
