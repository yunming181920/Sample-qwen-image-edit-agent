"""Ideogram Magic Prompt client — expands a plain prompt into Ideogram's
structured JSON caption format via the free hosted API at
api.ideogram.ai/v1/ideogram-v4/magic-prompt.

We vendor the call by importing `magic_prompt.py` directly from the local
Ideogram4 repo (default /home/user/github/ideogram4). The repo's package
__init__ pulls in `bitsandbytes` and other heavy deps that the comfyui env
doesn't have; we sidestep that by registering a stub `ideogram4` package
in sys.modules and loading only `caption_verifier.py` and `magic_prompt.py`
via importlib. Together those two modules import only stdlib + `requests`.

Used on the TEXT_TO_IMAGE path: after the agent's ContentPlanner rewrites
the user's prompt, this client further expands it into the JSON caption
shape the local Ideogram4 ComfyUI workflow expects as CLIPTextEncode.text.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import types
from pathlib import Path
from typing import Any, Optional

from config import settings

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Isolated module loader — bypasses ideogram4/__init__.py heavy imports.
# ----------------------------------------------------------------------

def _load_magic_prompt_module(repo_path: str | Path):
    """Load ideogram4.magic_prompt without triggering the package __init__.

    Returns the `magic_prompt` module object. Side effect: registers a stub
    `ideogram4` package + the two child modules in sys.modules so subsequent
    `from ideogram4.magic_prompt import ...` calls reuse the cached modules.
    """
    src = Path(repo_path) / "src"
    pkg_root = src / "ideogram4"
    if not (pkg_root / "magic_prompt.py").is_file():
        raise FileNotFoundError(
            f"magic_prompt.py not found under {pkg_root}. "
            f"Set IDEOGRAM4_REPO_PATH to point at your ideogram4 checkout."
        )

    # Stub the parent package so `from ideogram4.X import Y` resolves without
    # running the real (heavy) __init__.py. __path__ must be set so Python
    # treats it as a package.
    if "ideogram4" not in sys.modules or not getattr(sys.modules["ideogram4"], "__is_stub__", False):
        pkg = types.ModuleType("ideogram4")
        pkg.__path__ = [str(pkg_root)]
        pkg.__is_stub__ = True  # type: ignore[attr-defined]
        sys.modules["ideogram4"] = pkg
    else:
        pkg = sys.modules["ideogram4"]

    def _load_sub(module_short_name: str, filename: str):
        full = pkg_root / filename
        full_name = f"ideogram4.{module_short_name}"
        # Already loaded — reuse.
        if full_name in sys.modules:
            return sys.modules[full_name]
        spec = importlib.util.spec_from_file_location(full_name, full)
        if spec is None or spec.loader is None:
            raise ImportError(f"could not build spec for {full_name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        setattr(pkg, module_short_name, module)  # so `ideogram4.caption_verifier` attribute lookups work
        spec.loader.exec_module(module)
        return module

    # caption_verifier must load first — magic_prompt imports from it at top.
    _load_sub("caption_verifier", "caption_verifier.py")
    return _load_sub("magic_prompt", "magic_prompt.py")


# ----------------------------------------------------------------------
# Client wrapper
# ----------------------------------------------------------------------


class IdeogramMagicPromptClient:
    """Expand plain prompts into Ideogram JSON captions via the hosted API.

    Lazy: the magic_prompt module and the underlying Ideogram4MagicPromptV1
    instance are constructed on first use, so importing this module is free.
    Failures during construction (missing key, network, repo path) are raised
    eagerly from `expand()` so callers can degrade gracefully per-call.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        timeout: float = 120.0,
        repo_path: Optional[str] = None,
    ):
        self.api_key = (api_key if api_key is not None else settings.ideogram_api_key).strip()
        self.aspect_ratio = aspect_ratio or settings.ideogram_magic_prompt_aspect_ratio
        self.timeout = float(timeout)
        self.repo_path = repo_path or settings.ideogram4_repo_path
        self._impl: Any = None  # Ideogram4MagicPromptV1 instance, lazily built

    @property
    def enabled(self) -> bool:
        return bool(
            settings.ideogram_magic_prompt_enabled
            and self.api_key
            and Path(self.repo_path).expanduser().is_dir()
        )

    def _ensure_impl(self) -> Any:
        if self._impl is not None:
            return self._impl
        if not self.api_key:
            raise RuntimeError(
                "IDEOGRAM_API_KEY is empty. Set it in .env or unset "
                "IDEOGRAM_MAGIC_PROMPT_ENABLED to skip magic-prompt enhancement."
            )
        mp_module = _load_magic_prompt_module(self.repo_path)
        cls = getattr(mp_module, "Ideogram4MagicPromptV1", None)
        if cls is None:
            raise RuntimeError(
                f"Ideogram4MagicPromptV1 not found in magic_prompt module "
                f"loaded from {self.repo_path}"
            )
        self._impl = cls(api_key=self.api_key, timeout=self.timeout)
        return self._impl

    def expand(self, prompt: str, aspect_ratio: Optional[str] = None) -> str:
        """Rewrite `prompt` into Ideogram's JSON caption as a minified string.

        Raises RuntimeError if the API key is missing or the API call fails.
        Callers should catch and fall back to the raw prompt.
        """
        impl = self._ensure_impl()
        ar = aspect_ratio or self.aspect_ratio or "1:1"
        logger.info(
            f"Ideogram Magic Prompt expand: prompt_chars={len(prompt)} aspect_ratio={ar}"
        )
        return impl.expand(prompt, aspect_ratio=ar)
