"""Project configuration: load env vars and expose typed settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    # Qwen3.5 sampling defaults — passed to the Qwen35Persistent node as
    # workflow substitutions. ComfyUI is the single backend for both text
    # and vision inference; the Qwen35Persistent custom node reads its own
    # subprocess config (QWEN35_LLBIN / QWEN35_MODEL / QWEN35_MMPROJ / ...)
    # directly from os.environ in the ComfyUI process.
    llm_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "1024")))
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.7")))
    llm_top_p: float = field(default_factory=lambda: float(os.getenv("LLM_TOP_P", "0.8")))
    llm_top_k: int = field(default_factory=lambda: int(os.getenv("LLM_TOP_K", "20")))
    llm_repeat_penalty: float = field(default_factory=lambda: float(os.getenv("LLM_REPEAT_PENALTY", "1.0")))

    # ComfyUI (single backend: image generation + Qwen3.5 inference).
    comfyui_endpoint: str = field(default_factory=lambda: os.getenv("COMFYUI_ENDPOINT", "http://localhost:8188"))
    comfyui_timeout: int = field(default_factory=lambda: int(os.getenv("COMFYUI_TIMEOUT", "1800")))

    # Feedback
    max_feedback_rounds: int = field(default_factory=lambda: int(os.getenv("MAX_FEEDBACK_ROUNDS", "3")))

    # Search
    web_search_limit: int = field(default_factory=lambda: int(os.getenv("WEB_SEARCH_LIMIT", "5")))
    image_search_limit: int = field(default_factory=lambda: int(os.getenv("IMAGE_SEARCH_LIMIT", "5")))

    # Workflow template — single-image Qwen-Image-Edit.
    workflow_path: str = field(default_factory=lambda: os.getenv(
        "WORKFLOW_PATH",
        os.path.join(os.path.dirname(__file__), "workflows", "qwen_image_edit.json"),
    ))
    # Multi-image workflow (TextEncodeQwenImageEditPlus) — used automatically
    # when web/image search returns usable reference images. Falls back to
    # `workflow_path` if the file is missing or no refs were downloaded.
    workflow_multi_path: str = field(default_factory=lambda: os.getenv(
        "WORKFLOW_MULTI_PATH",
        os.path.join(os.path.dirname(__file__), "workflows", "qwen_image_edit_multi.json"),
    ))
    # Text-to-image workflow (no LoadImage) — used by the TEXT_TO_IMAGE
    # scenario. Uses ComfyUI's EmptyImage node to provide a 1024x1024 black
    # canvas; KSampler's denoise=1.0 ignores its pixels. Falls back to
    # `workflow_path` (with the placeholder helper) if the file is missing
    # or the model rejects empty inputs.
    workflow_t2i_path: str = field(default_factory=lambda: os.getenv(
        "WORKFLOW_T2I_PATH",
        os.path.join(os.path.dirname(__file__), "workflows", "qwen_image_t2i.json"),
    ))
    # Qwen3.5 inference workflows (text + vision). Substituted by QwenClient
    # and run through ComfyUI's HTTP API; both terminate in ShowText|pysssss.
    qwen35_text_workflow_path: str = field(default_factory=lambda: os.getenv(
        "QWEN35_TEXT_WORKFLOW_PATH",
        os.path.join(os.path.dirname(__file__), "workflows", "qwen35_text.json"),
    ))
    qwen35_vision_workflow_path: str = field(default_factory=lambda: os.getenv(
        "QWEN35_VISION_WORKFLOW_PATH",
        os.path.join(os.path.dirname(__file__), "workflows", "qwen35_vision.json"),
    ))


settings = Settings()
