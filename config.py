"""Project configuration: load env vars and expose typed settings."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    # VLM backend selector — runtime switchable from the Streamlit sidebar.
    #   "llamacpp"     -> llama-server Qwen3.6-27B + mmproj (default)
    #   "transformers" -> in-process Qwen3.5-4B via ComfyUI Qwen35Native node
    # make_qwen_client() accepts a few friendly spellings; the webui radio
    # emits exactly these two canonical tokens.
    vlm_backend: str = field(default_factory=lambda: os.getenv("VLM_BACKEND", "llamacpp"))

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

    # llama-server endpoint — runs Qwen3.6-27B + mmproj out of process.
    # Replaces the ComfyUI Qwen35Native node for the LLM/VLM role. The
    # server exposes our custom /offload/{park,unpark,state} routes that
    # wrap the llama_model_offload_to_cpu / reload_to_gpu C APIs added in
    # the user's llama.cpp fork (see examples/offload/README.md there).
    llamacpp_endpoint:      str = field(default_factory=lambda: os.getenv("LLAMACPP_ENDPOINT", "http://127.0.0.1:8081"))
    llamacpp_host:          str = field(default_factory=lambda: os.getenv("LLAMACPP_HOST", "127.0.0.1"))
    llamacpp_port:          int = field(default_factory=lambda: int(os.getenv("LLAMACPP_PORT", "8081")))
    llamacpp_model_path:    str = field(default_factory=lambda: os.getenv(
        "LLAMACPP_MODEL_PATH",
        "/mnt/sdb2/models/Qwen3.6-27B/Qwen3.6-27B-Q3_K_S.gguf",
    ))
    llamacpp_mmproj_path:   str = field(default_factory=lambda: os.getenv(
        "LLAMACPP_MMPROJ_PATH",
        "/mnt/sdb2/models/Qwen3.6-27B/mmproj-BF16.gguf",
    ))
    llamacpp_n_gpu_layers:  int = field(default_factory=lambda: int(os.getenv("LLAMACPP_NGL", "99")))
    llamacpp_ctx_size:      int = field(default_factory=lambda: int(os.getenv("LLAMACPP_CTX", "32768")))
    llamacpp_home:          str = field(default_factory=lambda: os.getenv("LLAMACPP_HOME", "/home/user/github/llama.cpp"))
    # Optional extra CLI flags passed to llama-server verbatim (e.g. "--jinja --reasoning-preserve").
    llamacpp_extra_args:    str = field(default_factory=lambda: os.getenv("LLAMACPP_EXTRA_ARGS", "--jinja"))


settings = Settings()
