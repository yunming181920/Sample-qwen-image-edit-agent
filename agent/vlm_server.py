"""VLMServer — llama-server subprocess lifecycle, owned by the agent process.

Architecture change (2026-07): llama-server used to be a child of the ComfyUI
process, spawned by the Qwen35Persistent custom node. It is now a sibling of
ComfyUI, spawned by whichever agent entrypoint (main.py / streamlit_app.py)
first needs VLM. The custom node in ComfyUI became a pure HTTP client (see
comfyui_nodes/qwen35_persistent/server.py) — it just connects to the endpoint
this module owns.

Offload policy
  `QWEN35_OFFLOAD_AFTER_CALL=1` (default) — kill the subprocess immediately
  after every chat_messages() call returns, so VRAM is freed for the
  image-edit model. The next call pays a ~30-60s cold-start tax. This is the
  "用完就 offloading 到 CPU" behavior for llama-server (it can't move weights
  to CPU in-place, so the equivalent is killing the process).

  `QWEN35_OFFLOAD_AFTER_CALL=0` — keep weights resident. The idle-timer
  (`QWEN35_IDLE_TIMEOUT`, default 30s) then kicks in: if no call hits the
  server for N seconds, the subprocess is killed to free VRAM.

Env vars (read by the agent process — same names as before, so existing
.env files keep working):

  QWEN35_LLBIN              path to llama-server binary
  QWEN35_MODEL              path to Qwen3.5 GGUF
  QWEN35_MMPROJ             path to mmproj projector weights
  QWEN35_HOST               bind host (default 127.0.0.1)
  QWEN35_PORT               HTTP port (default 8082)
  QWEN35_NGL                GPU layers (-ngl, default 99)
  QWEN35_CTX                context size (-c, default 8192)
  QWEN35_START_TIMEOUT      health-probe timeout in seconds (default 180)
  QWEN35_IDLE_TIMEOUT       auto-kill idle subprocess after N seconds (default 30, 0=disable)
  QWEN35_OFFLOAD_AFTER_CALL kill subprocess after every chat() call (default 1)
"""

from __future__ import annotations

import atexit
import logging
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import httpx

log = logging.getLogger("vlm_server")

DEFAULT_LLBIN = "/home/user/github/llama.cpp/build/bin/llama-server"
DEFAULT_MODEL = "/home/user/github/ComfyUI/models/LLM/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_MMPROJ = "/home/user/github/ComfyUI/models/LLM/Qwen3.5-9B-GGUF/mmproj-BF16.gguf"
DEFAULT_PORT = 8082
DEFAULT_HOST = "127.0.0.1"
DEFAULT_NGL = 99
DEFAULT_CTX = 8192
DEFAULT_START_TIMEOUT = 180
DEFAULT_IDLE_TIMEOUT = 30
DEFAULT_OFFLOAD_AFTER_CALL = True


class VLMServer:
    """Manages a single llama-server subprocess from the agent's process.

    Singleton — call `VLMServer.instance()`. The first call lazily reads env
    vars; subsequent calls return the same object. atexit guarantees the
    subprocess is SIGTERM'd on interpreter shutdown.
    """

    _instance: Optional["VLMServer"] = None
    _singleton_lock = threading.Lock()

    @classmethod
    def instance(cls) -> "VLMServer":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        self.bin_path = os.getenv("QWEN35_LLBIN", DEFAULT_LLBIN)
        self.model_path = os.getenv("QWEN35_MODEL", DEFAULT_MODEL)
        self.mmproj_path = os.getenv("QWEN35_MMPROJ", DEFAULT_MMPROJ)
        self.host = os.getenv("QWEN35_HOST", DEFAULT_HOST)
        self.port = int(os.getenv("QWEN35_PORT", str(DEFAULT_PORT)))
        self.ngl = int(os.getenv("QWEN35_NGL", str(DEFAULT_NGL)))
        self.ctx = int(os.getenv("QWEN35_CTX", str(DEFAULT_CTX)))
        self.start_timeout = int(os.getenv("QWEN35_START_TIMEOUT", str(DEFAULT_START_TIMEOUT)))
        self.idle_timeout = int(os.getenv("QWEN35_IDLE_TIMEOUT", str(DEFAULT_IDLE_TIMEOUT)))
        self.offload_after_call = _env_bool("QWEN35_OFFLOAD_AFTER_CALL", DEFAULT_OFFLOAD_AFTER_CALL)

        self._proc: Optional[subprocess.Popen] = None
        self._start_lock = threading.Lock()
        self._idle_timer: Optional[threading.Timer] = None
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def ensure_running(self) -> None:
        """Lazy-start the subprocess on first use; reuse thereafter.

        If a healthy llama-server is already bound to our port (e.g. the user
        is running one manually), adopt it instead of spawning a new one —
        same behavior as the old ComfyUI-side code.
        """
        if self.is_running():
            return
        if self._health_probe():
            # Someone else owns a healthy llama-server on our port; adopt it.
            # We won't manage its lifecycle (no _proc to SIGTERM).
            log.info("Adopting existing llama-server at %s", self.base_url)
            return
        with self._start_lock:
            if self.is_running():
                return
            self._start()

    def _start(self) -> None:
        if not self.model_path or not Path(self.model_path).exists():
            raise FileNotFoundError(f"QWEN35_MODEL not found: {self.model_path!r}")
        if not Path(self.bin_path).exists():
            raise FileNotFoundError(f"QWEN35_LLBIN not found: {self.bin_path!r}")
        if not self.mmproj_path or not Path(self.mmproj_path).exists():
            raise FileNotFoundError(f"QWEN35_MMPROJ not found: {self.mmproj_path!r}")

        if not self._port_free(self.port):
            # Port is taken but not by a healthy llama-server (we'd have
            # adopted it above). Bail rather than fight whatever's there.
            raise RuntimeError(
                f"Port {self.port} occupied by a non-llama-server process; "
                f"free it or set QWEN35_PORT to something else."
            )

        cmd = [
            self.bin_path,
            "-m", self.model_path,
            "--mmproj", self.mmproj_path,
            "-ngl", str(self.ngl),
            "-c", str(self.ctx),
            "--host", self.host,
            "--port", str(self.port),
            # Single slot: agent calls are sequential; -np N divides -c by N
            # per slot which starves vision requests (a 1440x1920 PNG is
            # ~2700 image tokens).
            "-np", "1",
            "-fa", "on",
            # Qwen-VL grounding accuracy needs >=1024 image tokens per image.
            "--image-min-tokens", "1024",
            # Force thinking off at server level — without this, the entire
            # response lands in `reasoning_content` and `content` stays empty.
            "-rea", "off",
            "--reasoning-format", "deepseek",
        ]
        log_path = Path("/tmp/qwen35-llama-server.log")
        log_file = log_path.open("w")
        self._proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        log.info("Started llama-server PID=%d, log -> %s", self._proc.pid, log_path)
        self._wait_ready(self.start_timeout)

    def _wait_ready(self, timeout: int) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server died at startup (code={self._proc.returncode}); "
                    f"see /tmp/qwen35-llama-server.log"
                )
            if self._health_probe():
                return
            time.sleep(2)
        raise TimeoutError(
            f"llama-server didn't become healthy in {timeout}s; "
            f"see /tmp/qwen35-llama-server.log"
        )

    def _health_probe(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    @staticmethod
    def _port_free(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return True
            except OSError:
                return False

    def stop(self) -> None:
        """Kill the subprocess to free VRAM. Safe to call repeatedly.

        This is the equivalent of `.to('cpu')` for a PyTorch model — llama-server
        can't move weights to CPU in-place, so offloading means killing the
        process. Next call to `ensure_running()` pays the cold-start tax.
        """
        self._cancel_idle_timer()
        if self._proc is None:
            return
        if self._proc.poll() is not None:
            self._proc = None
            return
        try:
            os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            self._proc = None
            return
        try:
            self._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._proc.wait()
        self._proc = None
        log.info("llama-server stopped (VRAM freed)")

    # Aliases — `offload` matches the user-facing semantic of freeing VRAM.
    offload = stop

    def arm_idle_timer(self) -> None:
        """Start (or restart) the idle-shutdown countdown.

        Only used when `QWEN35_OFFLOAD_AFTER_CALL=0` — the per-call mode
        calls `stop()` synchronously instead. QwenClient picks the right
        path based on the env flag.
        """
        if self.offload_after_call:
            return
        if self.idle_timeout <= 0:
            return
        self._cancel_idle_timer()
        t = threading.Timer(self.idle_timeout, self._on_idle_timeout)
        t.daemon = True
        t.start()
        self._idle_timer = t

    def _cancel_idle_timer(self) -> None:
        t = self._idle_timer
        self._idle_timer = None
        if t is not None:
            t.cancel()

    def _on_idle_timeout(self) -> None:
        if not self.is_running():
            return
        log.info(
            "idle-timeout (%ds) reached; stopping llama-server to free VRAM",
            self.idle_timeout,
        )
        self.stop()

    def after_call(self) -> None:
        """Hook called by QwenClient after every chat_messages() returns.

        - `QWEN35_OFFLOAD_AFTER_CALL=1` (default): synchronously kill the
          subprocess so VRAM is freed for the image-edit model immediately.
        - `QWEN35_OFFLOAD_AFTER_CALL=0`: arm the idle timer instead; the
          server stays warm for `QWEN35_IDLE_TIMEOUT` seconds, then dies.
        """
        if self.offload_after_call:
            self.stop()
        else:
            self.arm_idle_timer()


def _env_bool(name: str, default: bool) -> bool:
    """Parse an env var as a boolean. Empty/unset -> default."""
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")
