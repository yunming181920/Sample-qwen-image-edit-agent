# Qwen35Persistent — ComfyUI custom node

ComfyUI node that forwards Qwen3.5 (text + vision) calls to a `llama-server` HTTP endpoint. **The subprocess is no longer spawned by ComfyUI** — it's owned by the agent process via `agent/vlm_server.py`. ComfyUI just talks to whatever's running at `QWEN35_HOST:QWEN35_PORT`.

## Install

Symlink this directory into ComfyUI's `custom_nodes/`:

```bash
ln -s /home/user/github/qwen-image-agent/comfyui_nodes/qwen35_persistent \
      /home/user/github/ComfyUI/custom_nodes/qwen35_persistent
```

Restart ComfyUI. Verify the node is registered:

```bash
curl -s http://localhost:8188/object_info/Qwen35Persistent | head
```

## Environment

This node is a pure HTTP client. It reads only the host/port pair to know where `llama-server` lives; the agent process reads the full `QWEN35_*` set when spawning. Put these in the project's `.env` and run both ComfyUI and the agent from the project root so `python-dotenv` loads the same values into both.

| Var | Default | Read by | Purpose |
|---|---|---|---|
| `QWEN35_HOST` | `127.0.0.1` | ComfyUI + agent | llama-server bind host |
| `QWEN35_PORT` | `8082` | ComfyUI + agent | HTTP port (avoids 8188=ComfyUI, 8080=legacy) |
| `QWEN35_LLBIN` | `/home/user/github/llama.cpp/build/bin/llama-server` | agent only | llama-server binary |
| `QWEN35_MODEL` | `…/models/LLM/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` | agent only | GGUF model path |
| `QWEN35_MMPROJ` | `…/models/LLM/Qwen3.5-9B-GGUF/mmproj-BF16.gguf` | agent only | Projector weights |
| `QWEN35_NGL` | `99` | agent only | GPU layers (-ngl) |
| `QWEN35_CTX` | `8192` | agent only | Context size (-c) |
| `QWEN35_START_TIMEOUT` | `180` | agent only | Health-probe timeout (seconds) |
| `QWEN35_OFFLOAD_AFTER_CALL` | `1` | agent only | Kill subprocess after each call to free VRAM |
| `QWEN35_IDLE_TIMEOUT` | `30` | agent only | When offload is off, auto-kill after N idle seconds |

## Logs

Subprocess stdout/stderr land in `/tmp/qwen35-llama-server.log` (truncated on each spawn). The log file is created by the agent process, not ComfyUI.

## Behavior notes

- The Qwen35Persistent node is now a thin HTTP forwarder. If `llama-server` isn't running at `QWEN35_HOST:QWEN35_PORT`, every call will fail with a clear `RuntimeError: llama-server not reachable at …`.
- The agent's `QwenClient` wraps every public method with `VLMServer.ensure_running()` → call → `VLMServer.after_call()`. By default `after_call()` kills the subprocess so VRAM is freed for Qwen-Image-Edit.
- Single-slot (`-np 1`) on purpose: the agent's calls are sequential, and dividing context across slots would starve vision requests.

## Troubleshooting

- **`Qwen35Persistent` missing from `/object_info`** — check ComfyUI's startup log; an `ImportError` in this package will silently skip registration. The most common cause is a missing `httpx` in ComfyUI's venv (`pip install httpx`).
- **`RuntimeError: llama-server not reachable`** — the agent hasn't spawned it, or the spawned subprocess died. Check `/tmp/qwen35-llama-server.log`. Make sure you're going through `QwenClient` (which manages the lifecycle), not calling ComfyUI workflows directly.
- **`port 8082 occupied by non-llama-server process`** — change `QWEN35_PORT` in `.env` and update both processes.
- **First LLM call times out at 180 s** — cold disk cache; raise `QWEN35_START_TIMEOUT`.
- **Response text empty / only reasoning content** — the agent passes `-rea off --reasoning-format deepseek`; if you patch the flags and break this, content will land in `reasoning_content` instead. The client falls back to that field, so it should still work.
