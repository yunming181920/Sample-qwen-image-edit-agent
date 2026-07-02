# Qwen35Persistent — ComfyUI custom node

ComfyUI node that runs Qwen3.5 (text + vision) via a persistent `llama-server` subprocess living inside ComfyUI's process tree. First call loads the model once; subsequent calls reuse it.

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

The custom node reads its configuration from environment variables (ComfyUI's process environment, not the agent's). Put these in the project's `.env` and run ComfyUI from the project root so `python-dotenv` loads them:

| Var | Default | Purpose |
|---|---|---|
| `QWEN35_LLBIN` | `/home/user/github/llama.cpp/build/bin/llama-server` | llama-server binary |
| `QWEN35_MODEL` | `…/models/LLM/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` | GGUF model path |
| `QWEN35_MMPROJ` | `…/models/LLM/Qwen3.5-9B-GGUF/mmproj-BF16.gguf` | Projector weights |
| `QWEN35_HOST` | `127.0.0.1` | Bind host |
| `QWEN35_PORT` | `8082` | HTTP port (avoids 8188=ComfyUI, 8080=legacy) |
| `QWEN35_NGL` | `99` | GPU layers (-ngl) |
| `QWEN35_CTX` | `8192` | Context size (-c) |
| `QWEN35_START_TIMEOUT` | `180` | Health-probe timeout (seconds) |

## Logs

Subprocess stdout/stderr land in `/tmp/qwen35-llama-server.log` (truncated on each restart).

## Behavior notes

- The subprocess is started lazily on the first inference call, not at ComfyUI startup. Restarting ComfyUI frees VRAM until the first request.
- If port `8082` is already occupied by a healthy llama-server, the node adopts the existing process instead of spawning a new one.
- Single-slot (`-np 1`) on purpose: the agent's calls are sequential, and dividing context across slots would starve vision requests.
- The subprocess is terminated via SIGTERM (then SIGKILL on timeout) when ComfyUI exits, via `atexit`.

## Troubleshooting

- **`Qwen35Persistent` missing from `/object_info`** — check ComfyUI's startup log; an `ImportError` in this package will silently skip registration. The most common cause is a missing `httpx` in ComfyUI's venv (`pip install httpx`).
- **`port 8082 occupied by non-llama-server process`** — change `QWEN35_PORT` in `.env` and restart ComfyUI.
- **First LLM call times out at 180 s** — cold disk cache; raise `QWEN35_START_TIMEOUT`.
- **Response text empty / only reasoning content** — the node already passes `-rea off --reasoning-format deepseek`; if you patch the flags and break this, content will land in `reasoning_content` instead. The client falls back to that field, so it should still work.
