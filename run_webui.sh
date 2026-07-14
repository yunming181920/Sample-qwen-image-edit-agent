#!/usr/bin/env bash
# Launch the Streamlit webui with ComfyUI and llama-server brought up
# automatically.
#
# Default flow:
#   1. If ComfyUI is already reachable on $COMFYUI_HOST:$COMFYUI_PORT, reuse it.
#      Otherwise: activate the comfyui conda env, start ComfyUI in the
#      background (logs -> logs/comfyui.log), wait for it to be ready.
#   2. If llama-server is already reachable on $LLAMACPP_HOST:$LLAMACPP_PORT,
#      reuse it. Otherwise: start it in the background with the Qwen3.6-27B
#      model + mmproj (logs -> logs/llama-server.log), wait for /health.
#   3. Run `streamlit run streamlit_app.py` in the foreground.
#   4. On exit (Ctrl+C or normal), kill ComfyUI and llama-server if this
#      script started them.
#
# Flags:
#   --keep-comfyui    don't kill ComfyUI when Streamlit exits
#   --no-comfyui      skip ComfyUI start/reuse (assume it's running elsewhere)
#   --keep-llamacpp   don't kill llama-server when Streamlit exits
#   --no-llamacpp     skip llama-server start/reuse (assume it's running elsewhere)
#
# Common overrides (set via env var before invoking the script):
#   COMFYUI_HOME      (default: /home/user/github/ComfyUI)
#   COMFYUI_ENV       (default: comfyui)
#   COMFYUI_HOST      (default: 127.0.0.1)
#   COMFYUI_PORT      (default: 8188)
#   COMFYUI_ARGS      (default: the project's standard launch flags)
#
#   LLAMACPP_HOME     (default: /home/user/github/llama.cpp)
#   LLAMACPP_HOST     (default: 127.0.0.1)
#   LLAMACPP_PORT     (default: 8081)
#   LLAMACPP_MODEL_PATH   (default: /mnt/sdb2/models/Qwen3.6-27B/Qwen3.6-27B-Q3_K_S.gguf)
#   LLAMACPP_MMPROJ_PATH  (default: /mnt/sdb2/models/Qwen3.6-27B/mmproj-BF16.gguf)
#   LLAMACPP_NGL      (default: 99)
#   LLAMACPP_CTX      (default: 8192; 16GB cards OOM at 32k with 27B+mmproj)
#   LLAMACPP_EXTRA_ARGS (default: --jinja -np 1)

set -euo pipefail

# --- Config (override via env vars) ---
COMFYUI_HOME="${COMFYUI_HOME:-/home/user/github/ComfyUI}"
COMFYUI_ENV="${COMFYUI_ENV:-comfyui}"
COMFYUI_HOST="${COMFYUI_HOST:-127.0.0.1}"
COMFYUI_PORT="${COMFYUI_PORT:-8188}"
COMFYUI_ARGS="${COMFYUI_ARGS:---use-flash-attention --async-offload 2 --enable-dynamic-vram --supports-fp8-compute --default-hashing-function md5 --mmap-torch-files}"

LLAMACPP_HOME="${LLAMACPP_HOME:-/home/user/github/llama.cpp}"
LLAMACPP_BIN="$LLAMACPP_HOME/build/bin/llama-server"
LLAMACPP_HOST="${LLAMACPP_HOST:-127.0.0.1}"
LLAMACPP_PORT="${LLAMACPP_PORT:-8081}"
LLAMACPP_MODEL_PATH="${LLAMACPP_MODEL_PATH:-/mnt/sdb2/models/Qwen3.6-27B/Qwen3.6-27B-Q3_K_S.gguf}"
LLAMACPP_MMPROJ_PATH="${LLAMACPP_MMPROJ_PATH:-/mnt/sdb2/models/Qwen3.6-27B/mmproj-BF16.gguf}"
LLAMACPP_NGL="${LLAMACPP_NGL:-99}"
# 16GB: -c 8192 -np 1 is the floor — 27B Q3_K_S + mmproj + 32k ctx OOMs on the
# first vision call (CUBLAS_STATUS_ALLOC_FAILED). Bump back up only on >=24GB.
LLAMACPP_CTX="${LLAMACPP_CTX:-8192}"
LLAMACPP_EXTRA_ARGS="${LLAMACPP_EXTRA_ARGS:---jinja -np 1}"

# Startup wait timeout in seconds (per server).
COMFYUI_START_TIMEOUT="${COMFYUI_START_TIMEOUT:-180}"
LLAMACPP_START_TIMEOUT="${LLAMACPP_START_TIMEOUT:-300}"  # 12 GB Q3_K_S takes a while to load

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$REPO_ROOT/logs"
COMFYUI_LOG="$LOG_DIR/comfyui.log"
LLAMACPP_LOG="$LOG_DIR/llama-server.log"

mkdir -p "$LOG_DIR"

KEEP_COMFYUI=0
NO_COMFYUI=0
KEEP_LLAMACPP=0
NO_LLAMACPP=0
for arg in "$@"; do
  case "$arg" in
    --keep-comfyui)   KEEP_COMFYUI=1 ;;
    --no-comfyui)     NO_COMFYUI=1 ;;
    --keep-llamacpp)  KEEP_LLAMACPP=1 ;;
    --no-llamacpp)    NO_LLAMACPP=1 ;;
    *)
      echo "[run_webui] unknown argument: $arg" >&2
      echo "[run_webui] usage: $0 [--keep-comfyui] [--no-comfyui] [--keep-llamacpp] [--no-llamacpp]" >&2
      exit 2
      ;;
  esac
done

# --- Activate conda so we can switch envs ---
CONDA_BASE="$(conda info --base 2>/dev/null || echo /home/user/miniconda3)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

comfy_is_up() {
  curl -fsS -o /dev/null --max-time 2 "http://${COMFYUI_HOST}:${COMFYUI_PORT}/" 2>/dev/null
}

llamacpp_is_up() {
  curl -fsS -o /dev/null --max-time 2 "http://${LLAMACPP_HOST}:${LLAMACPP_PORT}/health" 2>/dev/null
}

COMFY_PID=""
LLAMACPP_PID=""
WE_STARTED_COMFY=0
WE_STARTED_LLAMACPP=0

cleanup() {
  if [[ "$WE_STARTED_LLAMACPP" == "1" && -n "$LLAMACPP_PID" ]]; then
    if [[ "$KEEP_LLAMACPP" == "1" ]]; then
      echo "[run_webui] leaving llama-server running (pid $LLAMACPP_PID, log $LLAMACPP_LOG)"
    else
      echo "[run_webui] stopping llama-server (pid $LLAMACPP_PID)"
      kill "$LLAMACPP_PID" 2>/dev/null || true
      wait "$LLAMACPP_PID" 2>/dev/null || true
    fi
  fi
  if [[ "$WE_STARTED_COMFY" == "1" && -n "$COMFY_PID" ]]; then
    if [[ "$KEEP_COMFYUI" == "1" ]]; then
      echo "[run_webui] leaving ComfyUI running (pid $COMFY_PID, log $COMFYUI_LOG)"
    else
      echo "[run_webui] stopping ComfyUI (pid $COMFY_PID)"
      kill "$COMFY_PID" 2>/dev/null || true
      wait "$COMFY_PID" 2>/dev/null || true
    fi
  fi
}
trap cleanup EXIT INT TERM

# --- Bring up ComfyUI if needed ---
if [[ "$NO_COMFYUI" == "1" ]]; then
  echo "[run_webui] --no-comfyui set; assuming ComfyUI is reachable at http://${COMFYUI_HOST}:${COMFYUI_PORT}"
elif comfy_is_up; then
  echo "[run_webui] ComfyUI already running at http://${COMFYUI_HOST}:${COMFYUI_PORT} — reusing"
else
  if [[ ! -d "$COMFYUI_HOME" ]]; then
    echo "[run_webui] COMFYUI_HOME not found: $COMFYUI_HOME" >&2
    exit 1
  fi
  echo "[run_webui] starting ComfyUI in '$COMFYUI_ENV' env (log: $COMFYUI_LOG)"
  # shellcheck disable=SC2086
  (
    conda activate "$COMFYUI_ENV"
    cd "$COMFYUI_HOME"
    exec python main.py --listen "$COMFYUI_HOST" --port "$COMFYUI_PORT" $COMFYUI_ARGS
  ) > "$COMFYUI_LOG" 2>&1 &
  COMFY_PID=$!
  WE_STARTED_COMFY=1
  echo "[run_webui] ComfyUI pid: $COMFY_PID"

  echo -n "[run_webui] waiting for ComfyUI to be ready"
  for i in $(seq 1 "$COMFYUI_START_TIMEOUT"); do
    if comfy_is_up; then
      echo " ok"
      break
    fi
    if ! kill -0 "$COMFY_PID" 2>/dev/null; then
      echo ""
      echo "[run_webui] ComfyUI process exited unexpectedly. Last 40 log lines:" >&2
      tail -40 "$COMFYUI_LOG" >&2 || true
      exit 1
    fi
    echo -n "."
    sleep 1
    if [[ $i -eq "$COMFYUI_START_TIMEOUT" ]]; then
      echo ""
      echo "[run_webui] timeout after ${COMFYUI_START_TIMEOUT}s waiting for ComfyUI. Last 40 log lines:" >&2
      tail -40 "$COMFYUI_LOG" >&2 || true
      exit 1
    fi
  done
fi

# --- Bring up llama-server if needed ---
if [[ "$NO_LLAMACPP" == "1" ]]; then
  echo "[run_webui] --no-llamacpp set; assuming llama-server is reachable at http://${LLAMACPP_HOST}:${LLAMACPP_PORT}"
elif llamacpp_is_up; then
  echo "[run_webui] llama-server already running at http://${LLAMACPP_HOST}:${LLAMACPP_PORT} — reusing"
else
  if [[ ! -x "$LLAMACPP_BIN" ]]; then
    echo "[run_webui] llama-server binary not found or not executable: $LLAMACPP_BIN" >&2
    exit 1
  fi
  if [[ ! -f "$LLAMACPP_MODEL_PATH" ]]; then
    echo "[run_webui] model file not found: $LLAMACPP_MODEL_PATH" >&2
    exit 1
  fi
  echo "[run_webui] starting llama-server (log: $LLAMACPP_LOG)"
  # GGML_CUDA_REGISTER_HOST=1 enables pinned host memory so park (GPU->host)
  # and unpark (host->GPU) hit PCIe DMA bandwidth instead of malloc'd memcpy.
  #
  # LD_LIBRARY_PATH: prepend the freshly-built bin/ and /opt/rocm/lib so the
  # HIP-enabled llama-server (libggml-hip.so + libamdhip64.so) wins over any
  # CPU-only llama.cpp install the user may have on the global LD path
  # (e.g. ~/tools/llama.cpp from .bashrc). Without this, llama-server loads
  # the old CPU-only libggml and --list-devices returns nothing.
  LLAMACPP_LIB_DIR="$(dirname "$LLAMACPP_BIN")"
  (
    exec env GGML_CUDA_REGISTER_HOST=1 \
      LD_LIBRARY_PATH="$LLAMACPP_LIB_DIR:/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      "$LLAMACPP_BIN" \
        -m "$LLAMACPP_MODEL_PATH" \
        --mmproj "$LLAMACPP_MMPROJ_PATH" \
        -ngl "$LLAMACPP_NGL" \
        -c "$LLAMACPP_CTX" \
        --host "$LLAMACPP_HOST" \
        --port "$LLAMACPP_PORT" \
        $LLAMACPP_EXTRA_ARGS
  ) > "$LLAMACPP_LOG" 2>&1 &
  LLAMACPP_PID=$!
  WE_STARTED_LLAMACPP=1
  echo "[run_webui] llama-server pid: $LLAMACPP_PID"

  echo -n "[run_webui] waiting for llama-server to be ready"
  for i in $(seq 1 "$LLAMACPP_START_TIMEOUT"); do
    if llamacpp_is_up; then
      echo " ok"
      break
    fi
    if ! kill -0 "$LLAMACPP_PID" 2>/dev/null; then
      echo ""
      echo "[run_webui] llama-server process exited unexpectedly. Last 40 log lines:" >&2
      tail -40 "$LLAMACPP_LOG" >&2 || true
      exit 1
    fi
    echo -n "."
    sleep 1
    if [[ $i -eq "$LLAMACPP_START_TIMEOUT" ]]; then
      echo ""
      echo "[run_webui] timeout after ${LLAMACPP_START_TIMEOUT}s waiting for llama-server. Last 40 log lines:" >&2
      tail -40 "$LLAMACPP_LOG" >&2 || true
      exit 1
    fi
  done
fi

# --- Launch Streamlit in the foreground (same env) ---
echo "[run_webui] launching Streamlit"
conda activate "$COMFYUI_ENV"
cd "$REPO_ROOT"
exec streamlit run streamlit_app.py
