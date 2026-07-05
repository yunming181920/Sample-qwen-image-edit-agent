#!/usr/bin/env bash
# Launch the Streamlit webui with ComfyUI brought up automatically.
#
# Default flow:
#   1. If ComfyUI is already reachable on $COMFYUI_HOST:$COMFYUI_PORT, reuse it.
#   2. Otherwise: activate the comfyui conda env, start ComfyUI in the
#      background (logs -> logs/comfyui.log), wait for it to be ready.
#   3. Run `streamlit run streamlit_app.py` in the foreground.
#   4. On exit (Ctrl+C or normal), kill ComfyUI if this script started it.
#
# Flags:
#   --keep-comfyui   don't kill ComfyUI when Streamlit exits
#   --no-comfyui     skip ComfyUI start/reuse (assume it's running elsewhere)
#
# Common overrides (set via env var before invoking the script):
#   COMFYUI_HOME     (default: /home/user/github/ComfyUI)
#   COMFYUI_ENV      (default: comfyui)
#   COMFYUI_HOST     (default: 127.0.0.1)
#   COMFYUI_PORT     (default: 8188)
#   COMFYUI_ARGS     (default: the project's standard launch flags)

set -euo pipefail

# --- Config (override via env vars) ---
COMFYUI_HOME="${COMFYUI_HOME:-/home/user/github/ComfyUI}"
COMFYUI_ENV="${COMFYUI_ENV:-comfyui}"
COMFYUI_HOST="${COMFYUI_HOST:-127.0.0.1}"
COMFYUI_PORT="${COMFYUI_PORT:-8188}"
COMFYUI_ARGS="${COMFYUI_ARGS:---use-flash-attention --async-offload 2 --enable-dynamic-vram --supports-fp8-compute --default-hashing-function md5 --mmap-torch-files}"

# ComfyUI startup wait timeout in seconds.
COMFYUI_START_TIMEOUT="${COMFYUI_START_TIMEOUT:-180}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$REPO_ROOT/logs"
COMFYUI_LOG="$LOG_DIR/comfyui.log"

mkdir -p "$LOG_DIR"

KEEP_COMFYUI=0
NO_COMFYUI=0
for arg in "$@"; do
  case "$arg" in
    --keep-comfyui) KEEP_COMFYUI=1 ;;
    --no-comfyui)   NO_COMFYUI=1 ;;
    *)
      echo "[run_webui] unknown argument: $arg" >&2
      echo "[run_webui] usage: $0 [--keep-comfyui] [--no-comfyui]" >&2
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

COMFY_PID=""
WE_STARTED_COMFY=0

cleanup() {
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

# --- Launch Streamlit in the foreground (same env) ---
echo "[run_webui] launching Streamlit"
conda activate "$COMFYUI_ENV"
cd "$REPO_ROOT"
exec streamlit run streamlit_app.py
