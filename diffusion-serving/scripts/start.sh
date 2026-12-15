#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PID_FILE="$PROJECT_DIR/run/diffusion-serving.pid"
LOG_FILE="$PROJECT_DIR/run/diffusion-serving.log"
PORT=8090

mkdir -p "$PROJECT_DIR/run"
if [ -s "$PID_FILE" ] && kill -0 "$(sed -n '1p' "$PID_FILE")" 2>/dev/null; then
  echo "DiffusionGemma is already running (PID $(sed -n '1p' "$PID_FILE"))."
  exit 0
fi
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already in use." >&2
  exit 1
fi

nohup "$PROJECT_DIR/.venv/bin/diffusion-serve" serve >"$LOG_FILE" 2>&1 &
SERVER_PID=$!
printf '%s\n' "$SERVER_PID" >"$PID_FILE"
echo "Starting DiffusionGemma (PID $SERVER_PID); logs: $LOG_FILE"

DEADLINE=$(( $(date +%s) + 900 ))
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "DiffusionGemma exited during startup. See $LOG_FILE" >&2
    exit 1
  fi
  if curl -fsS --max-time 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "DiffusionGemma is ready at http://127.0.0.1:$PORT"
    exit 0
  fi
  sleep 2
done

echo "Timed out waiting for DiffusionGemma readiness." >&2
exit 1

