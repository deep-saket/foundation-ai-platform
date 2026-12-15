#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PID_FILE="$PROJECT_DIR/run/diffusion-serving.pid"

if [ ! -s "$PID_FILE" ]; then
  echo "DiffusionGemma is not running."
  exit 0
fi
PID=$(sed -n '1p' "$PID_FILE")
COMMAND=$(ps -p "$PID" -o command= 2>/dev/null || true)
case "$COMMAND" in
  *mlx-serve*8090*) ;;
  "") printf '' >"$PID_FILE"; echo "Removed stale PID file."; exit 0 ;;
  *) echo "Refusing to stop unexpected PID $PID: $COMMAND" >&2; exit 1 ;;
esac

kill "$PID"
COUNT=0
while kill -0 "$PID" 2>/dev/null && [ "$COUNT" -lt 60 ]; do
  sleep 1
  COUNT=$((COUNT + 1))
done
if kill -0 "$PID" 2>/dev/null; then
  echo "DiffusionGemma did not stop within 60 seconds." >&2
  exit 1
fi
printf '' >"$PID_FILE"
echo "DiffusionGemma stopped."

