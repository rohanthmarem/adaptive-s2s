#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PORT="${PORT:-8765}"
OUT_DIR="${OUT_DIR:-$ROOT/data/prolific_pilot}"
COMPLETION_CODE="${COMPLETION_CODE:-INKLING_PILOT_DONE}"
MODE="${1:-tunnel}" # "local" for 2-min mic self-test, "tunnel" for HTTPS Prolific launch

cd "$ROOT"
PYTHONPATH=src .venv/bin/python tools/prolific_pilot/server.py \
  --host 127.0.0.1 \
  --port "$PORT" \
  --out "$OUT_DIR" \
  --completion-code "$COMPLETION_CODE" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

echo ""
echo "Local self-test URL:  http://127.0.0.1:$PORT/?PROLIFIC_PID=SELF_TEST_01"
echo "Live QA status JSON:  http://127.0.0.1:$PORT/api/status"
echo "Saving WAVs under:    $OUT_DIR"
echo "Completion code:      $COMPLETION_CODE"

if [[ "$MODE" == "local" ]]; then
  echo ""
  echo "Running in LOCAL self-test mode. Press Ctrl-C to stop."
  wait "$SERVER_PID"
  exit 0
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "ERROR: cloudflared not found. Install via 'brew install cloudflared' or run '$0 local'." >&2
  exit 1
fi

echo ""
echo "Starting Cloudflare Quick Tunnel (HTTPS) -> http://127.0.0.1:$PORT ..."
echo "Paste the printed https://*.trycloudflare.com URL into Prolific as:"
echo '  https://<tunnel-host>/?PROLIFIC_PID={{%PROLIFIC_PID%}}&STUDY_ID={{%STUDY_ID%}}&SESSION_ID={{%SESSION_ID%}}'
echo ""
cloudflared tunnel --url "http://127.0.0.1:$PORT" --no-autoupdate
