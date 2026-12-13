#!/bin/bash
set -e

# Start the Next.js client and the two local FastAPI services. Dataset and
# vector-index preparation is explicit and is not repeated on every restart.
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!
python -m uvicorn backend.video_server:app --host 127.0.0.1 --port 8503 &
VIDEO_PID=$!
npm run start --prefix frontend -- --port 3000 &
WEB_PID=$!

cleanup() {
  kill "$WEB_PID" "$VIDEO_PID" "$API_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
wait "$WEB_PID"
