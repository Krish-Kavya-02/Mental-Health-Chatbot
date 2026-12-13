# Chat latency guidance

## Active path

- Recording submission transcribes asynchronously and sends recognized text once,
  without a second Send. Cancellation discards late results.
- Speech/reply clients reuse connections. Credentials and consent are checked per
  request rather than stored as shared authentication headers.
- Chat uses one sentence safety boundary. Explicit models avoid catalog lookup;
  short opening sentences allow earlier safe rendering.
- Twin preparation is off the initial message-paint path. Explicit help requests
  can use bounded retrieval; long narration alone does not trigger cold retrieval.
- Active work polls every 100 ms; idle conversations do not poll.

## Diagnose without recording content

`?nav=chat&debug=1` exposes numeric send-to-worker, STT, provider first-token,
first-safe-sentence, render and completion timings, plus model/fallback status.
It must not log prompts, recognized words, responses, credentials, or raw audio.

Chat Groq permission is separate from Video Start. The worker checks current
permission and the captured consent timestamp before upload and delivery.
Cancelled/revoked results must not submit. Already-uploaded audio cannot be unsent.
Unknown confidence is not fabricated and does not qualify for Twin learning.

Provider/network latency remains variable. No sub-second substantive reply,
physical microphone accuracy, or speaker timing guarantee is made.

## Fresh measurements

```bash
.venv/Scripts/python.exe scripts/benchmark_chat_latency.py --live --allow-groq --allow-luna --mode after --runs 2
```

This explicitly authorizes synthetic speech upload and account usage. It rejects
fallback as a successful live timing and writes metadata to
`artifacts/chat/FAST_CHAT_AFTER.json`. It does not change saved user permissions.

Browser verification uses fake providers and synthetic media, not physical
capture or live-provider accuracy. Old benchmark/report files have been deleted;
no historical sample is presented here as a current measurement.
