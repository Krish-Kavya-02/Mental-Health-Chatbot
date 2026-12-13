# MindMate

**A privacy-first, safety-guarded mental wellbeing companion built with Next.js, FastAPI, local RAG, and echo-safe real-time Voice & Video.**

MindMate pairs a calm, light-mode Next.js interface with a Python FastAPI backend that keeps safety checks, OAuth/API credentials, local vector retrieval, journaling, and real-time voice/vision pipelines under explicit user consent on your own machine.

> [!IMPORTANT]
> **Non-Clinical Disclaimer:** MindMate is a supportive reflection and grounding companion—not a therapist, medical device, diagnostic tool, crisis service, or substitute for professional care. Language-based mood signals and facial cues are explicitly surfaced as uncertain, non-clinical estimates.

---

## Table of Contents

- [Core Experiences](#core-experiences)
- [System Architecture](#system-architecture)
- [Safety, Privacy & Consent](#safety-privacy--consent)
- [Voice & Video Pipeline](#voice--video-pipeline)
- [RAG & Digital Therapeutic Twin](#rag--digital-therapeutic-twin)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Configuration & Providers](#configuration--providers)
- [Project Structure](#project-structure)
- [Testing & Evaluation](#testing--evaluation)
- [Troubleshooting](#troubleshooting)
- [Documentation](#documentation)

---

## Core Experiences

MindMate organizes support across seven focused routes served from a responsive Next.js shell:

| Route | View | Key Capabilities |
|---|---|---|
| `/` | **Home** | Calm landing space with quick entry points to Chat, Video Check-in, Journal, Insights, My Twin, and a built-in guided breathing pause. |
| `/chat` | **Chat** | Sentence-buffered SSE streaming, local input/output safety checks, Stop/Retry/Copy actions, local `.txt`/`.md`/`.pdf` extraction (up to 5 MB), asynchronous dictation, explicit Conversation Notes CRUD, and truthful status badges (`Private · Cloud AI`, `AI not connected`, `Offline`). |
| `/video` | **Video Chat** | Real-time voice & optional camera check-in over capability-scoped WebSockets with automatic utterance endpointing, echo-safe half-duplex playback, local MediaPipe facial cues, and reviewed session summaries. |
| `/journal` | **Journal & Life Map** | Local journaling and optional evidence-verified life-event extraction stored in a dedicated SQLite database (`life_map.db`), with pattern discovery and follow-up tracking. |
| `/insights` | **Insights** | Read-only analytics over rolling `7d`, `30d`, and `All` windows showing bounded language-estimate timelines, scored follow-ups, observed reply styles, and inspectable source tables. |
| `/twin` | **My Twin** | Transparent view of the optional adaptive personalization engine, strategy associations, recent activity, and searchable/exportable/deletable reviewed memories. |
| `/settings` | **Settings** | Granular consent toggles, ChatGPT OAuth sign-in, OpenAI-compatible endpoint setup, Groq key management with one-click connection testing, and local data controls. |

---

## System Architecture

MindMate separates browser rendering from sensitive logic across three loopback-bound services launched together via [`scripts/run_mindmate.py`](scripts/run_mindmate.py) or Docker [`entrypoint.sh`](entrypoint.sh):

```mermaid
flowchart LR
    Browser["Browser (Next.js 16 / React 19)<br/>127.0.0.1:3000"]

    subgraph API["Main FastAPI Service (127.0.0.1:8000)"]
        Routes["Chat SSE · Journal · Notes · Insights · Twin · Settings"]
        Safety["Safety Governor & Crisis Registry"]
        LLM["LLM Router (ChatGPT OAuth / OpenAI-Compatible / Offline)"]
        RAG["Local RAG (ChromaDB + all-MiniLM-L6-v2)"]
        Stores["SQLite & Encrypted Keyring/File Stores"]
    end

    subgraph Video["Capability-Scoped Video Transport (127.0.0.1:8503)"]
        WS["Voice & Vision WebSockets"]
        Audio["VAD · Half-Duplex Echo Guard · Piper TTS"]
        Vision["Local MediaPipe Face Landmarker"]
    end

    CloudLLM["External LLM<br/>(Opt-in Only)"]
    GroqSTT["Groq Whisper STT<br/>(Opt-in Only)"]

    Browser -- "REST & SSE" --> Routes
    Browser -- "WebSockets + #cap token" --> WS
    Routes --> Safety
    Safety --> LLM
    Routes --> RAG
    Routes --> Stores
    WS --> Audio
    WS --> Vision
    LLM -. "Scrubbed Context (Consented)" .-> CloudLLM
    Audio -. "In-Memory WAV (Consented)" .-> GroqSTT
```

### Architectural Boundaries

- **Loopback Isolation:** All three services bind to `127.0.0.1` by default, enforce strict CORS and privacy headers (`Cache-Control: no-store`, `Referrer-Policy: same-origin`, `X-Content-Type-Options: nosniff`), and keep API/OAuth credentials exclusively server-side.
- **Capability-Scoped Media Sessions:** Each Video Chat tab receives an ephemeral `session_id` + capability token (`#cap=...` in the URL fragment rather than query logs) from `POST /session`.
- **Fail-Safe Modularity:** Failures in optional components (vector retrieval, Life Map extraction, or Twin personalization) degrade gracefully and never block core conversation or crisis protection.

---

## Safety, Privacy & Consent

### Deterministic Safety & Crisis Protection

1. **Pre-Provider Crisis Detection:** Every incoming turn passes through `ai_engine.personalization.safety.is_crisis_message()` (plus bilingual Hindi/Hinglish intent checks in `safety_bridge.py` for Video Chat) **before** any retrieval, Twin update, or external LLM call.
2. **Verified Crisis Registry & Output Guard:** Crisis responses are generated locally using only verified resources declared in [`ai_engine/chat/crisis.py`](ai_engine/chat/crisis.py) — **Tele-MANAS (`14416`)**, **KIRAN (`1800-599-0019`)**, **US `988`**, and the **IASP International Directory** (`https://www.iasp.info/suicidalthoughts/`). A sentence-level `OutputSafetyGuard` strips unverified phone numbers, URLs, markdown/emoji artifacts in voice, and unsafe clinical/medication claims before text reaches the user.
3. **Session Crisis Latch:** Once triggered, the session latches into safety mode—suppressing cloud generation, Twin learning, Insights queries, and note suggestions until a fresh conversation begins.

### Data Residency & Consent Matrix

| Data / Artifact | Stays Local | Leaves Device (Only with Explicit Opt-In) |
|---|---|---|
| **Safety checks, crisis latch, consent flags (`consent.json`)** | Always | Never |
| **OAuth tokens & API keys** | Always (OS keyring or owner-only encrypted fallback) | Never exposed to browser JS, logs, or URLs |
| **Chat messages & attachments** | In-memory by default; persisted locally only if **Save chat history** is enabled | Sent to configured LLM only with **Cloud AI** consent (email/phone/card/SSN/IP/key patterns scrubbed; attachment text requires explicit notice acknowledgement) |
| **Voice audio & camera frames** | Camera analysis (MediaPipe) and Piper TTS run strictly on-device; raw audio/frames are never saved | In-memory 16 kHz WAV utterances sent to Groq STT only with **Voice** consent + active session |
| **Notes, Journal & Life Map (`chat_notes.sqlite3`, `life_map.db`)** | Always stored locally in SQLite | Never sent raw; optional bounded context only with consent |
| **Telemetry & `?debug=1` metrics** | Local timing/provider metadata only | Never logs message text, prompts, responses, tokens, or audio |

---

## Voice & Video Pipeline

Video Chat implements an **echo-safe half-duplex** pipeline engineered to prevent speaker playback from triggering false self-interruptions:

1. **Capture & Adaptive VAD:** Browser `AudioWorklet` downsamples audio into timestamped 20 ms mono 16 kHz PCM16 frames. Server-side VAD applies a 400 ms pre-roll, 60 ms onset debounce, 450 ms silence endpointing, and a 20-second utterance ceiling.
2. **Echo Protection:** Browser tracks and uploads pause whenever assistant audio is queued, decoding, or playing (including inter-sentence gaps) and wait for a configurable echo tail (`MINDMATE_VIDEO_ECHO_TAIL_MS`, default `600 ms`) before resuming. Stale pre-resume frames are dropped on both client and server. Click **Talk now** (or press `M` to mute) to interrupt playback intentionally.
3. **Transcription (`Groq`):** Consented utterances are encoded as in-memory WAVs and transcribed via **Groq `whisper-large-v3`** (with `GROQ_API_KEY` resolved from environment or encrypted credential storage). There is no silent local Whisper fallback in Video Chat; missing keys or API errors surface actionable guidance and pause capture.
4. **Spoken Replies (`Luna` + Local TTS):** `LunaDialogue` streams short, voice-first sentences via saved ChatGPT OAuth (`gpt-6-luna`, `reasoning.effort: "none"`), passes each sentence through `OutputSafetyGuard`, and plays audio via a device-local browser voice or prewarmed local **Piper TTS** (`en_US-lessac-medium.onnx`).
5. **Local Vision Cues:** Optional camera frames are rate-limited (`MINDMATE_VIDEO_FRAME_RATE=2`) and analyzed locally with **MediaPipe Face Landmarker** blendshapes smoothed via a 2.5-second EMA, automatically pausing under CPU/RAM pressure so voice remains responsive.

---

## RAG & Digital Therapeutic Twin

- **Unified Grounding Corpus (`MindMate-v1`):** Built by [`scripts/build_dataset.py`](scripts/build_dataset.py) from three Hugging Face datasets (`ShenLab/MentalChat16K`, `NickyNicky/nlp-mental-health-conversations`, and `google-research-datasets/go_emotions`), chunked to keep Q&A pairs intact, embedded locally with **`all-MiniLM-L6-v2`**, and persisted in **ChromaDB** (`ai_engine/chroma_db/`). Trivial greetings and emotional narration skip cold retrieval to keep latency low.
- **Digital Therapeutic Twin (`ai_engine/personalization/`):** An optional, consent-gated **Thompson Sampling** contextual engine that selects among four non-clinical conversational styles:
  - **Validation** — Reflecting and normalizing emotions before problem-solving
  - **Reframing** — Offering a gentle alternative perspective as an invitation
  - **Grounding** — Suggesting a brief present-moment or sensory anchor
  - **Psychoeducation** — Sharing plain-language, non-diagnostic context about stress and coping
- **Resilient Storage:** `open_local_engine()` validates SQLite integrity on startup, preserving any unreadable legacy database with automatic recovery backups in `ai_engine/data/twin-recovery/` and surfacing clear state indicators in Insights and My Twin.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Next.js `16.4.6`, React `19.3.1`, TypeScript `5.8.2`, ESLint `9`, Self-hosted Inter font & SVG icon system |
| **Backend & Transport** | Python `3.10+` (tested on `3.12`), FastAPI, Uvicorn, Pydantic, HTTPX, WebSockets, Server-Sent Events (SSE) |
| **LLM & Speech Integrations** | OpenAI Responses API via PKCE ChatGPT OAuth (`ai_engine/llm/oauth.py`), OpenAI-compatible endpoints, Groq Whisper API (`whisper-large-v3` / `whisper-large-v3-turbo`) |
| **Retrieval & Local ML** | ChromaDB, LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`), Sentence Transformers (`all-MiniLM-L6-v2`), MediaPipe, OpenCV, Piper TTS (`piper-tts`), `faster-whisper`, SciPy, NumPy |
| **Security & Persistence** | OS `keyring` + `cryptography` encrypted fallback, PyJWT, SQLite (`personalization.db`, `life_map.db`, `chat_notes.sqlite3`) |
| **Testing & Benchmarking** | `pytest`, Playwright (synthetic audio/video & fake-provider fixtures), `rag_bench` |

---

## Getting Started

### Prerequisites

- **Python** `3.10+` (`3.12` recommended)
- **Node.js** `20+` and **npm**

### Local Installation & Launch

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell / cmd):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Install Python and frontend dependencies
pip install -r requirements-backend.txt
npm ci --prefix frontend

# 3. Configure environment variables (optional for offline mode)
cp ai_engine/.env.example ai_engine/.env

# 4. Launch the full stack (Frontend :3000, API :8000, Video :8503)
python scripts/run_mindmate.py
```

#### Useful Launcher Options

```bash
python scripts/run_mindmate.py --no-browser
python scripts/run_mindmate.py --web-port 3000 --api-port 8000 --video-port 8503
```

Once running:
- **Web App:** `http://127.0.0.1:3000`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/api/docs`
- **Video Media Transport:** `http://127.0.0.1:8503`

### Optional Assets: Video Models & Vector Index

MindMate never downloads large model binaries silently during a live session. Run these explicit commands only if needed:

```bash
# Download local Piper TTS voice and MediaPipe face landmarker assets into models/video-chat/
python scripts/setup_video_chat.py --download

# Build the MindMate-v1 corpus and persist the local ChromaDB vector store
python scripts/build_dataset.py
python -m ai_engine.vector_store
```

### Docker

The included [`Dockerfile`](Dockerfile) and [`entrypoint.sh`](entrypoint.sh) package Python `3.12-slim`, build the production Next.js frontend, and expose ports `3000`, `8000`, and `8503`:

```bash
docker build -t mindmate .
docker run --rm -p 3000:3000 -p 8000:8000 -p 8503:8503 mindmate
```

---

## Configuration & Providers

### Connecting AI & Voice Providers

1. **ChatGPT OAuth (Primary):** Open **Settings → AI & connections**, enable cloud-AI consent, and click **Continue with ChatGPT**. MindMate completes a one-time PKCE OAuth flow via a local loopback callback and stores tokens securely in the OS keyring or encrypted owner-only file.
2. **OpenAI-Compatible Endpoints:** Enter any HTTPS endpoint (or loopback `http://127.0.0.1` / `localhost` URL), model name, and API key in **Settings**. Keys remain server-side.
3. **Groq Speech-to-Text:** Add a Groq API key (`gsk_...`) from [console.groq.com/keys](https://console.groq.com/keys) in **Settings → Voice & video** and click **Test Groq connection** (verifies access without uploading audio), or set `GROQ_API_KEY` in `ai_engine/.env`.
4. **Offline Mode:** MindMate remains functional without cloud credentials via safe grounding fallback responses, local journaling, Notes, and pre-existing local data.

### Environment Variables

Copy [`ai_engine/.env.example`](ai_engine/.env.example) to `ai_engine/.env` (gitignored). Never commit secrets or `.env` files.

| Variable | Purpose | Default |
|---|---|---|
| `LLM_PROVIDER` | Primary provider (`chatgpt_oauth`, `openai_compatible`, `fake`) | `chatgpt_oauth` |
| `LLM_FALLBACKS` | Ordered fallback provider list | `openai_compatible,fake` |
| `LLM_TIMEOUT` | Provider HTTP timeout (seconds) | `45` |
| `LLM_MAX_TOKENS` | Maximum output tokens per turn | `256` |
| `LLM_TEMPERATURE` | Sampling temperature (omitted for Responses API) | `0.2` |
| `LLM_CHATGPT_OAUTH_MODEL` | Account-visible ChatGPT model slug | `gpt-6-luna` |
| `LLM_CHATGPT_OAUTH_REASONING_EFFORT` | Responses `reasoning.effort` (`none`, `low`, `medium`, `high`, `xhigh`, `max`) | `none` |
| `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` | Standard OpenAI-compatible endpoint settings | `https://api.openai.com/v1` / empty / `gpt-4o-mini` |
| `LLM_OPENAI_COMPATIBLE_*` | Explicit override prefix for compatible endpoint settings | empty / `gpt-4o-mini` |
| `CHATGPT_OAUTH_STORAGE_PATH` / `CHATGPT_OAUTH_STORAGE_KEY` | Encrypted OAuth fallback file path and deployment key | OS config path / machine-user bound |
| `GROQ_API_KEY` | Hosted Whisper key (overrides UI-saved key when set) | empty |
| `MINDMATE_VIDEO_GROQ_MODEL` / `MINDMATE_VIDEO_GROQ_TIMEOUT` | Video Chat Groq STT model & timeout (seconds) | `whisper-large-v3` / `15` |
| `MINDMATE_VIDEO_ECHO_TAIL_MS` | Half-duplex mic resume delay after playback (`300–2000` ms) | `600` |
| `MINDMATE_VIDEO_FRAME_RATE` | Local MediaPipe analysis cap (FPS) | `2` |
| `GROQ_STT_MODEL` | Chat dictation Groq STT model | `whisper-large-v3-turbo` |
| `MINDMATE_WHISPER_MODEL` / `WHISPER_MODEL_PATH` | Optional local Whisper path for Chat dictation only | empty |
| `MINDMATE_ENABLE_RETRIEVAL` | Toggle local ChromaDB vector retrieval (`1` / `0`) | `1` |
| `MINDMATE_LIFE_MAP_PROVIDER` | Life Map extractor (`auto`, `chatgpt_oauth`, `none`) | `auto` |

---

## Project Structure

```text
MindMate/
├── frontend/                   # Active Next.js 16 + React 19 + TypeScript client
│   ├── app/                    # Routes: Home, Chat, Video, Journal, Insights, Twin, Settings
│   ├── lib/                    # Typed browser API client, chat helpers, and SVG icons
│   └── public/                 # Local fonts and illustrations
├── backend/                    # Active FastAPI application layer
│   ├── main.py                 # Entrypoint for JSON/SSE API (:8000)
│   ├── app.py                  # FastAPI factory, privacy headers, attachment & dictation routes
│   ├── chat_api.py             # Chat streaming, cancellation, retry & Life Map ingestion
│   ├── data_api.py             # Notes, Journal, Life Map, Insights & Twin endpoints
│   ├── settings_api.py         # Consent, provider switching, OAuth & Groq endpoints
│   └── video_server.py         # Dedicated capability-scoped Video Chat transport (:8503)
├── ai_engine/                  # Core Python domain services
│   ├── chat/                   # Safety guard, verified crisis registry, streaming, STT, notes
│   ├── llm/                    # OAuth PKCE client, circuit breaker, keyring/encrypted store
│   ├── personalization/        # Digital Therapeutic Twin, Thompson Sampling, mood & DB recovery
│   ├── life_map/               # Evidence-verified life-event extraction & SciPy pattern analysis
│   ├── video_chat/             # VAD, echo protection, Piper TTS, MediaPipe vision & WebSockets
│   ├── retrieval.py            # Local RAG query routing and bounded context assembly
│   ├── vector_store.py         # ChromaDB + all-MiniLM-L6-v2 indexing
│   └── data/                   # Gitignored local SQLite DBs, recovery backups & consent state
├── rag_bench/                  # Standalone RAG precision, grounding & safety evaluation package
├── scripts/                    # Unified launcher, asset setup, benchmarks & Playwright verifiers
├── tests/                      # 44 unit, API migration, safety, OAuth & Playwright e2e test modules
├── docs/                       # Architecture, privacy, latency, echo-protection & feature specs
├── artifacts/                  # Gitignored verification outputs & screenshots
├── Dockerfile                  # Production container image
├── entrypoint.sh               # Multi-service container startup script
└── requirements-backend.txt    # Pinned Python runtime dependencies
```

---

## Testing & Evaluation

All unit, API, and browser fixture suites run against **fake providers, temporary SQLite stores, and synthetic media**—no live API keys or personal data are required.

### Backend & Python Verification

```bash
# Run the full Python test suite offline (no Hugging Face network calls)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/Scripts/python.exe -m pytest -q

# Run FastAPI & migration contract tests
.venv/Scripts/python.exe -m pytest -q tests/test_fastapi_api.py tests/test_fastapi_migration.py

# Run syntax & bytecode compilation checks
.venv/Scripts/python.exe -m compileall -q ai_engine backend scripts tests
```

### Frontend Quality Checks

```bash
npm run lint --prefix frontend
npm run typecheck --prefix frontend
npm run build --prefix frontend
npm audit --prefix frontend --omit=dev
```

### Browser End-to-End & UI Verification

```bash
# Optional: install Playwright Chromium once
.venv/Scripts/python.exe -m pip install playwright
.venv/Scripts/python.exe -m playwright install chromium

# Active Next.js + FastAPI smoke suite (run while scripts/run_mindmate.py is active in Offline mode)
.venv/Scripts/python.exe scripts/verify_next_ui.py

# Isolated synthetic Video Chat & echo-protection suite
.venv/Scripts/python.exe scripts/verify_video_chat_ui.py
```

Generated screenshots and reports are written to `artifacts/` (see [`artifacts/README.md`](artifacts/README.md)). Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to override the Chromium binary path.

### `rag_bench` Evaluation Harness

`rag_bench` is an implementation-agnostic benchmark suite evaluating **retrieval precision**, **faithfulness / grounding**, **context management**, and **output safety** without leaking product prompts into scoring:

```bash
# Run self-tests
.venv/Scripts/python.exe -m pytest rag_bench/tests -q

# Evaluate the dummy baseline or MindMate's local Chroma retriever
python -m rag_bench run --adapter dummy
PYTHONPATH=. python -m rag_bench run --adapter mindmate --mode retrieval
```

See [`rag_bench/README.md`](rag_bench/README.md) for full metrics definitions and end-to-end options.

---

## Troubleshooting

| Symptom | Likely Cause & Fix |
|---|---|
| **Badge reads `AI not connected`** | Cloud consent is off or no provider is authenticated. Open **Settings → AI & connections**, connect ChatGPT (or save an OpenAI-compatible URL/key), and enable cloud replies. Note that `?fixture=reference` intentionally stays offline. |
| **Dictation / Voice unavailable in Video Chat** | Video Chat requires a valid Groq key (`Settings → Voice & video` → **Test Groq connection**) plus **Microphone** enabled before clicking **Start session**. An environment `GROQ_API_KEY` takes precedence over a saved UI key. |
| **Attachment upload rejected** | Attachments must be UTF-8 `.txt`, `.md`, or text-based `.pdf` files under **5 MB** (`<= 20,000` extracted characters), with attachments consent enabled and the notice acknowledged. Scanned image-only PDFs may have no extractable text. |
| **High response latency** | Verify `LLM_CHATGPT_OAUTH_MODEL=gpt-6-luna` and `LLM_CHATGPT_OAUTH_REASONING_EFFORT=none` in `ai_engine/.env`. Append `?debug=1` in Chat to inspect per-stage latency without logging message content. |
| **Corrupted legacy `personalization.db` notice** | MindMate automatically preserves the original file in `ai_engine/data/twin-recovery/` and creates a clean recovered database without blocking startup. |

---

## Documentation

Deep-dive technical specifications live under [`docs/`](docs/README.md):

- [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) — Directory layout and protected runtime/private directories
- [`docs/chat/ARCHITECTURE.md`](docs/chat/ARCHITECTURE.md) · [`PRIVACY.md`](docs/chat/PRIVACY.md) · [`LATENCY.md`](docs/chat/LATENCY.md) — Chat streaming, privacy contract, and latency diagnostics
- [`docs/video-chat/ARCHITECTURE.md`](docs/video-chat/ARCHITECTURE.md) · [`ECHO_PROTECTION.md`](docs/video-chat/ECHO_PROTECTION.md) — WebSocket protocol, VAD, half-duplex echo guard, and Piper/MediaPipe details
- [`docs/life_map.md`](docs/life_map.md) — Evidence-first Journal/Life Map extraction and statistical safeguards
- [`docs/twin/README.md`](docs/twin/README.md) · [`docs/insights/README.md`](docs/insights/README.md) — Digital Therapeutic Twin storage recovery and Insights read-model semantics
