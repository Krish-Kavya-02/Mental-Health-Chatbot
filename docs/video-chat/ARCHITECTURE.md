# Integrated Video Chat architecture

## Existing application and repair boundary
- Python 3.12.13 virtualenv, pip, Streamlit 1.63. `ai_engine/app.py` remains the entry point and route owner. Video Chat is not a replacement application.
- `video_chat/ui.py` starts one cached loopback FastAPI/Uvicorn thread on 8503 (8505/8506 if occupied), registers a capability-bound session, and embeds its final UI in the existing Streamlit route. `assets/video.css` isolates the full-height iframe from legacy dark CSS. No frontend build/CDN is needed; vanilla JS/CSS and self-hosted Inter ship with Python.
- Optional WebRTC/form adapters remain importable for compatibility. Old source archives have been removed. Chat's OAuth client, GPT-6 Luna/none preferences, notes and existing routes are preserved.
- Backend errors and metrics contain codes/timings only, never transcript bodies or credentials. Uvicorn access logging is disabled.

## Transport and state
See `ai_engine/video_chat/protocol.py` for typed messages. Voice and vision have separate capability-authenticated WebSockets. Validate literal loopback hosts, exact local origins, subprotocol tokens, message lengths and typed controls. Capabilities are placed in the iframe URL fragment, not HTTP query logs. CSP restricts assets; browser JS never receives the Groq key.

`metrics.py` enforces IDLE → LISTENING → USER_SPEAKING → ENDPOINTING → TRANSCRIBING → THINKING → SPEAKING → LISTENING, with DEGRADED/ENDED paths. Timestamped transition and per-turn timing buffers are bounded.

AudioWorklet stereo averaging/downsampling produces timestamped 20 ms, mono 16 kHz PCM16 frames. Adaptive VAD uses 400 ms pre-roll, a 60 ms onset debounce and a default 450 ms silence endpoint. Short/quiet speech is preserved, with bounded in-memory gain and 20-second utterances. Nonempty recognition auto-submits; low confidence is labelled and prompts clarification, not a manual Send stall.

Echo-safe half-duplex replaces RMS-based voice barge-in: browser tracks and uploads pause while speech is queued, decoding or playing, through inter-sentence gaps, and for 600 ms afterwards. Stale pre-resume worklet frames are discarded. The backend independently drops all pending/playback/tail PCM before VAD/STT and clears pre-roll. Talk now explicitly interrupts and resumes after the echo-clear delay; incoming PCM during an active turn is ignored rather than cancelling thinking. AEC/noise suppression/AGC remain enabled as extra protection. See [ECHO_PROTECTION.md](ECHO_PROTECTION.md); physical-device acoustics remain unverified.

On interruption: cancel the async model stream; discard queued/unheard TTS; send `playback.clear`; immediately stop browser audio; retain only acknowledged complete spoken sentences plus an ellipsis. Word-level alignment is not claimed. Uninterruptible native synthesis may finish in its single worker, but its result is discarded.

## Speech adapters and latest Groq request
- `audio.py:ConsentSpeechRouter` uses **Groq only**, with `Consents.voice_groq` and microphone consent. It rechecks consent before uploading an in-memory WAV and before accepting the result through the shared `chat/stt.py:GroqWhisperAdapter`. Revoked/cancelled queued jobs cannot upload after re-enabling consent because the callback also checks the captured consent/cancellation revision and turn ID.
- Default Video model: `whisper-large-v3`, auto language detection, verbose JSON for reported segment confidence. Unknown confidence stays unknown and cannot qualify for Twin learning. No ASR is perfect.
- Missing key/auth/permissions/network/rate-limit/timeout: safe actionable errors, **no local fallback**. The browser pauses microphone capture on Groq errors; typed conversation remains available. Key resolution uses `GROQ_API_KEY` first, then the existing encrypted credential store's `groq` secret. Settings has password-only save/remove and an explicit no-audio **Test Groq connection** button; keys are never prefilled or sent to the frontend.
- With Groq consent off, audio frames are not captured/buffered/transcribed. Local Whisper loading/configuration was removed from active and legacy Video service construction; setup no longer downloads its weights. The retired Video STT provider environment override is ignored; the Video model defaults independently to `whisper-large-v3`. Chat's optional local dictation adapter is unchanged.
- Groq performs utterance-based recognition, not token-streaming ASR. Repeated partial-cloud uploads are deliberately disabled.
- Piper synthesizes guarded sentences to in-memory WAV chunks. A single ONNX CPU voice instance uses two threads. Fallback browser voices must report `localService === true`; otherwise captions remain available.
- Start acknowledgement (consent version 2) includes online recognition and AI replies, without extra provider switches. The short dialog discloses online processing. Microphone gates audio; camera, analysis, saving and Twin remain separate. Before Start, backend permissions default off and no inference/capture starts. Camera/vision and TTS stay local; Groq receives utterance audio and Luna receives text only.

## Dialogue
`luna.py:LunaDialogue` is the production default: saved ChatGPT OAuth, pinned `gpt-6-luna`, reasoning `none`, Responses `stream=true` / `store=false`, short first sentence and at most two short sentences. Only current text (up to 4000 characters) and four recent messages (up to 500 characters each) are sent. No model-catalog fetch, RAG, rolling summary, camera estimates or Twin memories enter this path. OAuth refresh and network streaming are asynchronous and do not hold the STT worker gate. Cloud permission is rechecked before HTTP and while streaming. Missing/off/unavailable cloud generation gives explicitly labelled rule-based local support, not an invented Luna answer.

Groq and Luna use persistent HTTP pools with redirects/environment proxies disabled. Automatic playback prefers a genuinely device-local browser voice, otherwise prewarmed Piper. The launcher/backend does not start Ollama. Its downloaded runtime/model assets have been removed; optional provider compatibility source is not the active generation path.

## Safety Governor
The actual existing input API is `personalization.safety.is_crisis_message(text)`; there is no separate input Governor class. `safety_bridge.py` adds conservative Hindi/Hinglish intent patterns. Input words, never facial cues, trigger safety.

Output API: `chat.safety.OutputSafetyGuard.inspect_sentence`. `dialogue.SafeSentences` buffers complete sentences before display/speech, strips markdown/emoji and unverified contacts, and adds a conservative clinical/medication-advice block. Crisis text/resources come only from `chat.crisis.build_crisis_response` and `VERIFIED_CRISIS_RESOURCES` (Tele-MANAS, KIRAN, 988, IASP). Crisis latches for the remainder of the call: no free generation, optional personalization, vision display, insights, or Twin writes.

## Vision
`cues.py:LocalFaceAnalyzer` uses a local MediaPipe Tasks Face Landmarker with blendshapes. It checks JPEG dimensions/size/light/detail before decoding/processing, drops incoming frames while busy, and runs in a separate single-worker pool. Quality is a rough visibility/frontalness score, not calibrated emotion confidence. `map_blendshapes` and a 2.5-second EMA produce explicitly uncertain estimates. No-face/poor signal resets bars to grey/Unclear. Low RAM/CPU pressure pauses vision first; voice is isolated.

## Twin and persistence
Existing engine API `twin_snapshot` is read-only; `begin_turn`/`complete_turn` can write and are intentionally not invoked automatically for a call. `storage.TwinBridge` stores only explicitly selected, user-reviewed `video_summary` events in the existing personalization store. Eligibility requires consent, three confident turns and no crisis. No numeric strategy reward is inferred. Optional prior summaries are read only with experimental personalization enabled and consent. Each summary is reviewable/deletable in Video More, Journal and My Twin.

Journal summaries use the existing `LocalNotesStore` (`chat_notes.sqlite3`). Opted-in whole transcripts and versioned/timestamped granular preferences use `data/video-chat/`; default calls create no saved transcript. Raw audio, JPEGs and video are never persisted by runtime. Tests use disposable stores.

## Hardware
Windows 11, i3-N305 / 8 logical CPUs, Intel UHD, 7.68 GiB usable RAM. Low-resource mode is automatic. Provider/network and local synthesis latency vary; no sub-second, perfect-recognition or physical speaker timing guarantee is made. For fresh synthetic measurements, `scripts/benchmark_video_luna.py --live --allow-groq --allow-luna` explicitly authorizes uploads/account usage and writes timing metadata under `artifacts/video-chat/`. Historical reports were deleted.
