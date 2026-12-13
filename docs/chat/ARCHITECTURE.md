# Chat architecture

## 2026-10-20 repaired integration

- `ai_engine/assets/chat.css` is the route-scoped light UI. `ui_theme.inject_css` uses it only for Chat, so legacy dark form rules cannot leak into the composer. Inter is served from `ai_engine/static/` on the same loopback origin.
- `mm_chat_panel`, `mm_thread`, `mm_chat_bottom`, `mm_right_rail`, and `mm_notes_card` are real keyed Streamlit containers. The active fragment owns both the safe message list and composer; its polling runs only during provider work. Stop directly cancels the token and provider request.
- One compound native chat input handles files/audio/Enter. Files remain pending explicit acknowledgement. Submitted audio runs shared STT in a cancellable worker and recognized text sends once automatically, without a second review/Send. Consent stamp changes and cancellation reject stale results; unknown confidence cannot qualify Twin learning. Active STT/reply work polls at 100 ms; idle conversations do not poll.
- Settings and Chat call the same session `_oauth_client`; both read `data/consent.json`. CredentialStore resolves established encrypted fallback credentials even when Windows keyring reads are empty; deliberately cleared keyring registrations cannot resurrect fallback accounts.
- Viewport-bound panels replace document-height layout. Small screens hide the rail and expose notes through a dialog. Message/notes overflow is contained inside the panels.
- Browser tests run the real page with injected providers/STT/OAuth and throwaway storage in `tests/e2e/chat_fixture_app.py`; that harness is not a parallel production app.

## Existing application shell

`ai_engine/app.py` is the Streamlit entrypoint. It owns the top-level session state, sidebar navigation, the existing Video Chat tab, Life Map/Journal storage, personalization pages, and the RAG callable. `ai_engine/ui_theme.py` supplies the shared CSS, Lucide SVG icons, sidebar brand, navigation markup, and legacy message helpers.

## Chat boundary

The new `ai_engine/chat/` package is intentionally framework-light:

- `buffering.py` releases complete sentences from arbitrary provider chunks.
- `safety.py` applies an output guard to each sentence before display, removes unverified phone numbers/URLs, and preserves only verified resource tokens.
- `crisis.py` contains the explicit verified crisis resource registry and the offline crisis template.
- `providers.py` defines a cancellable streaming protocol, a fake/offline provider, and an OpenAI-compatible SSE transport.
- `orchestration.py` enforces local crisis detection before retrieval/Twin/provider calls, skips trivial messages, wraps reference context, streams sentence events, and records non-content metrics.
- `attachments.py` extracts `.txt`, `.md`, and `.pdf` locally, caps bytes/text, and wraps text in untrusted delimiters.
- `consent.py` persists versioned consent flags with timestamps when the user changes them.
- `notes.py` provides local SQLite CRUD for explicitly saved conversation notes.

The page module is responsible for translating those events into Streamlit state and UI. Message text is not written to logs by the chat core.

## LLM layer

Chat uses the explicit configured model without a catalog preflight, retaining Luna/none. `chat/network.py` provides one long-lived async I/O loop and credential-free HTTP pools (no cookies/proxies/redirects/retries). Headers/keys are supplied per request. `llm_bridge.py` uses this loop rather than closing it per turn. Chat opts out of LLMClient's extra sentence buffer; ChatOrchestrator remains the single complete-sentence safety boundary. Failed raw fragments never join a fallback response; other library callers retain the previous buffering default. Cloud permission is checked before and during OAuth streaming.

Numeric debug stages separate send/worker/Twin, STT, first raw token, safe-sentence readiness, UI render wait and total time. See [LATENCY.md](LATENCY.md) for real synthetic timing and limitations.

`ai_engine/llm/` contains the provider-neutral async client, the Sign in with ChatGPT OAuth client, the OpenAI-compatible provider, fake provider, payload minimization, cancellation, and encrypted/keyring credential storage. The chat page chooses ChatGPT OAuth when a connected account is available, then the configured OpenAI-compatible endpoint, then an offline/degraded state. No on-device text-generation provider is part of the runtime path.

## RAG and Safety Governor

`ai_engine/retrieval.py` performs local query understanding and optional small-k retrieval from the existing Chroma store. Retrieval is skipped for greetings/trivial messages and its output is passed as delimited reference context. `ai_engine/personalization/safety.py` remains the existing deterministic input Governor used by the rest of the app; `ai_engine/chat/crisis.py` supplies the page's explicit offline template and verified-resource rendering. Output is additionally guarded sentence by sentence by `ai_engine/chat/safety.py`.

## Twin and personalization

`ai_engine/personalization/engine.py` remains the existing Digital Therapeutic Twin. The page prepares eligible Twin style/context in the background worker, not before the user message can paint. Duration is measured. Unknown/low-confidence automatic transcripts are not eligible; typed/reviewed text retains the existing consent gates. Crisis turns never call Twin context or write Twin state. Writes are gated by explicit consent, no crisis latch, and a minimum valid-turn count; only text-derived summaries are retained.

## Notes, Journal, and history

Conversation notes are explicit local saves through `LocalNotesStore`; they are not derived automatically. The existing Life Map/Journal route remains available through navigation. Session messages are held in Streamlit memory by default. A versioned local history file is written only after the user enables “Save chat history on this device”. Attachments are never persisted by the chat page.

## Transport and origin boundary

The OAuth API route (`ai_engine/llm/api.py`) validates loopback/origin constraints. Outbound generation is limited to the configured ChatGPT/OpenAI-compatible adapter; dictation uses the shared local Whisper adapter or the explicitly consented Groq STT adapter. The fake provider is used for tests and fixture mode. No arbitrary URL is accepted from message content.
