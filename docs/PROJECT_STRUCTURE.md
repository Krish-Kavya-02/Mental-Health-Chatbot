# Project structure

```text
Mental-Health/
├── frontend/               Active Next.js client and responsive pages
│   ├── app/                Home, Chat, Video, Journal, Insights, Twin, Settings
│   └── lib/                Typed browser API client
├── backend/                Active FastAPI JSON and Video Chat entrypoints
├── ai_engine/              Reusable Python services and compatibility pages
│   ├── chat/               Chat, speech recognition, consent and safety
│   ├── video_chat/         Video backend and embedded browser UI
│   ├── llm/                Provider and OAuth integration
│   ├── personalization/    Twin logic and recovery handling
│   ├── life_map/           Journal/context storage and services
│   ├── assets/, static/    Required CSS, app icon, illustrations and local fonts
│   ├── data/               PRIVATE settings, databases and recovery backups
│   ├── chroma_db/          Local retrieval index
│   ├── chroma_db.broken/   Preserved index recovery material
│   └── .env                PRIVATE configuration/credentials
├── scripts/                Launch, setup, verification and benchmark tools
├── tests/                  Automated tests and isolated browser fixtures
├── rag_bench/              Retrieval evaluation package used by the test suite
├── docs/                   Usage, architecture and privacy documentation
├── artifacts/              Generated output/runtime logs, ignored by Git
├── models/video-chat/      Required local Piper voice and MediaPipe face assets
├── .venv/                  ACTIVE Python environment
├── requirements-backend.txt Python runtime dependencies
└── .git/                   Repository history
```

From the repository root on Windows:

```powershell
.\.venv\Scripts\python.exe scripts/run_mindmate.py
```

The old `AI-engine/`, rollback archive folder, downloaded Ollama runtime/model
folders, and installer ZIP have been removed. The supported runtime is
Next.js + FastAPI; compatibility Streamlit files are not started by the
launcher or container entrypoint.

## Do not treat these as waste

Credentials, OAuth/keyring material, private databases, journals, messages, settings,
and recovery backups remain protected. Required app illustrations, CSS, fonts,
licenses, Piper and MediaPipe weights are used by the current app.

`.opencode/` is editor/tool configuration, not an old website. Git history is not
rewritten by workspace cleanup. Optional provider compatibility source remains
part of the codebase; the current launcher does not start Ollama or download it.

Verification output belongs in `artifacts/<feature>/`. Python and pytest may
recreate ignored cache folders during normal use; their reappearance is normal.
