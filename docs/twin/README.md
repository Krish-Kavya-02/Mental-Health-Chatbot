# My Twin completion

## What changed

- `ai_engine/twin_page.py` replaces the legacy Journey/My Twin route, while retaining the underlying engine, strategy store and reviewed-video-summary bridge.
- `assets/twin.css` uses Chat's canonical sidebar, logo, sizes and icon masks. The dashboard stays inside the viewport, with internal scrolling, responsive cards and mobile navigation.
- Three sections: **Your patterns**, **Saved memories**, **About your Twin**.
- Counts, graphs, reply-style associations and recent activity come from saved local records. Empty states do not invent observations, success percentages, forecasts or personal attributes. Zero-observation strategy priors are not ranked as evidence.
- Language-based estimates are explicitly labelled as uncertain/nonclinical, not a self-reported mood or a health measurement. The graph's source values are available in a table. Conversation excerpts are not needed to display the graph.
- The optional personalization switch updates the existing shared `ConsentStore`. Off remains the default for a new store. Changes sync with the existing Settings checkbox. Turning learning off does not pretend to delete previously saved records.
- Reviewed video memories can be searched, exported explicitly, and individually deleted after confirmation. Removing a Twin summary does not remove its separate Journal copy or reverse unrelated strategy learning.
- During a crisis-latched conversation, the page hides insights, memories, exports and the learning switch, and points back to Chat's verified support resources.
- Page rendering never invokes `begin_turn`, an LLM, transcription, camera capture or mood estimation. Video consent remains separate; no OAuth/model preferences or keys were changed.

## Storage repair on this installation

The original `ai_engine/data/personalization.db` was malformed: even its schema could not be read. This was preventing the existing engine from starting.

`personalization/runtime.py:open_local_engine()` now checks local SQLite integrity before engine startup. On corruption it:

1. Preserves the original database in place and makes a timestamped backup, including any existing SQLite sidecars, under **ignored** `ai_engine/data/twin-recovery/`.
2. Creates a separate `personalization-recovered.db`; it never replaces the original database.
3. Attempts table-by-table, read-only salvage of the six known personalization tables into the new schema. A bad table does not prevent trying the others.
4. Records only filenames, timestamps, recovered row counts and unavailable table names in a local recovery manifest. No message content goes into the manifest or test logs.
5. Reuses a healthy recovery on later startups. It refuses to overwrite an unfinished/unreadable recovery.
6. Exposes a visible notice on My Twin rather than silently passing off unavailable history as a new user's empty history.

**Actual outcome:** the original bytes were verified unchanged, the backup exists, and the new local engine starts successfully. None of the six legacy tables were readable, so **no older records were recovered**. The originals remain available for specialist recovery; this work is not a forensic SQLite-recovery implementation. No raw database or credentials were placed in source archives or documentation.

A healthy original database continues to be used normally. `MINDMATE_PERSONALIZATION_DB` optionally selects a different local database path; the default stays unchanged.

## Scope and limits

- The existing graph shows the latest 24 saved estimates, and recent activity shows up to 16 stored interactions. These are bounded recent views, not complete longitudinal medical records.
- Memory lookup filters by user and `video_summary` in SQLite before reading payloads, so older reviewed summaries are not lost behind a 1,000-event model-replay limit. Search/export include all saved summaries for the local user; the display initially shows ten, with a show-more selector for larger lists. Bounded model-event replay retains its existing chronological behavior without loading every snapshot first.
- Technical state details are available only when there is actual prior turn context, and are labelled experimental. Default numerical priors are not displayed as observations.
- No claims of clinical accuracy, facial-cue validity, live provider performance or physical-device verification are made by these UI checks.

## Verification

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/verify_twin_ui.py
.venv/Scripts/python.exe -m compileall -q ai_engine scripts tests
```

The browser runner checks production **read-only** for seven viewport sizes and exact Chat sidebar geometry/icon parity. All consent changes, chart/source-table tests, search, export and confirmed deletion happen only against synthetic data in a temporary fixture on port 8505. It also checks empty/unavailable/recovered/crisis states and rejects unexpected browser external requests and media-capture attempts.

Old generated evidence was deleted during cleanup. Run `scripts/verify_twin_ui.py`
for fresh checks; generated output goes to `artifacts/twin/`. Synthetic fixture
values are not real personal history.
