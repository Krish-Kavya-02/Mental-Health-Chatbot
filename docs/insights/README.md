# Insights refresh

## Changes

- `ai_engine/insights_page.py` replaces the active legacy Insights / “What's Working For You?” rendering path.
- `assets/insights.css` reuses Chat's canonical fixed sidebar and local font with a light, responsive dashboard, muted cards and local Lucide icon masks. Scrolling stays inside the content shell; all seven destinations remain reachable in mobile navigation.
- Date choices: **Past 7 days**, **Past 30 days**, **All saved data**. Windows are rolling durations ending at the current time. Dates are displayed in UTC.
- Three factual counts: saved language estimates, valid scored follow-ups, and observed reply styles. No fabricated streaks, readiness scores or health progress percentages.
- A bounded language-estimate chart, descriptive earlier/later averages, reply-style observations, source-data tables, and an expandable explanation of interpretation and privacy.
- Empty results, unavailable storage and a recovered store with missing older history are different states. Unavailable counts use dashes, not zeroes. A crisis latch bypasses analytics queries and hides filters, charts and tables.
- My Twin manages the optional learning choice and reviewed memories; Settings retains its existing data handlers. The one-click destructive reset was removed from the active Insights route, not replaced with a new credential/consent/reset implementation.
- Existing `?nav=working` bookmarks and legacy “View Details” navigation resolve to the new Insights page with the correct active sidebar item.

## Data semantics

`PersonalizationStore.load_insight_records()` is a new SELECT-only read model. It does not invoke `begin_turn`, an LLM, a mood estimator, speech, camera capture, or learning.

- It filters in SQLite by the engine's local user ID and timestamp window, in one consistent read transaction.
- SQL counts/aggregates cover the **whole selected period**. The chart returns at most the latest **200** valid estimates, ordered chronologically with ID tie-breaking; this bound is disclosed on the page and in the source-data section.
- Missing/non-numeric scores, scores outside `[-1, 1]`, malformed dates and future-dated records are excluded. Known safety/crisis-labelled samples are excluded. Crisis-marked interactions never contribute to reply-style comparisons.
- If no valid standalone message samples exist in the selected window, the chart can use stored follow-up scores instead. Only the after-score of each eligible pair is used, and the chart identifies that source. No duplicate before/after reconstruction or inference is performed.
- A scored pair needs valid before/after estimates in `[-1, 1]` and `was_crisis = 0`. Mean change is computed from `mood_after - mood_before`, not blindly copied from a cached delta or inferred from a reward.
- Reply styles are ordered by the number of observed follow-ups, **not effectiveness**. Unknown style names are escaped before display. There are no Bayesian-prior bars or claims about the probability that the next message will feel better.
- Mean change is displayed in style cards only after three observations; fewer observations remain visible as early data. This is a readability rule, not scientific validation. The source-data table can show exact underlying aggregates.
- Earlier/later averages appear only with six or more plotted estimates and compare two halves of the plotted series. They do not summarize the entire time window when more than 200 records exist. There is no health trend, causal interpretation or forecast.
- The horizontal chart position is saved order, **not equally spaced elapsed time**; this is labelled. Language estimates are not self-reported mood, clinical measurements or a diagnosis.

The numeric query deliberately omits snippets, message text, video summaries, model prompts and raw media. Filtering/expanding the page changes only ordinary UI state, not persisted consent or personalization data.

The earlier Twin-store repair remains unchanged: its original database is preserved and a healthy separate store is active. Insights displays a notice rather than implying that missing historical records were recovered. See `../twin/README.md` for the repair outcome.

## Verification

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/verify_insights_ui.py
.venv/Scripts/python.exe scripts/verify_twin_ui.py
.venv/Scripts/python.exe -m compileall -q ai_engine scripts tests
```

- **288 Python tests passed**; four pre-existing LangChain/AnyIO deprecation warnings.
- **12 My Twin browser regression checks passed** after the Insights changes. Python compilation and the Video frontend JavaScript syntax check also passed.
- **13 Insights browser checks passed**, including eight viewport sizes: 1536×941, 1917×907, 1280×724, 1200×900, 1100×900, 390×844, 320×568 and 1024×600.
- Checks cover exact Chat sidebar geometry/fonts/icon parity, legacy bookmark navigation, real date-filter changes against known synthetic records, source tables and method disclosure, mobile charts/styles, no external browser hosts or media attempts, and empty/unavailable/recovered/crisis states.
- Browser tests compare the synthetic SQLite database bytes before/after filtering and confirm no consent file was created. Unit tests cover user isolation, date boundaries/offsets, invalid data, crisis exclusion, fallback sources, full-period counts beyond the chart limit, HTML escaping, read-only behavior and the actual app route.
- Production checks are read-only. Populated chart screenshots and interactions use disposable synthetic records on port **8506**, never real personal messages, credentials, live provider calls or physical devices.

Old generated evidence and source snapshots were deleted during cleanup. Run
`scripts/verify_insights_ui.py` for fresh checks; generated output goes to
`artifacts/insights/`. Fixture values are demonstrations, not recovered user history.
