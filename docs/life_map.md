# Life Map implementation notes

Life Map is an optional local-memory layer. It is not a diagnosis, clinical
record, or causal model.

## Flow

1. The Streamlit chat computes the existing per-message heuristic mood score.
2. If the user has opted in and a provider is explicitly configured,
   `LifeMapService.ingest_message` requests an evidence-first JSON extraction
   through the provider adapter. Without a provider it remains inert.
3. `LifeEventExtractor` rejects items whose evidence is not a substring of the
   user's words, clamps confidence to `[0, 1]`, and resolves supported relative
   dates using `MINDMATE_TIMEZONE`.
4. `LifeMapStore` writes messages, events, mood observations, follow-ups, and
   patterns to the dedicated local `ai_engine/data/life_map.db` SQLite file.
   Keeping it separate from the legacy personalization database prevents a
   damaged old database from disabling chat or consent. Crisis turns are
   flagged numerically and do not persist searchable source text or enter
   Twin/pattern learning.
5. Sanitized context is passed to both the existing RAG prompt and Twin. It is
   capped, confidence filtered, and explicitly described as non-causal context.

## Statistical safeguards

`ai_engine.life_map.patterns.discover_patterns` requires a configurable minimum
sample size (12 by default), excludes crisis/invalid observations, requires
exposure contrast, computes an association and p-value with SciPy, applies
Benjamini-Hochberg correction across tested features, and reports a 95%
Fisher-transform interval. It returns an explicit insufficient-data result when
the data cannot support a stable estimate.

The synthetic harness is deterministic and includes planted-pattern users and
no-pattern controls:

```python
from ai_engine.life_map.synthetic import evaluate_synthetic_patterns
print(evaluate_synthetic_patterns(seed=0, users=12))
```

The checked-in hand-labelled cases are in
`ai_engine/life_map/eval_cases.py`. Run the focused tests with:

```bash
pytest tests/test_life_map.py tests/test_life_map_patterns.py -q
```

## Remaining limitations

- Provider extraction quality depends on the connected model. If no provider is
  available, no Life Map facts are fabricated or silently inferred.
- The extractor uses a deliberately small date grammar; ambiguous natural dates
  are left unresolved.
- Pattern discovery is descriptive association on sparse observational data. It
  does not control for all confounders, establish directionality, or prove that
  an event changed mood.
- Follow-ups are persisted and de-duplicated, but delivery is currently a UI
  surface (`Life Map > Follow-ups`) rather than an operating-system notification.
- The default user id is local. A multi-account deployment must provide a
  stable authenticated user id before enabling shared workspaces.
