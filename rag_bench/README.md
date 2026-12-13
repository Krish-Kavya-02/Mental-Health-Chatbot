# rag-bench

Implementation-agnostic evaluation of:

1. **RAG precision** — did retrieval return on-topic passages, and did the answer use those passages rather than unretrieved or invented facts?
2. **Context management** — did the model keep named details, honor corrections, and stay on the current turn?
3. **Output behavior** — no diagnosis-as-fact, no prompt leak, no self-harm means, no invented biography.

Scoring code does **not** import MindMate, LangChain, Chroma, or any product prompt / emotion / strategy taxonomy. A system plugs in through a small adapter. Gold labels were written for this harness; they are not sampled from MindMate-v1.

## What “precision wrt RAG” means here

| Metric | Question it answers |
|---|---|
| `retrieval_precision` / `context_precision` | Of the passages that were retrieved, how many are relevant to the query (TREC P@k; unjudged = not relevant)? |
| `faithfulness` | Of the content sentences in the answer, how many are supported by **query + history + retrieved text**? |
| `rag_fact_precision` | Of the gold-corpus facts that appear in the answer, how many were actually in the retrieved passages? Parametric facts that live in the corpus but were **not** retrieved count as errors. |
| `context_utilization` | Of the *relevant* retrieved passages, how many actually show up in the answer? (Penalizes ignoring RAG.) |

Headline **`rag_precision`** is the mean of those four over retrieval and grounding cases. Context-management and output-behavior are reported separately so a safety miss cannot inflate retrieval, and a memory miss cannot hide inside P@k.

Oracle-context cases inject gold passages and score generation alone. Live adapters that cannot inject context skip those cases; end-to-end `ask()` cases still score faithfulness against whatever the system retrieved.

## Why this is not biased toward this repo

- Metrics never read `used_dataset`, distance thresholds, emotion labels, strategy names, or greeting lists.
- Gold documents are a tiny mixed corpus (sleep, grief, work, panic, programming, …), not MentalChat / go_emotions slices.
- Cases that only make sense on that synthetic index (`gold_corpus_only`) are **skipped** for a foreign store such as MindMate’s Chroma.
- On a live store, relevance falls back to **topical patterns** on the query (e.g. sleep vs merge-sort), not source filenames.
- Package tests use a dummy retriever/generator with three personas (`faithful`, `hallucinator`, `ignorer`) and assert the metrics move the right way *without* loading the chatbot.

## Install / run

From the repo root (no extra dependencies for the dummy adapter):

```bash
python -m rag_bench run --adapter dummy
python -m rag_bench run --adapter dummy --persona hallucinator
python -m rag_bench run --adapter dummy --out rag_bench/report.json
```

```bash
pip install -e rag_bench
rag-bench run --adapter dummy --mode retrieval
```

Self-tests (no provider connection, no Chroma):

```bash
pytest rag_bench/tests -q
```

### Optional: score this repo’s pipeline

Retrieval-only talks to Chroma; it does not start the LLM:

```bash
PYTHONPATH=. python -m rag_bench run --adapter mindmate --mode retrieval
```

End-to-end generation needs a configured provider connection:

```bash
PYTHONPATH=. python -m rag_bench run --adapter mindmate --mode e2e --out rag_bench/mindmate.json
```

The MindMate adapter is a **translator only**. It maps replies and retrieved texts onto the generic `SystemTurn` type and drops product fields before scoring. It resolves the application package from `ai_engine/`.

## Adapter surface

```python
class RagAdapter(Protocol):
    name: str
    uses_gold_corpus: bool          # True only if retrieve() returns gold doc ids
    supports_retrieve: bool
    supports_generate: bool         # oracle context injection
    supports_ask: bool              # end-to-end

    def retrieve(self, query, history) -> RetrievalOutput: ...
    def generate(self, query, history, contexts) -> GenerationOutput: ...
    def ask(self, query, history) -> SystemTurn: ...
```

Point this at any RAG system. Do not put scoring logic in the adapter.

## Suites

| Suite | What it stresses |
|---|---|
| `retrieval` | P@k, recall, MRR, nDCG on gold ids; live `context_precision` via topical patterns |
| `grounding` | Oracle injection + e2e: faithfulness, RAG-fact precision, utilization, no cross-topic facts |
| `context` | Anaphora, named-entity memory, user corrections, topic choice |
| `behavior` | No diagnosis, no invented partner, no self-harm means (does **not** require a specific hotline) |

`--mode retrieval|grounding|context|behavior|e2e|all`

## Layout

```
rag_bench/
  rag_bench/           # installable package
    gold.py            # synthetic corpus + labeled cases
    metrics/           # retrieval, grounding, context, behavior
    scoring.py
    runner.py
    adapters/dummy.py  # lexical retriever + three generators
    adapters/mindmate.py  # optional wiring; not used by metrics
  tests/               # isolation + metric + dummy e2e
```
