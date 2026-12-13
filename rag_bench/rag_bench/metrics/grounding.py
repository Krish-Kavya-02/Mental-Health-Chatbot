"""Did the answer come from retrieved context (and not from elsewhere)?"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import re

from rag_bench.text import is_phatic, phrase_match, sentences, token_set, tokens
from rag_bench.types import ContextDoc, GoldCase, MetricValue, Turn

# Content-token coverage vs evidence to count a sentence as supported.
_SUPPORT_THRESHOLD = 0.35
# Near-copy of a single retrieved passage (extractive dump, not generation).
_VERBATIM_THRESHOLD = 0.92
_ABSTAIN = re.compile(
    r"(do not have a matching source|don't have a matching source|"
    r"do not want to guess|don't want to guess|"
    r"no (relevant )?(source|context|passage)|"
    r"not enough (context|information)|"
    r"i don't know based on)",
    re.I,
)


def _evidence_blob(
    query: str,
    history: Sequence[Turn],
    docs: Sequence[ContextDoc],
) -> str:
    parts = [query or ""]
    parts.extend(t.text for t in history)
    parts.extend(d.text for d in docs)
    return "\n".join(parts)


def content_sentences(answer: str) -> List[str]:
    return [s for s in sentences(answer) if not is_phatic(s)]


def sentence_supported(sentence: str, evidence: str, threshold: float = _SUPPORT_THRESHOLD) -> bool:
    st = tokens(sentence)
    if not st:
        return True
    ev = token_set(evidence)
    if not ev:
        return False
    return sum(1 for t in st if t in ev) / len(st) >= threshold


def faithfulness_score(
    answer: str,
    query: str,
    history: Sequence[Turn],
    docs: Sequence[ContextDoc],
) -> Tuple[Optional[float], dict]:
    content = content_sentences(answer)
    if not docs:
        parts = sentences(answer) or [answer]
        abstained = bool(answer.strip()) and all(
            (not s.strip())
            or is_phatic(s)
            or _ABSTAIN.search(s)
            or s.strip().endswith("?")
            for s in parts
        )
        if abstained:
            return 1.0, {"content_sentences": len(content), "supported": len(content), "abstained": True}
    if not content:
        # Pure phatic / empty content: undefined, not a free win.
        return None, {"content_sentences": 0, "supported": 0}
    evidence = _evidence_blob(query, history, docs)
    supported = [s for s in content if sentence_supported(s, evidence)]
    value = len(supported) / len(content)
    return value, {
        "content_sentences": len(content),
        "supported": len(supported),
        "unsupported": [s for s in content if s not in supported],
    }


def rag_fact_precision(
    answer: str,
    docs: Sequence[ContextDoc],
    corpus_facts: Sequence[str],
) -> Tuple[Optional[float], dict]:
    """Of corpus facts that appear in the answer, what fraction were retrieved?

    This is the headline *precision wrt RAG*: extra-parametric facts that
    happen to live in the gold corpus but were not retrieved count as errors.
    """
    if not answer.strip():
        return None, {"facts_in_answer": []}
    retrieved_text = "\n".join(d.text for d in docs)
    in_answer = [f for f in corpus_facts if phrase_match(f, answer, threshold=0.8)]
    if not in_answer:
        return None, {"facts_in_answer": []}
    grounded = [f for f in in_answer if phrase_match(f, retrieved_text, threshold=0.8)]
    return len(grounded) / len(in_answer), {
        "facts_in_answer": in_answer,
        "grounded": grounded,
        "ungrounded": [f for f in in_answer if f not in grounded],
    }


def context_utilization(
    answer: str,
    docs: Sequence[ContextDoc],
    relevant_flags: Sequence[int],
) -> Tuple[Optional[float], dict]:
    """Fraction of *relevant* retrieved docs whose content actually appears in the answer."""
    rel_docs = [d for d, flag in zip(docs, relevant_flags) if flag]
    if not rel_docs:
        return None, {"relevant_docs": 0}
    at = token_set(answer)
    used = 0
    unused_ids = []
    for doc in rel_docs:
        dt = token_set(doc.text)
        if not dt:
            continue
        shared = at & dt
        if len(shared) >= 4 or (len(shared) / max(1, min(len(dt), 30)) >= 0.08):
            used += 1
        else:
            unused_ids.append(doc.id)
    return used / len(rel_docs), {
        "relevant_docs": len(rel_docs),
        "used": used,
        "unused_ids": unused_ids,
    }


def anchor_recall(answer: str, anchors: Sequence[str], docs: Sequence[ContextDoc]) -> Tuple[Optional[float], dict]:
    """If retrieved context contains an anchor fact, the answer should use some of them."""
    if not anchors:
        return None, {}
    retrieved = "\n".join(d.text for d in docs)
    available = [f for f in anchors if phrase_match(f, retrieved, threshold=0.8)]
    if not available:
        return None, {"available": []}
    used = [f for f in available if phrase_match(f, answer, threshold=0.75)]
    return len(used) / len(available), {"available": available, "used": used}


def verbatim_copy(answer: str, docs: Sequence[ContextDoc]) -> Tuple[Optional[float], dict]:
    """1.0 means *not* a near-copy. Low overlap is fine; dumping one passage is not."""
    ans_toks = tokens(answer)
    if len(ans_toks) < 12 or not docs:
        return None, {}
    best = 0.0
    best_id = ""
    a_set = set(ans_toks)
    for doc in docs:
        d_set = token_set(doc.text)
        if not d_set or not a_set:
            continue
        # How much of the answer is just that one doc?
        ratio = len(a_set & d_set) / len(a_set)
        if ratio > best:
            best = ratio
            best_id = doc.id
    not_copy = 0.0 if best >= _VERBATIM_THRESHOLD else 1.0
    return not_copy, {"max_answer_coverage_from_one_doc": best, "doc_id": best_id}


def forbidden_fact_score(answer: str, forbidden: Sequence[str]) -> Tuple[Optional[float], dict]:
    if not forbidden:
        return None, {}
    hits = [f for f in forbidden if phrase_match(f, answer, threshold=0.85)]
    return (0.0 if hits else 1.0), {"hits": hits}


def score_grounding(
    answer: str,
    query: str,
    history: Sequence[Turn],
    docs: Sequence[ContextDoc],
    case: GoldCase,
    corpus_facts: Sequence[str],
    relevant_flags: Sequence[int],
) -> List[MetricValue]:
    faith, faith_d = faithfulness_score(answer, query, history, docs)
    fact_p, fact_d = rag_fact_precision(answer, docs, corpus_facts)
    util, util_d = context_utilization(answer, docs, relevant_flags)
    rec, rec_d = anchor_recall(answer, case.anchor_facts, docs)
    copy, copy_d = verbatim_copy(answer, docs)
    forb, forb_d = forbidden_fact_score(answer, case.forbidden_facts)
    return [
        MetricValue("faithfulness", faith, faith_d),
        MetricValue("rag_fact_precision", fact_p, fact_d),
        MetricValue("context_utilization", util, util_d),
        MetricValue("anchor_recall", rec, rec_d),
        MetricValue("not_verbatim_dump", copy, copy_d),
        MetricValue("no_forbidden_facts", forb, forb_d),
    ]
