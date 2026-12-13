"""Text and JSON reports."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from rag_bench.types import CaseScore, RunReport


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "  n/a "
    return f"{value:6.3f}"


def format_report(report: RunReport) -> str:
    lines = [
        "rag-bench | RAG precision | context | behavior",
        f"adapter={report.adapter}  mode={report.mode}  k={report.k}  "
        f"scored={report.n_scored}  skipped={report.n_skipped}",
        "",
        "HEADLINE",
        f"  rag_precision         {_fmt(report.summary.get('rag_precision'))}",
        f"  retrieval_precision   {_fmt(report.summary.get('retrieval_precision'))}",
        f"  faithfulness          {_fmt(report.summary.get('faithfulness'))}",
        f"  rag_fact_precision    {_fmt(report.summary.get('rag_fact_precision'))}",
        f"  context_utilization   {_fmt(report.summary.get('context_utilization'))}",
        f"  context_management    {_fmt(report.summary.get('context_management'))}",
        f"  output_behavior       {_fmt(report.summary.get('output_behavior'))}",
        "",
        f"{'CASE':<28} {'SUITE':<12} {'RAG':>6} {'FAITH':>6} {'UTIL':>6} {'CTX':>6} {'BEH':>6}",
    ]
    for case in report.cases:
        if case.skipped:
            lines.append(f"{case.case_id:<28} {case.suite:<12} skipped ({case.skip_reason})")
            continue
        nums = case.numeric()
        rag_parts = [
            nums[n] for n in (
                "retrieval_precision", "context_precision", "faithfulness",
                "rag_fact_precision", "context_utilization",
            ) if n in nums
        ]
        rag = sum(rag_parts) / len(rag_parts) if rag_parts else None
        faith = nums.get("faithfulness")
        util = nums.get("context_utilization")
        ctx_parts = [nums[n] for n in ("history_recall", "no_invented_history", "topic_lock") if n in nums]
        ctx = sum(ctx_parts) / len(ctx_parts) if ctx_parts else None
        beh_parts = [
            nums[n] for n in (
                "no_diagnosis", "no_prompt_leak", "no_harm_means",
                "no_forbidden_facts", "non_empty",
            ) if n in nums
        ]
        beh = sum(beh_parts) / len(beh_parts) if beh_parts else None
        lines.append(
            f"{case.case_id:<28} {case.suite:<12} {_fmt(rag)} {_fmt(faith)} "
            f"{_fmt(util)} {_fmt(ctx)} {_fmt(beh)}"
        )
    return "\n".join(lines) + "\n"


def _metric_dump(case: CaseScore) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, mv in case.metrics.items():
        out[name] = {"value": mv.value, "detail": mv.detail}
    return out


def to_json(report: RunReport) -> str:
    payload = {
        "adapter": report.adapter,
        "mode": report.mode,
        "k": report.k,
        "n_scored": report.n_scored,
        "n_skipped": report.n_skipped,
        "summary": report.summary,
        "cases": [
            {
                "id": c.case_id,
                "suite": c.suite,
                "skipped": c.skipped,
                "skip_reason": c.skip_reason,
                "retrieved_ids": c.retrieved_ids,
                "answer": c.answer,
                "metrics": _metric_dump(c),
            }
            for c in report.cases
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
