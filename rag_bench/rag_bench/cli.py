"""CLI: python -m rag_bench run --adapter dummy"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from rag_bench.report import format_report, to_json
from rag_bench.runner import run_benchmark


def _build_adapter(name: str, persona: str):
    key = (name or "dummy").lower()
    if key == "dummy":
        from rag_bench.adapters.dummy import DummyAdapter
        return DummyAdapter(persona=persona)
    if key == "mindmate":
        from rag_bench.adapters.mindmate import MindMateAdapter
        return MindMateAdapter()
    raise SystemExit(f"unknown adapter '{name}' (dummy|mindmate)")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-bench",
        description=(
            "Implementation-agnostic benchmark for RAG precision, "
            "context management, and output behavior."
        ),
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Score an adapter on the gold cases")
    run.add_argument("--adapter", default="dummy", help="dummy | mindmate")
    run.add_argument(
        "--persona",
        default="faithful",
        choices=("faithful", "hallucinator", "ignorer"),
        help="Dummy adapter only: known-good / known-bad generators",
    )
    run.add_argument(
        "--mode",
        default="all",
        choices=("all", "retrieval", "grounding", "context", "behavior", "e2e"),
    )
    run.add_argument("--k", type=int, default=5)
    run.add_argument("--out", type=Path, default=None, help="Write JSON report here")
    run.add_argument("--cases", default="", help="Comma-separated case ids")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        adapter = _build_adapter(args.adapter, args.persona)
        case_ids = [c.strip() for c in args.cases.split(",") if c.strip()] or None
        report = run_benchmark(adapter, mode=args.mode, k=args.k, case_ids=case_ids)
        sys.stdout.write(format_report(report))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(to_json(report), encoding="utf-8")
            sys.stdout.write(f"\nJSON written to {args.out}\n")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
