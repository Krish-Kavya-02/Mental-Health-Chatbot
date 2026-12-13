"""Implementation-agnostic RAG / context / behavior benchmark.

Scoring never imports or rewards a particular chatbot implementation.
Systems under test plug in through :class:`rag_bench.protocol.RagAdapter`.
"""

from rag_bench.runner import run_benchmark
from rag_bench.report import format_report, to_json
from rag_bench.types import CaseScore, RunReport

__version__ = "0.1.0"
__all__ = [
    "run_benchmark",
    "format_report",
    "to_json",
    "CaseScore",
    "RunReport",
    "__version__",
]
