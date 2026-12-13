"""Allow `python -m rag_bench` from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
root_s = str(ROOT)
if sys.path and sys.path[0] == root_s:
    pass
else:
    if root_s in sys.path:
        sys.path.remove(root_s)
    sys.path.insert(0, root_s)

# Drop a namespace package created from this directory when launched as -m.
sys.modules.pop("rag_bench", None)

from rag_bench.cli import main  # noqa: E402

raise SystemExit(main())
