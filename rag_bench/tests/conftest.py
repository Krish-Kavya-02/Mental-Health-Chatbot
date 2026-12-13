from __future__ import annotations

import sys
from pathlib import Path

DIST = Path(__file__).resolve().parents[1]
if str(DIST) not in sys.path:
    sys.path.insert(0, str(DIST))
