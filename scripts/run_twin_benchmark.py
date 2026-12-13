"""Run the local synthetic Digital Therapeutic Twin policy benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.personalization.simulation import benchmark_policies, generate_synthetic_users


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=12)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crisis-rate", type=float, default=0.1)
    args = parser.parse_args()
    users = generate_synthetic_users(args.users, seed=args.seed, crisis_rate=args.crisis_rate)
    report = benchmark_policies(users, turns=args.turns, seed=args.seed)
    print(
        json.dumps(
            {name: metrics.__dict__ | {"crisis_override_rate": metrics.crisis_override_rate}
             for name, metrics in report.items()},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
