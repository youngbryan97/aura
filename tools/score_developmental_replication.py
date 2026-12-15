#!/usr/bin/env python3
"""Grade a frozen developmental experiment from an external evaluator's signed observations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--signature", required=True, type=Path, help="Detached Ed25519 signature in hex")
    parser.add_argument("--evaluator-public-key", required=True, type=Path, help="Pinned Ed25519 public key in hex")
    args = parser.parse_args()
    from core.evaluation.developmental_replication import score_developmental_replication
    from core.evaluation.preregistration import load_preregistration
    from tools.run_semantic_program_replication import _load_json

    result = score_developmental_replication(
        load_preregistration(args.plan), _load_json(args.observations, max_bytes=32 * 1024 * 1024),
        signature=bytes.fromhex(args.signature.read_text(encoding="ascii")),
        evaluator_public_key=bytes.fromhex(args.evaluator_public_key.read_text(encoding="ascii")),
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["measured_comparisons_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
