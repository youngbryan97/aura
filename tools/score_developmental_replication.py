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
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--signature", type=Path, help="Detached Ed25519 signature in hex")
    parser.add_argument("--evaluator-public-key", type=Path, help="Pinned Ed25519 public key in hex")
    parser.add_argument(
        "--rdq-study", action="append", nargs=4, type=Path,
        metavar=("PLAN", "OBSERVATIONS", "SIGNATURE", "KEY"), help="Repeat for each study in an RDQ campaign",
    )
    args = parser.parse_args()
    from core.evaluation.developmental_replication import (
        score_developmental_replication,
        score_recursive_development_qualification,
    )
    from core.evaluation.preregistration import load_preregistration
    from tools.run_semantic_program_replication import _load_json

    def read_study(plan, observation, signature, key):
        return (
            load_preregistration(plan), _load_json(observation, max_bytes=32 * 1024 * 1024),
            bytes.fromhex(signature.read_text(encoding="ascii")),
            bytes.fromhex(key.read_text(encoding="ascii")),
        )

    single = args.plan, args.observations, args.signature, args.evaluator_public_key
    if args.rdq_study and not any(single):
        result = score_recursive_development_qualification([read_study(*paths) for paths in args.rdq_study])
        passed = result["passed"]
    elif not args.rdq_study and all(single):
        plan, observation, signature, key = read_study(*single)
        result = score_developmental_replication(plan, observation, signature=signature, evaluator_public_key=key)
        qualification = result["qualification"]
        passed = result["measured_comparisons_passed"] and (qualification is None or qualification["passed"])
    else:
        parser.error("provide the four single-study inputs or repeat --rdq-study for each campaign study")
    print(json.dumps(result, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
