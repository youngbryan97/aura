#!/usr/bin/env python3
"""Give a book of kept procedures how the known problems of each kind are worded (core/learning/what_a_proof_covers.py).

A book induced from now on keeps this by itself. One made before 22 December 2026 does not have it, and its procedures answer only
what a checker can reach. The known problems are the ones each kind's procedures were checked on: its development problems.

Usage:
    give_book_wordings.py --book FILE --output FILE
"""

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
    parser.add_argument("--book", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from core.learning.procedures_from_solved_examples import ProcedureBook
    from core.learning.what_a_proof_covers import Wording
    from tools.induce_g09_procedures import problems

    book = ProcedureBook.from_json(json.loads(args.book.expanduser().read_text(encoding="utf-8")))
    left = {}
    for kind in sorted(book.procedures):
        try:
            known = [row["problem"] for row in problems(kind, "development")]
        except (KeyError, ValueError, FileNotFoundError) as exc:
            left[kind] = f"its problems were not found ({type(exc).__name__})"
            continue
        # An answer met since the kind was induced can add to the count. Fewer than the problems loaded means other problems.
        if len(known) > book.agreed.get(kind, 0):
            left[kind] = f"{len(known)} problems found and {book.agreed.get(kind, 0)} agreed with"
            continue
        book.wordings[kind] = Wording.of(known)
    args.output.expanduser().write_text(json.dumps(book.to_json()), encoding="utf-8")
    print(json.dumps({"worded": len(book.wordings), "left": left}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
