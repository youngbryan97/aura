"""Measure how her readers of comparisons formalize word problems they were not settled on (F23, point 23).

An exact engine can rightly solve the wrong formalization, so the formalization is scored itself, beside the answer.
Each problem in a set carries the strict order it states, in the engine's own form, or null where it asks for no end
of one strict order. The first set (``tests/fixtures/comparison_word_problems_20261218.json``) was written before the
reader was measured, and its faults were then mended; the second (``..._second.json``) was written after, and is
the one held out. Four readers are scored on each:

- before: the reader as it was at ``--before`` (one comparative, read by her shared parse only);
- her shared parse alone, and her Universal Dependencies parse alone, each reading as the reader now does;
- both: what is admitted, which is only what every parse here reads alike.

For each: how many it formalized as written (a refusal is right where there is nothing to formalize), how many it
admitted with a formalization that is wrong, how many it refused that could be read, and how many answers came out right
and wrong once the engine proved what it was given.

    python tools/measure_comparison_formalization.py [--cases PATH] [--before REF] [--json PATH]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.cognition import strict_comparisons as now  # noqa: E402

CASES = ROOT / "tests" / "fixtures" / "comparison_word_problems_20261218_second.json"


def _as_written(reading: dict[str, Any] | None) -> tuple[Any, ...] | None:
    if reading is None:
        return None
    pairs = sorted((c["greater"], c["lesser"]) for c in reading["comparisons"])
    return reading["dimension"], reading["find"], tuple(pairs)


def _answer(reading: dict[str, Any] | None) -> str | None:
    if reading is None:
        return None
    proof = now.prove_comparison_order(now.StrictComparisonProblem.model_validate(reading))
    return proof.get("answer") if proof.get("status") == "proved" else None


def _reader_before(ref: str) -> Any:
    source = subprocess.run(["git", "show", f"{ref}:core/cognition/strict_comparisons.py"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout
    module = types.ModuleType("strict_comparisons_before")
    exec(compile(source, f"{ref}:core/cognition/strict_comparisons.py", "exec"), module.__dict__)  # noqa: S102
    return module.read_strict_comparisons


def measure(before: str, path: Path = CASES) -> dict[str, Any]:
    from core.language.english_grammar import PARSER, UNIVERSAL, parse

    cases = json.loads(path.read_text("utf-8"))["cases"]
    old = _reader_before(before)

    def alone(name: str):
        def read(text: str) -> dict[str, Any] | None:
            doc = parse(text, name) if len(text) <= 4096 and "?" in text else None
            return now._read(doc) if doc is not None else None  # noqa: SLF001 - the reader's own one-parse reading
        return read

    readers = {f"before ({before})": old, "her shared parse alone": alone(PARSER),
               "her UD parse alone": alone(UNIVERSAL), "both, agreed": now.read_strict_comparisons}
    out: dict[str, Any] = {"cases": len(cases), "with no reading": sum(c["reading"] is None for c in cases),
                           "readers": {}, "missed": {}}
    for label, read in readers.items():
        row = {"formalized as written": 0, "admitted wrong": 0, "refused though readable": 0,
               "answered right": 0, "answered wrong": 0}
        missed = []
        for case in cases:
            got = read(case["text"])
            if _as_written(got) == _as_written(case["reading"]):
                row["formalized as written"] += 1
            elif got is None:
                row["refused though readable"] += 1
                missed.append(case["text"])
            else:
                row["admitted wrong"] += 1
                missed.append(case["text"])
            answer = _answer(got)
            if answer is not None:
                row["answered right" if answer == case["answer"] else "answered wrong"] += 1
        out["readers"][label] = row
        out["missed"][label] = missed
    out["answerable"] = sum(c["answer"] is not None for c in cases)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--before", default="c0bdecb49", help="the commit whose reader is measured as it was")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = measure(args.before, args.cases)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{result['cases']} problems, {result['with no reading']} with no strict order to read, "
          f"{result['answerable']} with an answer")
    for label, row in result["readers"].items():
        print(f"{label:28s} {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
