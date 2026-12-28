"""Read the shards of one closure run together: what was tried, what moved K*, and what each later round would add.

    python tools/read_closure_parts.py DIR/s71-0 DIR/s71-1 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.subject.influence import rounds, tried_by_nobody  # noqa: E402


def together(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """One account of every shard. `varied` counts the swaps that had something to swap; the rest were alike in both moments."""
    results = {name: row for part in parts for name, row in part["results"].items()}
    reached: dict[str, dict[str, int]] = {}
    for part in parts:
        reached.update(part.get("reached_outside") or {})
    # `reached` parts a unit from its attribute with a bar, `results` with a dot.
    named = {swap.replace("|", ".", 1): swap for swap in reached}
    moved = sorted({named.get(name, name) for part in parts for name in part["moves_k_star"]})
    return {
        "ended": sum(1 for part in parts if "verdict" in part),
        "parts": len(parts),
        "tried": len(results),
        "varied": sorted(name for name, row in results.items() if row["tested"]),
        "tried_by_nobody": tried_by_nobody(parts),
        "moved": {name: results[name.replace("|", ".", 1)] for name in moved},
        "residue": [row for part in parts for row in part["residue"]],
        "one_offs": [row for part in parts for row in part.get("one_offs", [])],
        "rounds": rounds(moved, reached),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parts", nargs="+", type=Path)
    args = parser.parse_args(argv)
    files = [path / "interventional_closure.json" for path in args.parts]
    absent = [str(path) for path in files if not path.exists()]
    if absent:
        print(f"no results yet from: {absent}")
        return 2
    whole = together([json.loads(path.read_text()) for path in files])
    print(f"{whole['ended']} of {whole['parts']} shards ended; {whole['tried']} swaps tried, "
          f"{len(whole['varied'])} of them with something to swap")
    print(f"tried by nobody: {len(whole['tried_by_nobody'])} {whole['tried_by_nobody'][:10]}")
    print(f"untouched rolls that moved: {len(whole['residue'])}; one-offs: {len(whole['one_offs'])}")
    for name, row in whole["moved"].items():
        print(f"moves K*: {name}: K {row['moved_k']}/{row['tested']}, held {row['moved_held']}/{row['tested']}, "
              f"max {row['max_k']:.3g}")
    for index, added in enumerate(whole["rounds"], 1):
        print(f"round {index} adds: {added}")
    return 0 if whole["ended"] == whole["parts"] and not whole["tried_by_nobody"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
