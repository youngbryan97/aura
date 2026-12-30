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
from tools.run_interventional_closure import never_took, wrote_into_core  # noqa: E402


def added(one: dict[str, int], two: dict[str, int]) -> dict[str, int]:
    """Two counts of failed steps as one."""
    return {name: one.get(name, 0) + two.get(name, 0) for name in sorted({*one, *two})}


def both(one: dict[str, Any], two: dict[str, Any]) -> dict[str, Any]:
    """Two shards' rows for one part as one row."""
    failed = added(one.get("failed_phases") or {}, two.get("failed_phases") or {})
    counts = {name: one[name] + two[name] for name in ("tested", "took", "moved_k", "moved_held") if None not in (one.get(name), two.get(name))}
    return {**one, **counts, "max_k": max(one["max_k"], two["max_k"]), "held_keys": sorted({*one["held_keys"], *two["held_keys"]}),
            "spilled": sorted({*one.get("spilled", ()), *two.get("spilled", ())}),
            **({"failed_phases": failed} if failed else {})}


def together(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """One account of every shard. `varied` counts the swaps that had something to swap; the rest were alike in both moments."""
    # A part made on first use is tried by every shard that has it, so one name can have a row from each.
    results: dict[str, dict[str, Any]] = {}
    reached: dict[str, dict[str, int]] = {}
    failed: dict[str, int] = {}
    for part in parts:
        failed = added(failed, part.get("failed_phases") or {})
        for name, row in part["results"].items():
            results[name] = both(results[name], row) if name in results else row
        for swap, seen in (part.get("reached_outside") or {}).items():
            into = reached.setdefault(swap, {})
            for name, times in seen.items():
                into[name] = into.get(name, 0) + times
    # `reached` parts a unit from its attribute with a bar, `results` with a dot.
    named = {swap.replace("|", ".", 1): swap for swap in reached}
    moved = sorted({named.get(name, name) for part in parts for name in part["moves_k_star"]})
    return {
        "ended": sum(1 for part in parts if "verdict" in part),
        "parts": len(parts),
        "tried": len(results),
        "varied": sorted(name for name, row in results.items() if row["tested"]),
        "tried_by_nobody": tried_by_nobody(parts),
        "never_took": never_took(results),
        "wrote_into_core": wrote_into_core(results),
        "mixed_objects": sorted({kind for part in parts for kind in part.get("mixed_objects", ())}),
        "moved": {name: results[name.replace("|", ".", 1)] for name in moved},
        "residue": [row for part in parts for row in part["residue"]],
        "one_offs": [row for part in parts for row in part.get("one_offs", [])],
        "rounds": rounds(moved, reached),
        # A report made before 29 December 2026 has no count, which isn't the same as none.
        "failed_phases": failed if all("failed_phases" in part for part in parts) else None,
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
    print(f"no swap changed: {len(whole['never_took'])} {whole['never_took'][:10]}")
    print(f"written into the core by the restore: {len(whole['wrote_into_core'])} {whole['wrote_into_core'][:10]}")
    print(f"objects that a restore wrote two contents into: {whole['mixed_objects']}")
    print(f"untouched rolls that moved: {len(whole['residue'])}; one-offs: {len(whole['one_offs'])}")
    print(f"steps of a turn that failed or were cut off: {'not counted' if whole['failed_phases'] is None else whole['failed_phases']}")
    for name, row in whole["moved"].items():
        print(f"moves K*: {name}: K {row['moved_k']}/{row['tested']}, held {row['moved_held']}/{row['tested']}, "
              f"max {row['max_k']:.3g}")
    for index, added in enumerate(whole["rounds"], 1):
        print(f"round {index} adds: {added}")
    unknown = whole["tried_by_nobody"] or whole["never_took"] or whole["wrote_into_core"]
    return 0 if whole["ended"] == whole["parts"] and not unknown else 1


if __name__ == "__main__":
    raise SystemExit(main())
