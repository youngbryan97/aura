#!/usr/bin/env python3
"""Whether a change makes Aura's architecture worse than the commit it was made on: the two trees scored alike, and
compared under the policy the signed baseline is held to (core/architecture_quality/gate.py).

The signed baseline (config/aura_architecture_quality_baseline.json) measures the whole tree against one fixed day, so
every push that grows anything after that day moves it toward red, whoever made the growth. Bryan, 12 December 2026,
asked that CI compare each push with the commit before it. A push is one change, and this asks only what that change
does.

A cycle is new where modules the earlier tree already has come to depend on each other as they did not. A module the
change adds that joins a cycle the earlier tree has is that cycle grown by one module: main's largest cycle holds most of
core, through core/runtime/errors.py, so nearly every new module that records a degradation joins it. Such a module is
named, and the cycle's size still counts in the debt compared. A cycle among the change's new modules alone, or one
that ties together modules of the earlier tree that were apart, is new.

Exit 0 where the change holds, 1 where it makes the architecture worse, 2 where the earlier commit cannot be read.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.architecture_quality.gate import ArchitectureQualityGate  # noqa: E402
from core.architecture_quality.scorer import score_codebase  # noqa: E402

#: The trees scored, as the signed baseline scores them (tools/closeout/architecture_quality_gate.py).
ROOTS = ("core", "interface", "infrastructure", "slo", "tools")
#: How the gate begins the reasons it gives a cycle not in the earlier tree, for each kind of cycle it reads: every
#: import, and the imports that run when a module loads.
_CYCLE_REASONS = {"cycles": ("new import cycle", "import-cycle metrics regressed"),
                  "executable_cycles": ("new executable dependency cycle",)}


def modules_of(tree: Path) -> set[str]:
    """The dotted names of the Python modules under ``tree``; a package by its own name."""
    return {".".join(p.relative_to(tree).with_suffix("").parts).removesuffix(".__init__") for p in tree.rglob("*.py")}


def joined_and_new(earlier: tuple[tuple[str, ...], ...], now: tuple[tuple[str, ...], ...],
                   had: set[str]) -> tuple[list[list[str]], list[list[str]]]:
    """Of the cycles in ``now`` that ``earlier`` does not have, the modules added to a cycle ``earlier`` had, and the
    cycles that are new. ``had`` names the earlier tree's modules."""
    old = [set(c) for c in earlier]
    seen = {tuple(sorted(c)) for c in earlier}
    joined: list[list[str]] = []
    new: list[list[str]] = []
    for cycle in now:
        if tuple(sorted(cycle)) in seen:
            continue
        kept, added = set(cycle) & had, set(cycle) - had
        if added and kept and any(kept <= o for o in old):
            joined.append(sorted(added))
        else:
            new.append(sorted(cycle))
    return joined, new


def compare(root: Path, before: str, include_roots: tuple[str, ...] = ROOTS) -> dict[str, Any]:
    """The change in ``root`` against the commit ``before``: both reports' summaries, the reasons the change regresses,
    the modules it adds to cycles the earlier tree has, and whether it holds."""
    with tempfile.TemporaryDirectory(prefix="arch_before_") as tmp:
        archive = Path(tmp) / "before.tar"
        present = [r for r in include_roots if subprocess.run(
            ["git", "-C", str(root), "cat-file", "-e", f"{before}:{r}"], capture_output=True).returncode == 0]
        subprocess.run(["git", "-C", str(root), "archive", "--format=tar", "-o", str(archive), before, *present],
                       check=True, capture_output=True)
        tree = Path(tmp) / "tree"
        tree.mkdir()
        with tarfile.open(archive) as tar:
            tar.extractall(tree, filter="data")
        earlier = score_codebase(tree, include_roots=include_roots)
        had = modules_of(tree)
    now = score_codebase(root, include_roots=include_roots)
    result = ArchitectureQualityGate(root, include_roots=include_roots).evaluate_reports(earlier, now)
    joined: list[list[str]] = []
    new: list[list[str]] = []
    reasons = list(result.reasons)
    for kind, begins in _CYCLE_REASONS.items():
        joined_here, new_here = joined_and_new(getattr(earlier, kind), getattr(now, kind), had)
        joined += [m for m in joined_here if m not in joined]
        new += [c for c in new_here if c not in new]
        if not new_here:
            reasons = [r for r in reasons if not r.startswith(begins)]
    return {"before": earlier.summary(), "after": now.summary(), "reasons": reasons, "joined": joined,
            "new_cycles": new, "passed": not reasons}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--root", default=str(ROOT), help="The repository, as changed")
    parser.add_argument("--before", required=True, help="The commit the change was made on")
    parser.add_argument("--json", action="store_true", help="Print the comparison as JSON")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    try:
        compared = compare(root, args.before)
    except subprocess.CalledProcessError as exc:
        print(f"architecture of the change: {args.before} could not be read: {exc.stderr.decode(errors='replace')}")
        return 2
    if args.json:
        print(json.dumps(compared, indent=2, sort_keys=True))
    else:
        print("before:", compared["before"])
        print("after: ", compared["after"])
        for reason in compared["reasons"]:
            print("-", reason)
        for added in compared["joined"]:
            print("- joins a cycle the earlier tree has:", ", ".join(added))
        print("architecture of the change:", "holds" if compared["passed"] else f"regressed against {args.before}")
    return 0 if compared["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
