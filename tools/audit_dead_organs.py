#!/usr/bin/env python3
"""Which registered organs nothing asks for, and which of their abilities nothing uses.

The subject-core battery kept finding the same defect: a mechanism written for
a job, registered under a name, and never called. The grounding engine, the
workspace's processor list, the two halves of the substrate stimulus path, the
lifetime reservoir's reading. None of them was visible from reading the code,
because each one looks finished from the inside.

This looks from the outside. Every name the container registers, against every
place in the tree that asks for a name. A service with no asker is not
necessarily dead — a few are fetched through a variable, and a few are meant to
be reached only from the routes — but the list is short enough to read, and
every entry is a question worth asking once.

There are two halves to the defect and this finds both. An organ nobody asks
for is one. The other is an organ that is asked for constantly and has an
ability nobody ever uses: `encode_text_to_stimulus` and `inject_stimulus` were
written for each other and nothing connected them; `inject_perceptual_frame` is
a dimension-by-dimension mapping of the world onto the substrate with no
sender; `AffectGroundingEngine.gather` was registered and called zero times.
None of those is a dead service. Each is a live service with a dead method.

It reports rather than fails, and the first list needs reading with care: a
service can be reached without ever being named. The perceptual pump is
registered, asked for by nobody, and started every boot — through the
capability registry, which resolves it by an accessor rather than a container
key. A gate on either number would be a gate on how the tree happens to spell a
lookup today.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

_KEY_FUNCTIONS = frozenset({"get_runtime_service", "has_runtime_service", "get_runtime_or_override"})
_CONTAINER_METHODS = frozenset({"get", "peek", "is_registered", "has"})
_CONTAINER_NAMES = frozenset({"ServiceContainer", "container"})


@dataclass
class SourceReferences:
    keyed_reads: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    presence_checks: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    method_references: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    dynamic_lookup_files: set[str] = field(default_factory=set)
    unparsed_files: set[str] = field(default_factory=set)

    def read(self, path: str, source: str, *, count_methods: bool) -> None:
        try:
            tree = ast.parse(source, filename=path)
        except (SyntaxError, ValueError):
            self.unparsed_files.add(path)
            return

        aliases = {name: name for name in _KEY_FUNCTIONS}
        containers = set(_CONTAINER_NAMES)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            for alias in node.names:
                if node.module in ("core.container", "core.runtime.service_registry") and alias.name in _KEY_FUNCTIONS:
                    aliases[alias.asname or alias.name] = alias.name
                if node.module == "core.container" and alias.name == "ServiceContainer":
                    containers.add(alias.asname or alias.name)

        for node in ast.walk(tree):
            if count_methods and isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                # Attribute references include bound callbacks and method calls.
                self.method_references[node.attr].add(path)
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            presence = False
            if isinstance(function, ast.Name) and (access := aliases.get(function.id)):
                presence = access == "has_runtime_service"
            elif isinstance(function, ast.Attribute) and function.attr in _CONTAINER_METHODS:
                owner = function.value
                if not ((isinstance(owner, ast.Name) and owner.id in containers)
                        or (isinstance(owner, ast.Attribute) and owner.attr in containers)):
                    continue
                presence = function.attr in ("is_registered", "has")
            else:
                continue
            name = node.args[0] if node.args else next(
                (argument.value for argument in node.keywords if argument.arg in ("name", "service_name")), None,
            )
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                index = self.presence_checks if presence else self.keyed_reads
                index[name.value].add(path)
            else:
                self.dynamic_lookup_files.add(path)


def indexed_references(*, count_methods: bool) -> SourceReferences:
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "core", "interface", "skills", "aura_main.py"], cwd=REPO,
    ).decode().split("\0")
    index = SourceReferences()
    for path in sorted(file for file in files if file.endswith(".py")):
        try:
            source = (REPO / path).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            index.unparsed_files.add(path)
        else:
            index.read(path, source, count_methods=count_methods)
    return index


def registered_names() -> list[str]:
    import os

    os.environ.setdefault("AURA_TESTING", "1")
    from core.container import ServiceContainer
    from core.service_registration import register_all_services

    register_all_services()
    services = getattr(ServiceContainer, "_services", {})
    return sorted(services)


#: Methods every object has or that a framework calls for you. Counting these
#: as dead would bury the ones that matter.
BORING: frozenset[str] = frozenset(
    {
        "start", "stop", "close", "reset", "run", "tick", "update", "shutdown",
        "get_status", "get_snapshot", "snapshot", "status", "to_dict", "as_dict",
        "summary", "get_summary", "health", "is_alive", "is_ready", "initialize",
    }
)


def public_methods(module_path: Path) -> list[str]:
    """Every public method defined on a class in one module, by name.

    Parsed rather than matched. A regex on indentation cannot tell a method
    from a function nested inside another function, and a nested function is
    nearly always a callback registered rather than called by name — this
    tool's own broadcast consumers are five of them, and counting those as dead
    would be the tool failing its own test.
    """
    try:
        tree = ast.parse(module_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, SyntaxError, ValueError):
        return []
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not item.name.startswith("_") and item.name not in BORING:
                    names.add(item.name)
    return sorted(names)


def dead_abilities(index: SourceReferences, limit: int = 40) -> list[dict[str, object]]:
    """Public methods on the organs, defined once and called from nowhere else.

    Scoped to the packages the cognitive cycle runs through, because a sweep of
    the whole tree returns more than anybody will read and the interesting ones
    are all here.
    """
    roots = (
        "core/consciousness",
        "core/affect",
        "core/ontogeny",
        "core/world_model",
        "core/memory",
        "core/agency",
        "core/being",
        "core/somatic",
    )
    found: list[dict[str, object]] = []
    for root in roots:
        for module in sorted((REPO / root).glob("*.py")):
            if module.name == "__init__.py":
                continue
            for name in public_methods(module):
                if not index.method_references.get(name, set()) - {str(module.relative_to(REPO))}:
                    found.append({"module": str(module.relative_to(REPO)), "method": name})
                    if len(found) >= limit * 4:
                        return found
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "artifacts" / "dead_organs.json")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--skip-methods", action="store_true")
    args = parser.parse_args()

    names = registered_names()
    index = indexed_references(count_methods=not args.skip_methods)
    unused = [name for name in names if not index.keyed_reads.get(name)]
    thin = [name for name in names if len(index.keyed_reads.get(name, ())) == 1]
    abilities = [] if args.skip_methods else dead_abilities(index)
    # Names reached by a mechanism other than a container lookup, so the list
    # above can be read without re-deriving this every time. Each one was
    # checked by hand and the reason is the value.
    reached_otherwise = {
        "perceptual_pump": "capability registry: boot_capabilities resolves its accessor",
        "screen_perception": "capability registry: same",
        "ontogeny": "imported directly by core/memory/intentional_retrieval.py",
        "nociception": "imported directly by core/affect/affect_grounding.py",
        "intentional_retriever": "constructed at the call site rather than resolved",
    }
    report = {
        "registered": len(names),
        "reached_without_being_named": reached_otherwise,
        "never_asked_for": unused,
        "asked_for_once": thin,
        "presence_checks_only": sorted(name for name in unused if name in index.presence_checks),
        "dynamic_lookup_files": sorted(index.dynamic_lookup_files),
        "unparsed_files": sorted(index.unparsed_files),
        "methods_nothing_calls": abilities,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    if not args.quiet:
        print(f"{len(names)} services registered")
        print(f"{len(unused)} registered names without a statically resolved keyed read:")
        for name in unused:
            print(f"  {name}")
        print(f"{len(thin)} asked for in exactly one place:")
        for name in thin:
            print(f"  {name}")
        print(f"{len(abilities)} public methods without an external attribute reference:")
        for entry in abilities:
            print(f"  {entry['module']}::{entry['method']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
