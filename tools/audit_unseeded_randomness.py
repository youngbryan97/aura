#!/usr/bin/env python3
"""Every generator in the tree that nothing can seed and nothing can rewind.

A paired experiment subtracts one arm from another. That subtraction is a
measurement only if the two arms would have been identical without the
intervention, and a private generator breaks that twice over: `random.seed()`
does not reach it, so a campaign is not reproducible; and a snapshot of the
process generators cannot put it back, so two arms started from one state draw
different numbers and the difference lands in the floor under every edge.

The synaptic cleft held one. Release through it is probabilistic, every
interiority faculty publishes through it and the layer runs on every turn, so
unseeded randomness sat in the cognitive path where nothing could see it.

    python tools/audit_unseeded_randomness.py            # list them
    python tools/audit_unseeded_randomness.py --check    # fail on a new one

What counts as seeded: a generator built with an argument (a seed, or a
generator passed in by the caller), or the process-wide `random` / `np.random`
modules, which a harness can save and restore. What counts as unseeded is a
constructor called with nothing.
"""

from __future__ import annotations

import argparse
import ast
import json
import symtable
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "config" / "unseeded_randomness_baseline.json"

#: Constructors that return a generator of their own.
MAKERS: dict[str, str] = {
    "random.Random": "random",
    "random.SystemRandom": "random",
    "numpy.random.default_rng": "numpy",
    "numpy.random.RandomState": "numpy",
    "numpy.random.Generator": "numpy",
}

#: Where a private generator is the point rather than a leak. A sandbox that
#: draws its own scenarios is not in the organism's causal path.
EXEMPT_DIRS: tuple[str, ...] = ("core/engineering/",)


class _ImportBindings(ast.NodeVisitor):
    """Resolve Python name bindings before matching constructor identities."""

    def __init__(self, symbols: symtable.SymbolTable) -> None:
        self.scopes = [symbols]
        self.imports: dict[int, dict[str, set[str]]] = {}
        self.visited_scopes: set[int] = set()
        self.calls: list[tuple[ast.Call, int, str, str]] = []
        self.comprehension_targets: list[set[str]] = []

    def visit(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            self._visit_function(node)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            self._visit_comprehension(node)
        else:
            super().visit(node)

    def _owner(self, name: str) -> symtable.SymbolTable:
        current = self.scopes[-1]
        if len(self.scopes) == 1:
            return current
        if name in current.get_identifiers():
            symbol = current.lookup(name)
            if symbol.is_local() and not symbol.is_declared_global():
                return current
            if symbol.is_global():
                return self.scopes[0]
        for parent in reversed(self.scopes[1:-1]):
            if parent.get_type() == "class" or name not in parent.get_identifiers():
                continue
            if parent.lookup(name).is_local():
                return parent
        return self.scopes[0]

    def _record_import(self, bound: str, target: str) -> None:
        bindings = self.imports.setdefault(self._owner(bound).get_id(), {})
        bindings.setdefault(bound, set()).add(target)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            self._record_import(bound, alias.name if alias.asname else bound)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and not node.level:
            for alias in node.names:
                if alias.name != "*":
                    self._record_import(alias.asname or alias.name, f"{node.module}.{alias.name}")

    def visit_Call(self, node: ast.Call) -> None:
        root = node.func
        attributes: list[str] = []
        while isinstance(root, ast.Attribute):
            attributes.append(root.attr)
            root = root.value
        if (
            isinstance(root, ast.Name) and not node.args and not node.keywords
            and not any(root.id in targets for targets in self.comprehension_targets)
        ):
            self.calls.append((node, self._owner(root.id).get_id(), root.id, ".".join(reversed(attributes))))
        self.generic_visit(node)

    def _scope(self, name: str, line: int) -> symtable.SymbolTable:
        for child in self.scopes[-1].get_children():
            if child.get_name() == name and child.get_lineno() == line and child.get_id() not in self.visited_scopes:
                self.visited_scopes.add(child.get_id())
                return child
        raise LookupError(f"no symbol table for {name} at line {line}")

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        for decorator in getattr(node, "decorator_list", ()):
            self.visit(decorator)
        generic = bool(getattr(node, "type_params", ()))
        name = node.name if not isinstance(node, ast.Lambda) else "lambda"
        if generic:
            self.scopes.append(self._scope(name, node.lineno))
        self.visit(node.args)
        returns = getattr(node, "returns", None)
        if returns is not None:
            self.visit(returns)
        self.scopes.append(self._scope(name, node.lineno))
        if isinstance(node, ast.Lambda):
            self.visit(node.body)
        else:
            for statement in node.body:
                self.visit(statement)
        self.scopes.pop()
        if generic:
            self.scopes.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        generic = bool(node.type_params)
        if generic:
            self.scopes.append(self._scope(node.name, node.lineno))
        for expression in (*node.bases, *node.keywords):
            self.visit(expression)
        self.scopes.append(self._scope(node.name, node.lineno))
        for statement in node.body:
            self.visit(statement)
        self.scopes.pop()
        if generic:
            self.scopes.pop()

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        # Type aliases are lazily evaluated annotation scopes and cannot bind
        # a constructor into the executable scope the audit measures.
        return

    def _visit_comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        self.visit(node.generators[0].iter)
        # The first iterable is evaluated in the outer scope. All the loop
        # targets are local to the comprehension from there on.
        targets = {
            bound.id for generator in node.generators for bound in ast.walk(generator.target)
            if isinstance(bound, ast.Name) and isinstance(bound.ctx, ast.Store)
        }
        # CPython inlines list, set and dict comprehensions starting in 3.12.
        generator_scope = isinstance(node, ast.GeneratorExp)
        if generator_scope:
            self.scopes.append(self._scope("genexpr", node.lineno))
        self.comprehension_targets.append(targets)
        for index, generator in enumerate(node.generators):
            if index:
                self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.comprehension_targets.pop()
        if generator_scope:
            self.scopes.pop()


def unseeded_calls(source: str, path: str) -> list[tuple[int, str]]:
    tree = ast.parse(source, filename=path)
    bindings = _ImportBindings(symtable.symtable(source, path, "exec"))
    bindings.visit(tree)
    found = set()
    for call, owner, bound, attributes in bindings.calls:
        for binding in bindings.imports.get(owner, {}).get(bound, ()):
            qualified = f"{binding}.{attributes}" if attributes else binding
            if qualified in MAKERS:
                found.add((call.lineno, qualified))
    return sorted(found)


def findings(roots: tuple[str, ...] = ("core",)) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for root in roots:
        for path in sorted((REPO / root).rglob("*.py")):
            rel = str(path.relative_to(REPO))
            if any(rel.startswith(skip) for skip in EXEMPT_DIRS):
                continue
            try:
                calls = unseeded_calls(path.read_text(errors="replace"), rel)
            except SyntaxError:
                continue
            out.extend(
                {"file": rel, "line": line, "call": f"{name}()", "kind": MAKERS[name]}
                for line, name in calls
            )
    return out


def _key(item: dict[str, object]) -> str:
    return f"{item['file']}:{item['call']}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="fail on anything new")
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()

    found = findings()
    keys = sorted({_key(item) for item in found})

    if args.write_baseline:
        BASELINE.write_text(json.dumps({"allowed": keys}, indent=2) + "\n")
        print(f"baseline written: {len(keys)} sites")
        return 0

    allowed = set()
    if BASELINE.is_file():
        allowed = set(json.loads(BASELINE.read_text()).get("allowed", []))

    for item in found:
        mark = " " if _key(item) in allowed else "+"
        print(f"{mark} {item['file']}:{item['line']}  {item['call']}")
    print(f"\n{len(keys)} site(s) hold a generator nothing can seed or rewind.")

    if not args.check:
        return 0
    new = sorted(set(keys) - allowed)
    gone = sorted(allowed - set(keys))
    if gone:
        print(f"\n{len(gone)} baseline entries are fixed; rerun with --write-baseline:")
        for key in gone:
            print(f"  - {key}")
    if new:
        print(f"\n{len(new)} NEW unseeded generator(s):")
        for key in new:
            print(f"  + {key}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
