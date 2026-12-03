#!/usr/bin/env python3
"""A result built into a local dictionary that nothing ever reads.

The half-wired shape this looks for: a function assembles a mapping, fills it
in, and drops it. The keys look like a channel — `results["valence"] = ...`,
`out["consumers"] = ...` — and the mapping is never returned, never passed to
anything, never read back. Whatever computed the values ran for nothing, and
the tests that cover the computation all pass.

    python tools/audit_return_paths_into_local_dicts.py            # list them
    python tools/audit_return_paths_into_local_dicts.py --check    # fail on new

The audit follows each dictionary allocation through local aliases and
assignments. A later binding of the same name is a different value. A
discarded mutation result does not read the dictionary for its contents.
Ambiguous control transfers and closures are handled conservatively.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "config" / "local_dict_return_path_baseline.json"

#: Where a dropped return path costs something. Cognition carries state between
#: phases; the subject core is what measures it.
SCANNED: tuple[str, ...] = (
    "core/phases/",
    "core/consciousness/",
    "core/subject/",
    "core/agency/",
    "core/affect/",
)

#: A mapping this small is a lookup table, not a result being assembled.
MIN_KEYS: int = 2


def _is_dict_source(node: ast.AST) -> bool:
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "dict"
    )


def _functions(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


@dataclass(frozen=True)
class _Value:
    direct: frozenset[ast.stmt] = frozenset()
    upstream: frozenset[ast.stmt] = frozenset()

    @property
    def sources(self) -> frozenset[ast.stmt]:
        return self.direct | self.upstream

    def union(self, other: _Value) -> _Value:
        return _Value(self.direct | other.direct, self.upstream | other.upstream)


_ENV = dict[str, _Value]
_EMPTY = _Value()
_MUTATIONS = frozenset({"update", "setdefault", "pop", "popitem", "clear", "__setitem__", "__delitem__"})


@dataclass
class _MappingSite:
    name: str
    writes: dict[ast.AST, object] = field(default_factory=dict)


def _merge(*environments: _ENV | None) -> _ENV:
    merged: _ENV = {}
    for env in environments:
        for name, value in (env or {}).items():
            merged[name] = merged.get(name, _EMPTY).union(value)
    return merged


class _ReturnPaths:
    """Track each allocation through the local bindings that can reach a use."""

    def __init__(self, function: ast.FunctionDef | ast.AsyncFunctionDef):
        self.sites: dict[ast.stmt, _MappingSite] = {}
        self.read: set[ast.stmt] = set()
        self._external_bindings: set[str] = set()
        pending = list(function.body)
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                self._external_bindings.update(node.names)
            elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                pending.extend(ast.iter_child_nodes(node))
        self._block(function.body, {})

    def _write(self, value: _Value, node: ast.AST, key: object) -> None:
        for site in value.direct:
            self.sites[site].writes[node] = key

    def _expr(self, expression: ast.AST | None, env: _ENV) -> _Value:
        if expression is None:
            return _EMPTY
        if isinstance(expression, ast.Name) and isinstance(expression.ctx, ast.Load):
            return env.get(expression.id, _EMPTY)
        if isinstance(expression, ast.Call):
            if _is_dict_source(expression):
                return _Value(upstream=frozenset().union(*(
                    self._expr(argument, env).sources for argument in (*expression.args, *expression.keywords)
                )))
            for argument in (*expression.args, *expression.keywords):
                self.read.update(self._expr(argument, env).sources)
            function = expression.func
            if isinstance(function, ast.Attribute) and function.attr in _MUTATIONS:
                receiver = self._expr(function.value, env)
                self._write(receiver, expression, f"<{function.attr}>")
                if function.attr in {"pop", "popitem", "setdefault"}:
                    return _Value(upstream=receiver.sources)
                return _EMPTY
            self.read.update(self._expr(function, env).sources)
            return _EMPTY
        roots = frozenset().union(*(self._expr(child, env).sources for child in ast.iter_child_nodes(expression)))
        if isinstance(expression, (ast.Subscript, ast.Compare, ast.FormattedValue, ast.Yield, ast.YieldFrom)):
            self.read.update(roots)
        return _Value(upstream=roots)

    def _target(self, target: ast.AST, value: _Value, env: _ENV) -> None:
        if isinstance(target, ast.Name):
            if target.id in self._external_bindings:
                self.read.update(value.sources)
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            for child in target.elts:
                self._target(child, _Value(upstream=value.sources), env)
        elif isinstance(target, ast.Starred):
            self._target(target.value, _Value(upstream=value.sources), env)
        elif isinstance(target, ast.Subscript):
            slot = target.slice
            self._write(self._expr(target.value, env), target, slot.value if isinstance(slot, ast.Constant) else "<computed>")
            self.read.update(value.sources | self._expr(slot, env).sources)
        else:
            self.read.update(value.sources | self._expr(target, env).sources)

    def _bind(self, node: ast.Assign | ast.AnnAssign, env: _ENV) -> None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if node.value is None:
            return
        value = self._expr(node.value, env)
        if _is_dict_source(node.value) and (name := next((t.id for t in targets if isinstance(t, ast.Name)), "")):
            self.sites.setdefault(node, _MappingSite(name))
            value = _Value(frozenset({node}), value.sources)
        for target in targets:
            self._target(target, value, env)

    def _loop(self, node: ast.For | ast.AsyncFor | ast.While, env: _ENV) -> _ENV:
        if not isinstance(node, ast.While):
            self.read.update(self._expr(node.iter, env).sources)
        before = env
        while True:
            local = dict(before)
            if isinstance(node, (ast.For, ast.AsyncFor)):
                self._target(node.target, _EMPTY, local)
            else:
                self.read.update(self._expr(node.test, local).sources)
            stops: list[_ENV] = []
            continues: list[_ENV] = []
            tail = self._block(node.body, local, jumps=(stops, continues))
            after = _merge(before, tail, *continues)
            if before == after:
                break
            before = after
        return _merge(after, self._block(node.orelse, after), *stops)

    def _block(
        self, body: list[ast.stmt], env: _ENV, *, jumps: tuple[list[_ENV], list[_ENV]] | None = None,
    ) -> _ENV | None:
        env = dict(env)
        for node in body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                self._bind(node, env)
            elif isinstance(node, ast.Expr):
                self._expr(node.value, env)
            elif isinstance(node, (ast.Return, ast.Raise)):
                self.read.update(self._expr(node, env).sources)
                return None
            elif isinstance(node, (ast.Break, ast.Continue)):
                if jumps is not None:
                    jumps[isinstance(node, ast.Continue)].append(env)
                return None
            elif isinstance(node, ast.If):
                self.read.update(self._expr(node.test, env).sources)
                yes, no = self._block(node.body, env, jumps=jumps), self._block(node.orelse, env, jumps=jumps)
                if yes is None and no is None:
                    return None
                env = _merge(yes, no)
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                env = self._loop(node, env)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    self.read.update(self._expr(item.context_expr, env).sources)
                    if item.optional_vars:
                        self._target(item.optional_vars, _EMPTY, env)
                env = _merge(env, self._block(node.body, env, jumps=jumps))
            else:
                # Complex control transfers and closures can observe a value
                # through routes that a local assignment alone cannot prove.
                for child in ast.walk(node):
                    if isinstance(child, ast.Name):
                        self.read.update(self._expr(child, env).sources)
        return env

    def dropped(self):
        for allocation, site in self.sites.items():
            if allocation not in self.read and len(site.writes) >= MIN_KEYS:
                writes = sorted(site.writes, key=lambda node: (node.lineno, node.col_offset))
                yield site.name, allocation.lineno, [site.writes[node] for node in writes]


def findings() -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for root in SCANNED:
        base = REPO / root
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = str(path.relative_to(REPO))
            try:
                tree = ast.parse(path.read_text(errors="replace"))
            except SyntaxError:
                continue
            for function in _functions(tree):
                for name, line, keys in _ReturnPaths(function).dropped():
                    out.append(
                        {
                            "file": rel,
                            "function": function.name,
                            "name": name,
                            "line": line,
                            "keys": keys[:6],
                            "key_count": len(keys),
                        }
                    )
    return out


def _key(item: dict[str, object]) -> str:
    return f"{item['file']}:{item['function']}:{item['name']}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()

    found = findings()
    keys = sorted({_key(item) for item in found})

    if args.write_baseline:
        BASELINE.write_text(json.dumps({"allowed": keys}, indent=2) + "\n")
        print(f"baseline written: {len(keys)} site(s)")
        return 0

    allowed: set[str] = set()
    if BASELINE.is_file():
        allowed = set(json.loads(BASELINE.read_text()).get("allowed", []))

    for item in found:
        mark = " " if _key(item) in allowed else "+"
        print(
            f"{mark} {item['file']}:{item['line']}  {item['function']}: "
            f"{item['name']} takes {item['key_count']} write(s) "
            f"({', '.join(str(k) for k in item['keys'])}) and is never read"
        )
    print(f"\n{len(keys)} return path(s) that end in a local dictionary.")

    if not args.check:
        return 0
    new = sorted(set(keys) - allowed)
    gone = sorted(allowed - set(keys))
    if gone:
        print(f"\n{len(gone)} baseline entries are fixed; rerun with --write-baseline:")
        for key in gone:
            print(f"  - {key}")
    if new:
        print(f"\n{len(new)} NEW dropped return path(s):")
        for key in new:
            print(f"  + {key}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
