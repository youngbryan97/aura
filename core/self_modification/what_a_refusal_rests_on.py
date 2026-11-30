"""What a refusal of hers rests on, worked out from her code: where each value that led to it came from.

A function that builds an error and raises it, or hands it to something that records it, did what it was written to do.
A change to that function which stops it only stops it saying so. Repair by selection cannot tell such a change from a
mend, since the fault's test passes either way: LIVE 26 and 27 November 2026 her loop offered two. So what should change
is sought where what it refused came from.

Her model was asked where that was until 30 November 2026. It had read 12 refusals. On 3 of them the answer it chose and
its own words agreed, and on 6 they agreed whether the function should be left. Eleven mends were stopped by what it
said. Bryan, that day: "The model will hallucinate. The point is for the system to be the authority and direction."

What decides that a refusal is made is the conditions it is inside and, up to the nearest of them, whatever would have
left before it. Each value in those is followed back through what could have set it, as a backward program slice does
(Weiser, 1981), to where it came from:

- GIVEN: what the function was called with. What should change may be in the call.
- USED: what something else came back with: another function, a program, the clock, a file. It may be in that.
- HELD: what she was holding: a field of the object, or something kept in the module.

What comes to the same each time for the same input is looked through to what it was given, and a function of hers is
read to see whether it does. What is neither is a rule the function was written with.

It says where the values came from, and not which of them was wrong. A check that is wrong itself reads the same as one
that is right. ``could_be_the_check`` says only that nothing here rules it out: it raises, it rests on nothing outside, and
nothing before it reaches outside. Whether any call gets past it is found by running it (what_gets_past_a_check.py).
"""
from __future__ import annotations

import ast
import builtins
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from core.self_modification.where_a_fault_lies import (
    imports_of,
    raised_here,
    statement_at,
    version_of,
)

__all__ = ["RestsOn", "functions_it_rests_on", "what_it_rests_on"]

_Function = ast.FunctionDef | ast.AsyncFunctionDef

#: Built-in functions whose answer is not settled by what they are given.
_REACHES_OUT = frozenset({"open", "input", "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "breakpoint", "id"})
_BUILT_IN = frozenset(dir(builtins))
#: Modules of Python's own whose functions come to the same each time for the same input.
_SETTLED = frozenset({"ast", "base64", "binascii", "collections", "copy", "dataclasses", "decimal", "difflib", "enum", "fractions",
                      "functools", "hashlib", "html", "itertools", "json", "math", "operator", "re", "statistics", "string", "struct",
                      "textwrap", "typing", "unicodedata"})
#: What a value of one of Python's own kinds can be asked of itself. Anything else asked of a value may look outside it, as
#: ``path.exists()`` does.
_ASKED_OF_A_VALUE = frozenset(name for kind in (str, bytes, int, float, list, tuple, dict, set, frozenset)
                              for name in dir(kind) if not name.startswith("__"))
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_LEAVES = (ast.Return, ast.Raise, ast.Continue, ast.Break)
#: What keeps a function's answers and changes none of them.
_KEEPS_ANSWERS = frozenset({"cache", "lru_cache"})


@dataclass(frozen=True)
class RestsOn:
    """What one refusal rests on, each by the name it has in the function."""

    given: tuple[str, ...]
    used: tuple[str, ...]
    held: tuple[str, ...]
    #: The version of the function it was worked out from (where_a_fault_lies.version_of).
    function_digest: str
    #: Whether it tells of something and goes on, as what records an error does, and does not raise.
    a_report: bool = False
    #: The first and last line of what makes the error, and the lines of the conditions nearest to it.
    made_at: tuple[int, int] = (0, 0)
    checked_at: tuple[int, ...] = ()
    #: Whether all that can run before it only works something out, so that trying the check with something else, as far
    #: as where the error would be made, does nothing but try it.
    only_works_out_before: bool = False

    @property
    def could_be_the_check(self) -> bool:
        """Whether nothing in her code rules out that the check itself is wrong."""
        return bool(not self.a_report and not self.used and (self.given or self.held) and self.checked_at
                    and self.made_at[0] not in self.checked_at and self.only_works_out_before)

    @property
    def only_on_what_it_was_given(self) -> bool:
        return bool(self.given) and not self.used and not self.held

    def says(self) -> str:
        """What it rests on, in words."""
        parts = [f"{what} ({', '.join(names)})" for what, names in (
            ("what it was called with", self.given), ("what something else came back with", self.used),
            ("what was being held", self.held)) if names]
        return " and ".join(parts) or "its own rules and nothing else"

    def as_kept(self) -> dict[str, object]:
        return {"given": list(self.given), "used": list(self.used), "held": list(self.held), "function_digest": self.function_digest}


def what_it_rests_on(source: str, qualname: str, line: int, error_type: str, *, root: Path | None = None,
                     module: str = "") -> RestsOn | None:
    """What the refusal at ``line`` of ``source`` rests on; None where the function did not make it itself, or is not there.
    ``root`` is where her source is, for reading the functions of hers it uses, and ``module`` is this one's name there."""
    if not raised_here(source, line, error_type):
        return None
    hers = _HerSource(root)
    held = hers.parsed(source, module)
    function = held.functions.get(qualname) if held is not None else None
    statement = statement_at(held.tree, line) if held is not None else None
    if held is None or function is None or statement is None or not _inside(function, statement):
        return None
    traced = _Trace(held, qualname, function, hers)
    checked: set[int] = set()
    for condition, at, nearest in _what_decides(function, statement):
        traced.follow(condition, at)
        if nearest and isinstance(condition, ast.expr):
            checked |= set(range(condition.lineno, (condition.end_lineno or condition.lineno) + 1))
    before = _Trace(held, qualname, function, hers)
    return RestsOn(tuple(sorted(traced.given)), tuple(sorted(traced.used)), tuple(sorted(traced.held)), version_of(source, qualname),
                   a_report=not isinstance(statement, ast.Raise), made_at=(statement.lineno, statement.end_lineno or statement.lineno),
                   checked_at=tuple(sorted(checked)),
                   only_works_out_before=before.only_works_out(function, statement.lineno - 1))


def functions_it_rests_on(source: str, qualname: str, line: int, *, root: Path | None = None, module: str = "") -> list[tuple[str, str]]:
    """The functions of hers that what is at ``line`` of ``qualname`` rests on, as their modules and names, in the order
    they are met: those what it says came from, and those of the conditions that decided it. [] where it is not there."""
    hers = _HerSource(root)
    held = hers.parsed(source, module)
    function = held.functions.get(qualname) if held is not None else None
    statement = statement_at(held.tree, line) if held is not None else None
    if held is None or function is None or statement is None or not _inside(function, statement):
        return []
    traced = _Trace(held, qualname, function, hers)
    traced.follow(statement, statement.end_lineno or statement.lineno)
    for condition, at, _nearest in _what_decides(function, statement):
        traced.follow(condition, at)
    return [one for one in traced.hers_used if one != (module, qualname)]


# ── what a module holds ─────────────────────────────────────────────────────


class _Module:
    """A module of her source, as its code has it."""

    def __init__(self, tree: ast.Module, name: str) -> None:
        self.tree, self.name = tree, name
        self.functions: dict[str, _Function] = {}
        self.classes: dict[str, ast.ClassDef] = {}
        self.imports = imports_of(tree.body, name)
        self._gather(tree.body, "")
        #: What is kept at the top of it, and whether it can change.
        self.kept: dict[str, bool] = {}
        for node in tree.body:
            for target, value in _set_by(node):
                if isinstance(target, ast.Name):
                    self.kept[target.id] = self.kept.get(target.id, False) or not _cannot_change(value)
        again = {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}
        for name in again:
            self.kept[name] = True

    def _gather(self, body: list[ast.stmt], within: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions[f"{within}{node.name}"] = node
                self._gather(node.body, f"{within}{node.name}.")
            elif isinstance(node, ast.ClassDef):
                self.classes[f"{within}{node.name}"] = node
                self._gather(node.body, f"{within}{node.name}.")
            else:
                for inner in _blocks_of(node):
                    self._gather(inner, within)


class _HerSource:
    """Her source, as far as one question reads it. It goes when the question is answered: what some of her modules parse
    to is large, and little of it is asked about again."""

    def __init__(self, root: Path | None) -> None:
        self.root = root
        self._read: dict[str, _Module | None] = {}
        #: What is known of each function read: whether it comes to the same each time for the same input.
        self.settled: dict[str, bool] = {}

    @staticmethod
    def parsed(source: str, name: str) -> _Module | None:
        try:
            return _Module(ast.parse(source), name)
        except (SyntaxError, ValueError):
            return None

    def module(self, name: str) -> _Module | None:
        """A module of hers by its name; None where it is not one or cannot be read."""
        if self.root is None or not name or not all(part.isidentifier() for part in name.split(".")):
            return None
        if name not in self._read:
            try:
                source = Path(self.root).joinpath(*name.split(".")).with_suffix(".py").read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                source = None
            self._read[name] = self.parsed(source, name) if source is not None else None
        return self._read[name]


def _blocks_of(node: ast.AST) -> Iterator[list[ast.stmt]]:
    """The blocks of statements directly in ``node``."""
    for name in ("body", "orelse", "finalbody"):
        block = getattr(node, name, None)
        if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
            yield block
    for inner in (*getattr(node, "handlers", ()), *getattr(node, "cases", ())):
        yield inner.body


def _cannot_change(value: ast.expr | None) -> bool:
    """Whether ``value`` is written out whole and is of a kind that cannot be changed once it is made."""
    if isinstance(value, ast.Constant):
        return True
    if isinstance(value, ast.Tuple):
        return all(_cannot_change(one) for one in value.elts)
    if isinstance(value, (ast.UnaryOp, ast.BinOp)):
        return all(_cannot_change(one) for one in ast.iter_child_nodes(value) if isinstance(one, ast.expr))
    if isinstance(value, ast.Attribute):
        # A constant of one of Python's own modules, as ``re.I`` is.
        return isinstance(value.value, ast.Name) and value.value.id in _SETTLED
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "frozenset":
        return all(isinstance(one, (ast.Set, ast.List, ast.Tuple)) and all(_cannot_change(each) for each in one.elts) for one in value.args)
    # A pattern, made once from what is written there.
    return (isinstance(value, ast.Call) and ast.unparse(value.func) == "re.compile"
            and all(_cannot_change(one) for one in (*value.args, *(each.value for each in value.keywords))))


def _set_by(node: ast.AST) -> Iterator[tuple[ast.expr, ast.expr | None]]:
    """What ``node`` itself sets, each with what it is set to."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            for one in target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]:
                yield one, node.value
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        yield node.target, node.value
    elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
        yield node.target, node.iter
    elif isinstance(node, ast.withitem) and node.optional_vars is not None:
        yield node.optional_vars, node.context_expr


# ── what decides that a refusal is made ─────────────────────────────────────


def _of_this_scope(node: ast.AST) -> Iterator[ast.AST]:
    """``node`` and what is in it, but nothing in a function or class it is or defines."""
    yield node
    if not isinstance(node, _SCOPES):
        for inner in ast.iter_child_nodes(node):
            yield from _of_this_scope(inner)


def _inside(function: _Function, statement: ast.stmt) -> bool:
    return any(node is statement for top in function.body for node in _of_this_scope(top))


def _chain(function: _Function, statement: ast.AST) -> list[ast.AST]:
    """What ``statement`` is in, the nearest first, up to ``function``."""
    above = {inner: node for node in ast.walk(function) for inner in ast.iter_child_nodes(node)}
    out: list[ast.AST] = []
    while statement is not function:
        statement = above[statement]
        out.append(statement)
    return out


def _condition_of(node: ast.AST) -> list[ast.AST]:
    """What settles whether what is in ``node`` is run. What was raised settles it for what handles it, so that is the
    block that raised it, as the whole ``try``."""
    if isinstance(node, (ast.If, ast.While)):
        return [node.test]
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return [node.iter]
    if isinstance(node, ast.Match):
        return [node.subject, *(case.guard for case in node.cases if case.guard is not None)]
    return []


def _what_decides(function: _Function, statement: ast.stmt) -> list[tuple[ast.AST, int, bool]]:
    """Each condition that decides ``statement`` is run, the line it is settled at, and whether it is one of the nearest:
    those it is inside and, up to the nearest ``if`` among them, those of whatever would have left before it."""
    out: list[tuple[ast.AST, int, bool]] = []
    chain, below, at, settled = _chain(function, statement), statement, statement.lineno, False
    for node in chain:
        if not settled:
            for block in _blocks_of(node):
                if any(one is below for one in block):
                    for before in block[:next(i for i, one in enumerate(block) if one is below)]:
                        out += [(*one, True) for one in _what_would_have_left(before)]
        if isinstance(node, ast.ExceptHandler):
            above = chain[chain.index(node) + 1]
            out.append((ast.Module(body=list(getattr(above, "body", [])), type_ignores=[]), at, not settled))
            settled = True
        for condition in _condition_of(node):
            out.append((condition, getattr(condition, "lineno", at), not settled))
        settled = settled or isinstance(node, (ast.If, ast.Match))
        # The case of a match has no line of its own.
        below, at = node, getattr(node, "lineno", at)
    return out


def _what_would_have_left(before: ast.stmt) -> list[tuple[ast.AST, int]]:
    """The conditions under which ``before`` would have left, so that what follows it was not run."""
    if not any(isinstance(node, _LEAVES) for node in _of_this_scope(before)):
        return []
    out: list[tuple[ast.AST, int]] = []
    for node in _of_this_scope(before):
        inside = [inner for inner in _of_this_scope(node) if isinstance(inner, _LEAVES)]
        if inside:
            out += [(condition, getattr(condition, "lineno", before.lineno)) for condition in _condition_of(node)]
            if isinstance(node, ast.Try):
                out.append((ast.Module(body=list(node.body), type_ignores=[]), node.lineno))
    return out


# ── where each value came from ──────────────────────────────────────────────


def _named(node: ast.AST) -> str:
    """The name at the start of ``node``: ``a`` for ``a.b[c].d()``, and "" where it starts with none."""
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call, ast.Starred, ast.Await)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else ""


def _keeps_answers_or_is_plain(function: _Function) -> bool:
    """Whether what decorates a function changes nothing of what it does when it is called."""
    plain = _KEEPS_ANSWERS | {"staticmethod", "classmethod", "property"}
    return all(ast.unparse(one).partition("(")[0].rpartition(".")[2] in plain for one in function.decorator_list)


def _takes(function: _Function) -> list[str]:
    arguments = function.args
    return [one.arg for one in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                                *([arguments.vararg] if arguments.vararg else []), *([arguments.kwarg] if arguments.kwarg else []))]


class _Trace:
    """Follows values back through one function."""

    def __init__(self, module: _Module, qualname: str, function: _Function, hers: _HerSource,
                 reading: frozenset[str] = frozenset()) -> None:
        self.module, self.function, self.hers, self.reading = module, function, hers, reading
        self.given: set[str] = set()
        self.used: set[str] = set()
        self.held: set[str] = set()
        #: The functions of hers that were met, each once: those called, and those handed to something that calls them.
        self.hers_used: list[tuple[str, str]] = []
        self.owner = owner = qualname.rpartition(".")[0]
        self.of_class = module.classes.get(owner)
        self.takes = _takes(function)
        static = any(isinstance(one, ast.Name) and one.id == "staticmethod" for one in function.decorator_list)
        self.itself = self.takes[0] if self.of_class is not None and self.takes and not static else ""
        self.imports = {**module.imports, **imports_of(function.body, module.name)}
        self.inner = {node.name for node in ast.walk(function) if isinstance(node, _SCOPES[:3]) and node is not function}
        self._followed: set[tuple[str, int]] = set()
        self._loops = [node for top in function.body for node in _of_this_scope(top) if isinstance(node, _LOOPS)]
        #: The names its lambdas take, each set by whatever calls them, which is followed as what it is.
        self.passed = {one.arg for node in ast.walk(function) if isinstance(node, ast.Lambda)
                       for one in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        #: What sets each name, each with the line it is set at.
        self.sets: dict[str, list[tuple[ast.AST, int]]] = defaultdict(list)
        added: list[tuple[str, ast.AST, int]] = []
        for top in function.body:
            self._note_what_is_set(top, added)
        for name, value, line in added:
            # Only what is the function's own is changed by what it is handed: a module that is called is not.
            if name in self.sets or name in self.takes:
                self.sets[name].append((value, line))

    def _note_what_is_set(self, top: ast.stmt, added: list[tuple[str, ast.AST, int]]) -> None:
        for node in _of_this_scope(top):
            line = getattr(node, "lineno", top.lineno)
            for target, value in _set_by(node):
                for name in {one.id for one in ast.walk(target) if isinstance(one, ast.Name) and isinstance(one.ctx, ast.Store)} or {_named(target)}:
                    if name and value is not None:
                        self.sets[name].append((value, getattr(value, "lineno", line)))
            if isinstance(node, ast.Try):
                for handler in node.handlers:
                    if handler.name:
                        self.sets[handler.name].append((ast.Module(body=list(node.body), type_ignores=[]), node.lineno))
            elif isinstance(node, ast.Match):
                for one in (each for case in node.cases for each in ast.walk(case.pattern)):
                    if getattr(one, "name", None):
                        self.sets[one.name].append((node.subject, node.lineno))
            elif isinstance(node, ast.Expr):
                # ``found.append(x)`` changes what ``found`` is.
                call = node.value.value if isinstance(node.value, ast.Await) else node.value
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    added += [(_named(call.func), one, node.lineno) for one in (*call.args, *(each.value for each in call.keywords))]

    def only_works_out(self, function: _Function, last: int) -> bool:
        """Whether nothing in ``function`` up to line ``last`` reaches outside it, waits, or takes anything away."""
        if isinstance(function, ast.AsyncFunctionDef) or function.decorator_list and not _keeps_answers_or_is_plain(function):
            return False
        for top in function.body:
            for node in _of_this_scope(top):
                if getattr(node, "lineno", last + 1) > last:
                    continue
                if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.Delete, ast.With, ast.AsyncWith,
                                     ast.AsyncFor, ast.Import, ast.ImportFrom)):
                    return False
                if isinstance(node, ast.Call):
                    self.follow(node, last)
        return not self.used

    def follow(self, node: ast.AST, at: int) -> None:
        """Follow what ``node``, settled at line ``at``, came from."""
        if isinstance(node, ast.Call):
            self._follow_a_call(node, at)
        elif isinstance(node, ast.Attribute):
            self._follow_a_field(node, at)
        elif isinstance(node, ast.Name):
            self._follow_a_name(node.id, at)
        elif not isinstance(node, _SCOPES[:3]):
            for inner in ast.iter_child_nodes(node):
                if not isinstance(inner, (ast.expr_context, ast.operator, ast.boolop, ast.unaryop, ast.cmpop)):
                    self.follow(inner, at)

    def _met(self, asked: ast.expr) -> None:
        """Note the function of hers that ``asked`` names, where it names one."""
        *before, last = ast.unparse(asked).split(".")
        found: tuple[_Module | None, str] = (None, "")
        if not before and last in self.module.functions and last not in self.sets and last not in self.takes:
            found = self.module, last
        elif before == [self.itself] and self.itself:
            found = self.module, f"{self.owner}.{last}"
        elif not before and last in self.imports:
            found = self.hers.module(self.imports[last][0]), self.imports[last][1]
        elif len(before) == 1 and before[0] in self.imports and before[0] not in self.sets:
            module, inside = self.imports[before[0]]
            found = self.hers.module(f"{module}.{inside}" if inside else module), last
        module_held, name = found
        if module_held is not None and name in module_held.functions and (module_held.name, name) not in self.hers_used:
            self.hers_used.append((module_held.name, name))

    def _follow_a_name(self, name: str, at: int) -> None:
        if (name, at) in self._followed:
            return
        self._followed.add((name, at))
        self._met(ast.Name(id=name, ctx=ast.Load()))
        if name == self.itself:
            return
        # What sets it after this line reaches it only round a loop that both are in.
        together = [loop for loop in self._loops if loop.lineno <= at <= (loop.end_lineno or at)]
        for value, line in self.sets.get(name, ()):
            if line <= at or any(loop.lineno <= line <= (loop.end_lineno or line) for loop in together):
                self.follow(value, line)
        if name in self.takes:
            self.given.add(name)
        elif name not in self.sets and name not in self.inner and name not in self.passed and (
                self.module.kept[name] if name in self.module.kept else not self._is_code(name)):
            self.held.add(name)

    def _is_code(self, name: str) -> bool:
        """Whether ``name`` is something that is run or looked in, and not something that is kept."""
        return (name in _BUILT_IN or name in self.imports or name in self.module.functions or name in self.module.classes
                or name in self.inner)

    def _follow_a_field(self, node: ast.Attribute, at: int) -> None:
        name = _named(node)
        if self.itself and isinstance(node.value, ast.Name) and name == self.itself:
            if not self._is_a_rule_of_the_class(node.attr):
                self.held.add(f"{name}.{node.attr}")
        elif name in self.imports and name not in self.sets and name not in self.takes:
            module, inside = self.imports[name]
            if not inside and module.partition(".")[0] not in _SETTLED and not node.attr.isupper():
                self.used.add(ast.unparse(node))
        else:
            self.follow(node.value, at)

    def _is_a_rule_of_the_class(self, field: str) -> bool:
        """Whether ``field`` is written out in the body of the class and nothing in the class sets or changes it."""
        assert self.of_class is not None
        if not any(isinstance(target, ast.Name) and target.id == field for node in self.of_class.body for target, _ in _set_by(node)):
            return False
        for node in ast.walk(self.of_class):
            for target, _value in _set_by(node):
                while isinstance(target, ast.Subscript):
                    target = target.value
                if isinstance(target, ast.Attribute) and target.attr == field:
                    return False
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == field
                    and node.func.attr in {"append", "add", "update", "pop", "clear", "remove", "extend", "setdefault", "discard", "insert"}):
                return False
        return True

    def _follow_a_call(self, call: ast.Call, at: int) -> None:
        asked, name = call.func, _named(call.func)
        self._met(asked)
        for one in (*call.args, *(each.value for each in call.keywords)):
            if isinstance(one, ast.Attribute):
                self._met(one)
            self.follow(one, at)
        here = name in self.sets or name in self.takes
        if isinstance(asked, ast.Name):
            if here:
                self._follow_a_name(name, at)
            elif not self._comes_to_the_same(name):
                self.used.add(name)
        elif isinstance(asked, ast.Attribute):
            if name and name == self.itself:
                # A method of hers, or something asked of what she holds.
                self.used.add(ast.unparse(asked))
            elif name in self.imports and not here:
                module, inside = self.imports[name]
                if inside or module.partition(".")[0] not in _SETTLED:
                    self.used.add(ast.unparse(asked))
            elif not here and (name in self.module.classes or self.module.kept.get(name)):
                self.used.add(ast.unparse(asked))
            elif not here and name in self.module.kept:
                # Asked of what cannot change, as a pattern is: it comes to the same for what it is given.
                pass
            else:
                if asked.attr not in _ASKED_OF_A_VALUE:
                    self.used.add(ast.unparse(asked))
                self.follow(asked.value, at)
        else:
            self.follow(asked, at)

    def _comes_to_the_same(self, name: str) -> bool:
        """Whether calling ``name`` comes to the same each time for the same input."""
        if name in self.inner:
            return False
        if name in self.module.functions:
            return _settled_by_its_input(self.module, name, self.hers, self.reading)
        if name in self.module.classes:
            return not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {"__init__", "__new__", "__post_init__"}
                           for node in self.module.classes[name].body)
        if name in self.imports:
            module, inside = self.imports[name]
            if module.partition(".")[0] in _SETTLED:
                return True
            other = self.hers.module(module)
            return other is not None and inside in other.functions and _settled_by_its_input(other, inside, self.hers, self.reading)
        return name in _BUILT_IN and name not in _REACHES_OUT


def _settled_by_its_input(module: _Module, name: str, hers: _HerSource, reading: frozenset[str]) -> bool:
    """Whether a function comes to the same each time for the same input: nothing in it waits, looks outside it, or reads
    or changes what is kept. One being read already, as when it calls itself, adds nothing."""
    known = f"{module.name}:{name}"
    if known in reading:
        return True
    if known not in hers.settled:
        settled = _reads_as_settled(module, name, hers, reading | {known})
        if settled and reading:
            # It was taken as settled with others still being read, and one of those may yet turn out not to be.
            return True
        hers.settled[known] = settled
    return hers.settled[known]


def _reads_as_settled(module: _Module, name: str, hers: _HerSource, reading: frozenset[str]) -> bool:
    function = module.functions[name]
    trace = _Trace(module, name, function, hers, reading)
    decorated = any(ast.unparse(one).partition("(")[0].rpartition(".")[2] not in _KEEPS_ANSWERS for one in function.decorator_list)
    if isinstance(function, ast.AsyncFunctionDef) or decorated or trace.itself:
        return False
    for top in function.body:
        for node in ast.walk(top):
            if isinstance(node, (ast.Await, ast.Yield, ast.YieldFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, *_SCOPES[:3])):
                return False
            if isinstance(node, (ast.Call, ast.Attribute)) or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                trace.follow(node, function.end_lineno or node.lineno)
                if trace.used or trace.held:
                    return False
    return True
