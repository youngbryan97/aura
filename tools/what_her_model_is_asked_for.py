#!/usr/bin/env python3
"""Every place her code asks her model for something, and what its answer is used for.

Bryan, 30 November 2026: "lets really aim to remove all the places the model is relied on like this and connect things
the way they should be. real systems engineering. not model calls." Her model reads words and gives words. What it
says may be weighed, and it decides nothing. A test held that for the one seam where her whole mind decides, and for a
few modules named in it. Her code asks her model in hundreds of other places, and nothing said what each was for.

Each ask is found in the source. Its answer is followed through the function that asked, and into the functions of
the same file that it is given to:

    chooses   its answer is tested, and what is done next depends on it
    scores    a number in its answer is used as one
    fills     its answer is read as data, so what it wrote becomes what something is given
    words     none of these: it is passed on, kept or said

What each does where asking fails is found too, from the ``try`` round it in the same function:

    silent    it goes on with something else, and says so nowhere a warning would be seen
    said      it goes on with something else, and says so: a warning or worse, or a recorded degradation
    raised    nothing here catches it, so it goes to whoever called

Testing whether there was an answer at all is not a choice of its own (``if not text``, ``is None``, ``isinstance``).
Where a form is asked for, its fields say the same before anything is done with them: a yes or no and one of a set
choose, a number scores, and anything else fills.

What this cannot see, it does not say:

- an answer is not followed into another file, or into a function whose name two in its file share. So ``words``
  means that nothing was seen in what was followed. Until 1 December 2026 it was not followed out of the function that
  asked, and a yes or no was missed where it had a name before it was returned: her model's word on whether a step came
  out, and the whole of a plan it wrote, were down as words. Until 7 December 2026 it was not followed back to what
  called the function that asked, and a helper that returned her model's words hid what its callers did with them: a
  surprise her model rated, and the beliefs it wrote out of a tool's result, were down as words;
- an empty answer is no failure to ask, and what is done with one is not found. Nor is whether any ask was made, or
  fell back, while she ran. ``--ran`` sets the map beside her record of that (core/runtime/who_asks_her_model.py);
- a use is not by itself a fault. Reading words into a form that exact checks then judge is what her model is for. Each
  is looked at by a person, and REVIEWED says which are that, with the test that holds it;
- ``reached`` follows imports, those inside functions too, from where her runtime starts, and every skill, since those
  are found by name. A module that is reached may still never be run, and one loaded some other way is missed.

    python tools/what_her_model_is_asked_for.py             # the counts, and what decides in what is reached
    python tools/what_her_model_is_asked_for.py --json      # every ask
    python tools/what_her_model_is_asked_for.py --json --root DIR   # the same, of another checkout
    python tools/what_her_model_is_asked_for.py --ran       # what decides, beside what came of it as she ran
    python tools/what_her_model_is_asked_for.py --check     # fails on an ask that decides and is not in the baseline
    python tools/what_her_model_is_asked_for.py --baseline  # rewrites the baseline, which only gets shorter
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE = PROJECT_ROOT / "config" / "her_model_decides_baseline.json"
ROOTS = ("core", "interface", "skills", "llm", "executors")
#: Where her runtime starts, and what it finds by name.
STARTS = ("aura_main.py", "interface/server.py")
FOUND_BY_NAME = ("core/skills/", "skills/")

#: Functions that ask her model, by where each is defined.
ASKING = {
    "core.rebuilding.her_model": {"ask_her_model"},
    "core.understanding.her_model_between_turns": {"ask", "write"},
    "core.brain.her_unprompted_turn": {"her_turn_on", "her_turn_at_the_desk", "on_her_cortex"},
    "core.cognition.what_things_are": {"asked_patiently"},
}
#: Methods that ask her model, on something that is one of the names it goes by.
METHODS = {"think", "generate", "generate_with_metadata", "generate_text", "generate_json", "generate_response",
           "generate_structured", "generate_stream", "infer"}
HELD_AS = ("brain", "router", "llm", "cortex", "cognitive_engine", "inference_gate", "cognition", "language_model",
           "advisor", "monologue", "mlx_client")
HELD_AS_EXACTLY = {"gate", "engine", "model"}
#: Modules that are her model's own ways in: they carry what is asked and what is answered, and ask nothing themselves.
ITS_OWN = ("core/brain/llm/", "core/brain/llm_health_router", "core/brain/inference_gate", "core/rebuilding/her_model.py",
           "core/understanding/her_model_between_turns.py", "core/brain/her_unprompted_turn.py")

CHOOSES, SCORES, FILLS, WORDS = "chooses", "scores", "fills", "words"
DECIDES = (CHOOSES, SCORES, FILLS)

#: Asks a person has looked at, by file and function, that decide nothing though something of the answer is read. Each
#: says why, and names the test that holds it. One that is no longer found fails the check.
REVIEWED: dict[str, tuple[str, str]] = {
    "core/orchestrator/mixins/autonomy.py:AutonomyMixin._express_agency_reading": (
        "Agency selects the observation and exchange before generation. The wording can only reach the expression "
        "gate. Native checks can withhold it, and only the delivery disposition settles the selected reading.",
        "tests/test_agency_execution_bridge.py",
    ),
    "core/cognition/asking_her_sources.py:consulted": (
        "The model supplies candidate prose. The source comparison decides its evidence status.",
        "tests/test_her_model_is_asked_last_as_a_consultant.py",
    ),
    "core/phases/kept_procedures_in_a_turn.py:_restated_as": (
        "The model writes the request in a kept kind's form. Her own check (kinds_by_meaning.restates) decides whether "
        "that writing is the problem asked, and the kind's kept procedure computes the answer.",
        "tests/test_kinds_by_meaning.py",
    ),
    "core/search/research_pipeline.py:ResearchSearchPipeline._reason": (
        "The model words an account of the fetched passages, and only its answer field is read. The facts, the "
        "confidence and the citations are the pipeline's own, from the passages ranked before it is asked; the tests of "
        "the result that follow are tests of those.",
        "tests/test_web_search_research_pipeline.py",
    ),
    "core/learning/selfplay_flywheel.py:SelfPlayFlywheel._run_burst": (
        "The model attempts practice problems. grade_response compares the answer it gives with the answer each task "
        "computed itself, and that decides what counts as right and which attempts become pairs.",
        "tests/test_selfplay_flywheel.py",
    ),
    "core/skills/watching_along.py:her_turn": (
        "The model words her turn while she watches. What is tested after is her own reading of those words: a sentence "
        "that tells of her in the third person, one that puts words in the person's mouth, or her working out of what "
        "she was given, each taken out or the turn not said.",
        "tests/test_she_is_not_told_of_in_the_third_person.py",
    ),
    "core/orchestrator/mixins/autonomy.py:AutonomyMixin._express_agency_reading": (
        "The model words a reading her agency had already chosen to express. What is read after is whether her Will, the "
        "constitutional check, her bus and the executive let the message out, each by its own verdict.",
        "tests/test_agency_execution_bridge.py",
    ),
}

_NUMBERS = {"float", "int", "Decimal"}
_READ_AS_DATA = {"loads", "model_validate_json", "model_validate", "parse_raw", "parse_obj", "literal_eval", "safe_load",
                 "fromstring", "as_answered", "json_repair", "repair_json"}
_MATCHES = {"search", "match", "fullmatch", "findall", "finditer", "startswith", "endswith"}
#: Asking these of an answer says only whether there was one.
_WHETHER_THERE_IS_ONE = {"isinstance", "hasattr", "callable", "bool", "len", "isawaitable", "iscoroutine"}
_AVAILABILITY = {"ok", "success", "error", "status", "endpoint", "deferred", "retryable", "timed_out", "failed"}


@dataclass(frozen=True)
class Ask:
    """One place her model is asked, and what its answer is used for there."""

    file: str
    function: str
    line: int
    way: str
    uses: tuple[str, ...]
    when_it_fails: str = "raised"
    reached: bool = False
    seen: tuple[str, ...] = field(default=(), compare=False)

    @property
    def key(self) -> str:
        return f"{self.file}:{self.function}"

    @property
    def decides(self) -> bool:
        return any(use in DECIDES for use in self.uses) and self.key not in REVIEWED


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _name(node.func)
    return ""


def _is_her_model(held: str) -> bool:
    low = held.lower().lstrip("_")
    return low in HELD_AS_EXACTLY or any(part in low for part in HELD_AS)


def _bound_to_an_ask(tree: ast.AST) -> dict[str, str]:
    """The names in a module that are one of the functions that ask her model, and what each is."""
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ASKING and not node.level:
            for one in node.names:
                if one.name in ASKING[node.module]:
                    bound[one.asname or one.name] = one.name
    return bound


def _way(call: ast.Call, bound: dict[str, str]) -> str:
    """Which way in to her model a call is, or "" where it is none."""
    func = call.func
    if isinstance(func, ast.Name):
        return bound.get(func.id, "")
    if isinstance(func, ast.Attribute):
        if func.attr in METHODS and _is_her_model(_name(func.value)):
            return f"{_name(func.value)}.{func.attr}"
        # One imported as its module: her_model.ask_her_model(...).
        module = _name(func.value)
        if any(path.rsplit(".", 1)[1] == module and func.attr in asks for path, asks in ASKING.items()):
            return func.attr
    return ""


def _fields_choose(schema: ast.AST, forms: dict[str, ast.ClassDef]) -> set[str]:
    """What the fields of a form say its answer is used for, where the form is defined in the module that asks."""
    form = forms.get(_name(schema))
    found: set[str] = set()
    if form is None:
        return found
    for item in form.body:
        if not isinstance(item, ast.AnnAssign):
            continue
        names = {_name(one) for one in ast.walk(item.annotation) if isinstance(one, (ast.Name, ast.Attribute))}
        if names & {"bool", "Literal"}:
            found.add(CHOOSES)
        elif names & _NUMBERS:
            found.add(SCORES)
        else:
            found.add(FILLS)
    # A form with only text in it, and one field of it, is a way to be given words.
    texts = [item for item in form.body if isinstance(item, ast.AnnAssign)]
    if found == {FILLS} and len(texts) == 1 and _name(texts[0].annotation) == "str":
        return set()
    return found


def _says_so(handler: ast.ExceptHandler) -> bool:
    """Whether what catches a failure says it where a warning would be seen."""
    for node in ast.walk(handler):
        if isinstance(node, ast.Call):
            called = _name(node.func)
            if called in {"warning", "error", "critical", "exception", "warn"} or (
                    called.startswith(("record_", "_record_")) and "degrad" in called) or called == "_degrade":
                return True
    return False


def _when_it_fails(call: ast.Call, scope: ast.AST) -> str:
    """What the function that asks does where asking fails, by the innermost ``try`` round the ask that goes on."""
    found = "raised"
    for node in ast.walk(scope):
        if not isinstance(node, ast.Try) or not any(one is call for part in node.body for one in ast.walk(part)):
            continue
        going_on = [handler for handler in node.handlers
                    if not any(isinstance(one, ast.Raise) for part in handler.body for one in ast.walk(part))]
        if going_on:
            # Walked from the outside in, so the last found is the innermost.
            found = "said" if all(_says_so(handler) for handler in going_on) else "silent"
    return found


def _functions_of(tree: ast.AST) -> dict[str, ast.AST]:
    """The functions of a file by name, without any whose name is another's too: which of those is called is not known."""
    named: dict[str, list[ast.AST]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            named.setdefault(node.name, []).append(node)
    return {name: those[0] for name, those in named.items() if len(those) == 1}


def _dotted(node: ast.AST) -> str:
    """``self.kept`` for ``self.kept``; "" for anything that is not a name or a chain of attributes on one."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def _holders(target: ast.AST) -> set[str]:
    """What holds a value once it is put into a target: a name, an attribute by its whole path (``self.kept``, not
    ``self``), or the container a subscript puts it in (``kept`` of ``kept[key]``, not ``key``)."""
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_holders(one) for one in target.elts)) if target.elts else set()
    if isinstance(target, ast.Starred):
        return _holders(target.value)
    if isinstance(target, ast.Subscript):
        return _holders(target.value)
    held = _dotted(target)
    return {held} if held else set()


class _Followed(ast.NodeVisitor):
    """Where one answer goes in the function that asked for it, and in those of its file that it is given to.

    ``given`` are the names it comes in by, in a function it was given to, and ``been`` those it was given to before."""

    def __init__(self, call: ast.Call | None, scope: ast.AST, functions: dict[str, ast.AST] | None = None,
                 given: frozenset[str] = frozenset(), been: frozenset[tuple[str, frozenset[str]]] = frozenset()) -> None:
        self.call = call
        self.functions = functions or {}
        self.been = been
        self.held: set[str] = set(given)
        #: Those that are a yes or no read out of it.
        self.verdicts: set[str] = set()
        #: Whether any of it is returned, so that what called this has it too.
        self.returned = False
        self.uses: set[str] = set()
        self.seen: set[str] = set()
        # An answer is held by a name, and then by whatever is made from that name, until nothing more is.
        while True:
            before = len(self.held)
            for node in ast.walk(scope):
                targets, value = self._bound(node)
                if value is not None and self._carries(value):
                    for target in targets:
                        self.held |= _holders(target)
            if len(self.held) == before:
                break
        for node in ast.walk(scope):
            targets, value = self._bound(node)
            if value is not None and self._returns_a_verdict(value):
                self.verdicts |= {held for target in targets for held in _holders(target)}
        for node in ast.walk(scope):
            self._look(node)

    @staticmethod
    def _bound(node: ast.AST) -> tuple[list[ast.AST], ast.AST | None]:
        if isinstance(node, ast.Assign):
            return list(node.targets), node.value
        if isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            return [node.target], node.value
        if isinstance(node, ast.AugAssign):
            return [node.target], node.value
        if isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            return [node.target], node.iter
        return [], None

    def _carries(self, node: ast.AST) -> bool:
        """Whether a value has any of the answer in it. What is asked of her model next is another answer."""
        if node is self.call:
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return False
        if isinstance(node, ast.Lambda):
            return False
        if isinstance(node, ast.Name):
            return node.id in self.held
        if isinstance(node, ast.Attribute) and _dotted(node) in self.held:
            return True
        if isinstance(node, ast.Call) and _name(node.func) in _WHETHER_THERE_IS_ONE:
            return False
        return any(self._carries(one) for one in ast.iter_child_nodes(node))

    def _only_whether_there_is_one(self, node: ast.AST) -> bool:
        """Whether a test of the answer asks no more than whether it came."""
        if isinstance(node, ast.BoolOp):
            return all(self._only_whether_there_is_one(one) for one in node.values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self._only_whether_there_is_one(node.operand)
        if not self._carries(node):
            return True
        if isinstance(node, (ast.Name, ast.NamedExpr, ast.Await)):
            return True
        if isinstance(node, ast.Attribute):
            return node.attr in _AVAILABILITY | {"content", "text", "response", "answer"}
        if isinstance(node, ast.Subscript):
            return isinstance(node.slice, ast.Constant) and node.slice.value in _AVAILABILITY
        if isinstance(node, ast.Call):
            called = _name(node.func)
            if called in _WHETHER_THERE_IS_ONE | {"strip", "str", "getattr"}:
                return True
            return (called == "get" and bool(node.args) and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value in _AVAILABILITY | {"text", "content", "response"})
        if isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            nothing = [one for one in sides if isinstance(one, ast.Constant) and one.value in (None, "", True, False)]
            return bool(nothing) and all(self._only_whether_there_is_one(one) for one in sides
                                         if not isinstance(one, ast.Constant))
        return False

    def _found(self, use: str, node: ast.AST) -> None:
        self.uses.add(use)
        self.seen.add(f"{use} at {getattr(node, 'lineno', 0)}")

    def _look(self, node: ast.AST) -> None:
        tests: list[ast.AST] = []
        if isinstance(node, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            tests = [node.test]
        elif isinstance(node, ast.comprehension):
            tests = list(node.ifs)
        elif isinstance(node, ast.Match) and self._carries(node.subject):
            for case in node.cases:
                pattern = case.pattern
                catches_all = isinstance(pattern, ast.MatchAs) and pattern.pattern is None
                checks_absence = isinstance(pattern, ast.MatchSingleton) and pattern.value is None
                if not (catches_all or checks_absence):
                    self._found(CHOOSES, node.subject)
                if case.guard is not None:
                    tests.append(case.guard)
        for test in tests:
            if self._carries(test) and not self._only_whether_there_is_one(test):
                self._found(CHOOSES, test)
        if isinstance(node, ast.Return) and node.value is not None and self._carries(node.value):
            self.returned = True
        if isinstance(node, ast.Return) and node.value is not None and (
                self._returns_a_verdict(node.value)
                or any(_dotted(one) in self.verdicts for one in ast.walk(node.value) if isinstance(one, (ast.Name, ast.Attribute)))):
            self._found(CHOOSES, node)
        if not isinstance(node, ast.Call) or node is self.call:
            return
        called = _name(node.func)
        self._follow_into(called, node)
        given = [*node.args, *(one.value for one in node.keywords)]
        if called in _NUMBERS and any(self._carries(one) for one in given):
            self._found(SCORES, node)
        elif called in _READ_AS_DATA and any(self._carries(one) for one in given):
            self._found(FILLS, node)
        elif called in {"findall", "finditer"} and any(self._carries(one) for one in given):
            self._found(FILLS, node)

    def _follow_into(self, called: str, node: ast.Call) -> None:
        """What is done with the answer in a function of this file that it is given to."""
        to = self.functions.get(called)
        # One of hers, or one of the file's own: ``other.read`` is somebody else's, whatever it is called.
        its_own = isinstance(node.func, ast.Name) or (
            isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in {"self", "cls"})
        if to is None or not its_own:
            return
        takes = [one.arg for one in (*to.args.posonlyargs, *to.args.args)]
        if takes[:1] in (["self"], ["cls"]) and isinstance(node.func, ast.Attribute):
            takes = takes[1:]
        given = {name for name, value in zip(takes, node.args, strict=False) if self._carries(value)}
        given |= {one.arg for one in node.keywords if one.arg and self._carries(one.value)}
        this = (called, frozenset(given))
        if not given or this in self.been:
            return
        there = _Followed(None, to, self.functions, frozenset(given), self.been | {this})
        self.uses |= there.uses
        self.seen |= {f"{use} in {called}" if " in " not in use else use for use in there.seen}

    def _returns_a_verdict(self, node: ast.AST) -> bool:
        """Whether what is returned is a yes or no read out of the answer."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self._returns_a_verdict(node.operand)
        if isinstance(node, ast.BoolOp):
            return any(self._returns_a_verdict(one) for one in node.values)
        if isinstance(node, ast.Compare):
            return self._carries(node) and not self._only_whether_there_is_one(node)
        return isinstance(node, ast.Call) and _name(node.func) in _MATCHES - {"findall", "finditer"} and self._carries(node)


def _scopes(tree: ast.Module) -> Iterable[tuple[str, ast.AST]]:
    """Each function, and the module outside them, by its name within its module."""

    def inside(node: ast.AST, prefix: str) -> Iterable[tuple[str, ast.AST]]:
        for one in ast.iter_child_nodes(node):
            if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield f"{prefix}{one.name}", one
                yield from inside(one, f"{prefix}{one.name}.")
            elif isinstance(one, ast.ClassDef):
                yield from inside(one, f"{prefix}{one.name}.")
            else:
                yield from inside(one, prefix)

    yield from inside(tree, "")


def _own_calls(scope: ast.AST) -> Iterable[ast.Call]:
    """The calls made in a function itself, and not in one defined inside it."""
    for one in ast.iter_child_nodes(scope):
        if isinstance(one, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(one, ast.Call):
            yield one
        yield from _own_calls(one)


class _Returned:
    """What is done with an answer in the functions of its file that called the one that returned it, and in those that
    called them where they return it too. Which is called is known only where one function of the file has its name, and
    only for a call of its own: a plain name, or one on ``self`` or ``cls``."""

    def __init__(self, tree: ast.AST, functions: dict[str, ast.AST]) -> None:
        self.functions = functions
        self.callers = [(name, scope, call) for name, scope in _scopes(tree) for call in _own_calls(scope)]
        self.been: set[int] = set()
        self.uses: set[str] = set()
        self.seen: set[str] = set()

    def to(self, scope: ast.AST) -> None:
        called = getattr(scope, "name", "")
        if self.functions.get(called) is not scope or id(scope) in self.been:
            return
        self.been.add(id(scope))
        for name, caller, call in self.callers:
            its_own = isinstance(call.func, ast.Name) or (
                isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id in {"self", "cls"})
            if _name(call.func) != called or not its_own:
                continue
            there = _Followed(call, caller, self.functions)
            self.uses |= there.uses
            self.seen |= {f"{use} in {name}, which called {called}" if " in " not in use else use for use in there.seen}
            if there.returned:
                self.to(caller)


def asks_in(source: str, file: str) -> list[Ask]:
    """Every ask of her model in a module's source."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    bound = _bound_to_an_ask(tree)
    forms = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    functions = _functions_of(tree)
    found: list[Ask] = []
    for name, scope in _scopes(tree):
        for call in _own_calls(scope):
            way = _way(call, bound)
            given = list(call.args)
            if way == "asked_patiently":
                # It is given what asks, what is asked, and the form.
                given = given[1:]
            if not way:
                continue
            followed = _Followed(call, scope, functions)
            back = _Returned(tree, functions)
            if followed.returned:
                back.to(scope)
            uses = set(followed.uses) | back.uses
            for one in [*given[1:2], *(k.value for k in call.keywords if k.arg in {"schema", "shape", "response_model"})]:
                uses |= _fields_choose(one, forms)
            found.append(Ask(file=file, function=name, line=call.lineno, way=way,
                             uses=tuple(sorted(uses)) or (WORDS,), when_it_fails=_when_it_fails(call, scope),
                             seen=tuple(sorted(followed.seen | back.seen))))
    return found


def _module_of(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def reached_from(sources: dict[Path, ast.AST], root: Path) -> set[Path]:
    """The modules her runtime's starts and her skills reach by imports, wherever in a module those are."""
    by_name = {_module_of(path, root): path for path in sources}
    todo = [path for path in sources
            if path.relative_to(root).as_posix() in STARTS
            or path.relative_to(root).as_posix().startswith(FOUND_BY_NAME)]
    reached: set[Path] = set(todo)
    while todo:
        path = todo.pop()
        here = _module_of(path, root).split(".")
        package = here if path.name == "__init__.py" else here[:-1]
        wanted: set[str] = set()
        for node in ast.walk(sources[path]):
            if isinstance(node, ast.Import):
                wanted |= {one.name for one in node.names}
            elif isinstance(node, ast.ImportFrom):
                base = package[: len(package) - (node.level - 1)] if node.level else []
                module = ".".join([*base, *(node.module.split(".") if node.module else [])])
                wanted |= {module, *(f"{module}.{one.name}" for one in node.names)}
            # A module named in a string is one that is imported by its name.
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in by_name:
                wanted.add(node.value)
        for name in wanted:
            parts = name.split(".")
            for end in range(1, len(parts) + 1):
                found = by_name.get(".".join(parts[:end]))
                if found is not None and found not in reached:
                    reached.add(found)
                    todo.append(found)
    return reached


def census(root: Path = PROJECT_ROOT) -> list[Ask]:
    """Every ask of her model in her code, and whether her runtime reaches it."""
    sources: dict[Path, ast.AST] = {}
    texts: dict[Path, str] = {}
    paths = [path for name in ROOTS for path in sorted((root / name).rglob("*.py"))]
    for path in [*(root / name for name in STARTS if (root / name).is_file()), *paths]:
        try:
            texts[path] = path.read_text(encoding="utf-8")
            sources[path] = ast.parse(texts[path])
        # not a failure: the syntax sweep is what says a module does not parse.
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
    reached = reached_from(sources, root)
    found: list[Ask] = []
    for path, text in texts.items():
        file = path.relative_to(root).as_posix()
        if file.startswith(ITS_OWN):
            continue
        found += [Ask(**{**asdict(one), "uses": one.uses, "seen": one.seen, "reached": path in reached})
                  for one in asks_in(text, file)]
    return sorted(found, key=lambda one: (one.file, one.line))


def deciding(asks: Iterable[Ask]) -> dict[str, int]:
    """How many asks that decide there are, by file and function."""
    return dict(sorted(Counter(one.key for one in asks if one.decides).items()))


def baseline() -> dict[str, int]:
    if not BASELINE.is_file():
        return {}
    kept = json.loads(BASELINE.read_text(encoding="utf-8")).get("decides", {})
    return {str(key): int(count) for key, count in kept.items()}


def what_is_wrong(asks: list[Ask], kept: dict[str, int]) -> list[str]:
    """Asks that decide and are not in the baseline, and reviewed ones that are not there any more."""
    now = deciding(asks)
    there = {one.key for one in asks}
    return [*(f"{key}: {count} ask(s) of her model decide something there, and {kept.get(key, 0)} did"
              for key, count in now.items() if count > kept.get(key, 0)),
            *(f"{key} is reviewed, and her model is not asked there any more" for key in REVIEWED if key not in there)]


def as_she_ran(asks: Iterable[Ask], counts: dict[str, dict[str, int]]) -> dict[str, list[str]]:
    """Each function that decides something by her model, by what came of asking there as she ran: it was answered, it
    was asked and never answered, it was only cut off, or it was not asked while this was kept."""
    from core.runtime.who_asks_her_model import ANSWERED, only_fell_back

    out: dict[str, list[str]] = {"answered": [], "only fell back": [], "only cut off": [], "not asked": []}
    for key in sorted({one.key for one in asks if one.decides and one.reached}):
        came = counts.get(key)
        if came is None:
            out["not asked"].append(key)
        elif came.get(ANSWERED):
            out["answered"].append(key)
        else:
            out["only fell back" if only_fell_back(came) else "only cut off"].append(key)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--json", action="store_true", help="every ask, as JSON")
    how.add_argument("--check", action="store_true", help="fail on an ask that decides and is not in the baseline")
    how.add_argument("--baseline", action="store_true", help="rewrite the baseline, which only gets shorter")
    how.add_argument("--ran", action="store_true", help="what decides, beside what came of it as she ran")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="another checkout to look in")
    args = parser.parse_args(argv)
    if args.ran:
        sys.path.insert(0, str(PROJECT_ROOT))
        from core.runtime.who_asks_her_model import so_far

        counts = so_far()
        if not counts:
            print("Nothing has been kept of where her model was asked. That says nothing of what was live.")
            return 0
        for how_it_went, places in as_she_ran(census(), counts).items():
            print(f"{how_it_went}: {len(places)}")
            for key in places:
                print(f"  {key} {counts.get(key, '')}")
        return 0
    if args.root != PROJECT_ROOT and (args.check or args.baseline):
        parser.error("the baseline is this checkout's")
    asks = census(args.root.resolve())
    if args.json:
        print(json.dumps([{**asdict(one), "decides": one.decides} for one in asks], indent=1))
        return 0
    kept, now = baseline(), deciding(asks)
    wrong = what_is_wrong(asks, kept)
    if args.baseline:
        if kept and wrong:
            print("\n".join(["the baseline only gets shorter:", *wrong]), file=sys.stderr)
            return 1
        BASELINE.write_text(json.dumps({
            "description": "Where an ask of her model decides something, by file and function, and how many do. Only "
                           "gets shorter (tools/what_her_model_is_asked_for.py).",
            "decides": now}, indent=1) + "\n", encoding="utf-8")
        print(f"baseline written: {sum(now.values())} ask(s) that decide, in {len(now)} function(s)")
        return 0
    if args.check:
        for one in wrong:
            print(one, file=sys.stderr)
        fewer = sum(kept.values()) - sum(now.values())
        print(f"{sum(now.values())} ask(s) of her model decide something" + (f", {fewer} fewer than in the baseline" if fewer > 0 else ""))
        return 1 if wrong else 0
    live = [one for one in asks if one.reached]
    print(f"{len(asks)} asks of her model in {len({one.file for one in asks})} modules; {len(live)} are in modules her runtime reaches")
    for use in (*DECIDES, WORDS):
        print(f"  {use:8} {sum(use in one.uses for one in asks):4}, reached {sum(use in one.uses for one in live):4}")
    print(f"decide something: {sum(one.decides for one in asks)}, reached {sum(one.decides for one in live)}")
    for how_it_goes in ("silent", "said", "raised"):
        print(f"  where asking fails, {how_it_goes:6} {sum(one.when_it_fails == how_it_goes for one in asks if one.decides):4}, "
              f"reached {sum(one.when_it_fails == how_it_goes for one in live if one.decides)}")
    for one in live:
        if one.decides:
            print(f"  {one.file}:{one.line} {one.function} ({one.way}): {', '.join(one.uses)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
