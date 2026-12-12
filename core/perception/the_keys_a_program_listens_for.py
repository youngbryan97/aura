"""The keys a program's key handlers listen for, and what each does, read from its statements as parsed.

A key handler is a function a program gives the page to call when a key goes down, comes up or is pressed: the
DOM's keydown, keyup and keypress events (W3C UI Events). It is given to the page by any call that names one of
those events and passes a function, or set as an element's onkeydown, onkeyup or onkeypress, written as JSX's
onKeyDown as well. The key it is given is the event's key, code, keyCode, which or charCode, and whatever the
handler makes of it: a variable it is kept in, the value a table it is looked up in holds for it. Where the handler
tests it (an if, a switch, a comparison, a table's having it, a list's including it), the statements that run for
a key are what that key does: the first thing they call as a statement, as the program names it, with the values
it passes; or, where they call nothing, what they set. A call whose value is used (an index looked up, a list
filtered, an element found) works something out on the way, and is not what the key does. A call on the event itself (its preventDefault) is the page's business,
not the key's. A function the handler hands the event or the key to is read in turn, a few calls deep; where it
returns the key (named another way, as "Space" for " "), what it returns is the key. A function a table holds for a
key is read as that key's. A key's name tested by its beginning or end ("Arrow") is each key so named.

So 2048's handler, which looks the key's code up in a table of the four ways it moves and emits "move" with what the
table holds, reads as its twelve keys and the move each makes: up, K and W emit move 0.

Nothing is run. A key is named as the hands press it (core/perception/reading_a_program.key_named); a code by the
keyboard's codes. What cannot be followed is left unread: a handler named by a string built at run time, a table
not written as a literal, a function another script defines.

How a handler tests its key, and the values it tests it with, are read by core/perception/how_a_program_tests_a_key.py.
"""
from __future__ import annotations

import functools
import logging
import re
from collections.abc import Iterable, Iterator
from typing import Any

from core.perception.how_a_program_tests_a_key import (
    _EVERY,
    _NONE,
    _UNDEFINED,
    _UNKNOWN,
    _a_key,
    _arguments,
    _Event,
    _Key,
    _Keys,
    _keys_named_by,
    _List,
    _Looked,
    _Table,
    _Test,
    _Tests,
)

logger = logging.getLogger("Aura.TheKeysAProgramListensFor")

__all__ = ["keys_listened_for"]

#: The DOM's key events (UI Events, section 3.7).
_KEY_EVENTS = frozenset({"keydown", "keyup", "keypress"})
#: String methods that leave a key the same key, as the hands press it (ECMAScript String.prototype).
_THE_SAME_KEY = frozenset({"toLowerCase", "toUpperCase", "toLocaleLowerCase", "toLocaleUpperCase", "trim"})
#: Function.prototype's ways of calling a function, which call the function they are taken from.
_CALLING_IT = frozenset({"call", "apply", "bind"})
#: How many calls deep a handler is followed into the functions it hands the key to.
_DEEPEST = 4
#: Statements that end a block (ECMAScript): what follows them runs only for the keys that did not reach them.
_ENDS = frozenset({"return_statement", "throw_statement", "break_statement", "continue_statement"})


def _words(name: str) -> str:
    """A name a program gives, in words: "volumeSwitch" and "volume_switch" are "volume switch"."""
    return " ".join(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ").replace("$", " ").lower().split())


class _Reader(_Tests):
    """Reads one script (see the module's docstring)."""

    def __init__(self, source: bytes) -> None:
        super().__init__(source)
        self.tree = _parser().parse(source)
        self._named: dict[str, tuple[list[Any], list[Any]]] | None = None
        self.depth = 0
        self._returned: list[Any] = []

    # -- what is written where ---------------------------------------------------------------------------------------

    def _declared(self, name: str) -> tuple[list[Any], list[Any]]:
        """The functions and the object literals the script gives ``name``: as a function or method it declares, a
        variable it sets, a property it sets or writes in a literal. Every declaration is gathered at once, by a query
        tree-sitter matches over the whole tree."""
        if self._named is None:
            named: dict[str, tuple[list[Any], list[Any]]] = {}
            for _pattern, caught in _declarations().matches(self.tree.root_node):
                names, values = caught.get("name") or [], caught.get("value") or []
                if not names or not values:
                    continue
                said = self.text(names[0]).strip("'\"`")
                value = values[0]
                kept = named.setdefault(said, ([], []))
                if value.type in _FUNCTIONS:
                    kept[0].append(value)
                elif value.type == "object":
                    kept[1].append(value)
            self._named = named
        return self._named.get(name, ([], []))

    def function_named(self, name: str) -> Any:
        """The one function the script gives this name; None where it gives none, or more than one."""
        named = self._declared(name)[0] if name else []
        return named[0] if len(named) == 1 else None

    def table_named(self, name: str) -> Any:
        named = self._declared(name)[1] if name else []
        return named[0] if len(named) == 1 else None

    # -- where the handlers are --------------------------------------------------------------------------------------

    def handlers(self) -> Iterator[Any]:
        """Each function given to the page for a key event, found where the event is named: the string a call
        names it by, the onkeydown property a function is set as, the JSX attribute that gives one."""
        lowered = self.source.lower()
        seen: set[int] = set()
        named = sorted((m.start(), m.end()) for m in re.finditer("|".join(sorted(_KEY_EVENTS)).encode(), lowered))
        # In the order they are written, as the page meets them.
        for at, end in named:
            node = self.tree.root_node.descendant_for_byte_range(at, end)
            for _ in range(4):
                if node is None:
                    break
                function = self._given_for_a_key_event(node)
                if function is not None:
                    if function.start_byte not in seen:
                        seen.add(function.start_byte)
                        yield function
                    break
                node = node.parent

    def _given_for_a_key_event(self, node: Any) -> Any:
        if node.type == "call_expression":
            args = _arguments(node)
            if args and _event_named(self.string(args[0])):
                return next((f for f in (self.the_function(a) for a in args[1:]) if f is not None), None)
        elif node.type == "assignment_expression":
            left = node.child_by_field_name("left")
            if left is not None and left.type == "member_expression" and \
                    _on_event(self.text(left.child_by_field_name("property"))):
                return self.the_function(node.child_by_field_name("right"))
        elif node.type == "jsx_attribute":
            named = next((c for c in node.children if c.type == "property_identifier"), None)
            given = next((c for c in node.children if c.type == "jsx_expression"), None)
            if named is not None and given is not None and _on_event(self.text(named)):
                return self.the_function(next((c for c in given.children if c.is_named), None))
        return None


    def the_function(self, node: Any) -> Any:
        """The function an expression gives: written there, named, a method, or bound from one."""
        if node is None:
            return None
        if node.type in _FUNCTIONS:
            return node
        if node.type == "identifier":
            return self.function_named(self.text(node))
        if node.type == "member_expression":
            return self.function_named(self.text(node.child_by_field_name("property")))
        if node.type == "call_expression":
            callee = node.child_by_field_name("function")
            if callee is not None and callee.type == "member_expression" and \
                    self.text(callee.child_by_field_name("property")) in _CALLING_IT:
                return self.the_function(callee.child_by_field_name("object"))
        if node.type == "parenthesized_expression":
            return self.the_function(next((c for c in node.children if c.is_named), None))
        return None

    # -- reading a handler -------------------------------------------------------------------------------------------

    def read_handler(self, function: Any) -> None:
        params = _parameters(function)
        scope: dict[str, Any] = {}
        if params:
            first = params[0]
            if first.type == "identifier":
                scope[self.text(first)] = _Event()
            elif first.type == "object_pattern":
                self._destructure(first, _Event(), scope)
        self.run(function, scope, _EVERY)

    def run(self, function: Any, scope: dict[str, Any], keys: _Keys) -> Any:
        """Read a function for ``keys``; what it returns, where every return gives the key."""
        if self.depth >= _DEEPEST:
            return _UNKNOWN
        self.depth += 1
        returned, self._returned = self._returned, []
        try:
            body = function.child_by_field_name("body")
            if body is None:
                return _UNKNOWN
            if body.type == "statement_block":
                self.block(body, dict(scope), keys)
            else:
                self._returned.append(self.expression(body, dict(scope), keys, doing=True))
            given = self._returned
            return given[0] if given and all(isinstance(g, _Key) for g in given) else _UNKNOWN
        finally:
            self.depth -= 1
            self._returned = returned

    def _destructure(self, pattern: Any, value: Any, scope: dict[str, Any]) -> None:
        for part in pattern.named_children:
            if part.type == "shorthand_property_identifier_pattern":
                name = self.text(part)
                scope[name] = self.member(value, name)
            elif part.type == "pair_pattern":
                key, bound = part.child_by_field_name("key"), part.child_by_field_name("value")
                if bound is not None and bound.type == "identifier":
                    scope[self.text(bound)] = self.member(value, self.text(key))

    def block(self, node: Any, scope: dict[str, Any], keys: _Keys) -> _Keys:
        """Read a block's statements for ``keys``; the keys that come through it to what follows."""
        for statement in node.named_children:
            if keys.only is not None and not keys.only:
                break
            keys = self.statement(statement, scope, keys)
        return keys

    def statement(self, node: Any, scope: dict[str, Any], keys: _Keys) -> _Keys:
        kind = node.type
        if kind == "statement_block":
            return self.block(node, scope, keys)
        if kind in ("lexical_declaration", "variable_declaration"):
            for declarator in node.named_children:
                if declarator.type != "variable_declarator":
                    continue
                name, value = declarator.child_by_field_name("name"), declarator.child_by_field_name("value")
                if value is None or name is None:
                    continue
                held = self.expression(value, scope, keys)
                if name.type == "identifier":
                    scope[self.text(name)] = held
                elif name.type == "object_pattern":
                    self._destructure(name, held, scope)
            return keys
        if kind == "expression_statement":
            inside = next((c for c in node.named_children), None)
            if inside is not None:
                self.expression(inside, scope, keys, doing=True)
            return keys
        if kind == "if_statement":
            true, false = self.test(node.child_by_field_name("condition"), scope)
            then, otherwise = node.child_by_field_name("consequence"), node.child_by_field_name("alternative")
            through_then = self.statement(then, scope, keys & true) if then is not None else keys & true
            through_else = keys & false
            if otherwise is not None:
                inside = next((c for c in otherwise.named_children), None)
                through_else = self.statement(inside, scope, keys & false) if inside is not None else keys & false
            then_ends, else_ends = _ends(then), otherwise is not None and _ends(otherwise)
            if then_ends and else_ends:
                return _NONE
            if then_ends:
                return through_else
            if else_ends:
                return through_then
            return keys
        if kind == "switch_statement":
            return self.switch(node, scope, keys)
        if kind == "return_statement":
            inside = next((c for c in node.named_children), None)
            if inside is not None:
                self._returned.append(self.expression(inside, scope, keys, doing=True))
            return keys
        if kind in ("for_statement", "for_in_statement", "while_statement", "do_statement", "labeled_statement"):
            body = node.child_by_field_name("body")
            if body is not None:
                self.statement(body, scope, keys)
            return keys
        if kind == "try_statement":
            body = node.child_by_field_name("body")
            if body is not None:
                self.block(body, scope, keys)
            return keys
        return keys

    def switch(self, node: Any, scope: dict[str, Any], keys: _Keys) -> _Keys:
        tested = self.expression(node.child_by_field_name("value"), scope, keys)
        body = node.child_by_field_name("body")
        if body is None:
            return keys
        named: set[str] = set()
        falling = _NONE
        for case in body.named_children:
            value = case.child_by_field_name("value")
            if case.type == "switch_case" and value is not None:
                here = self.equal(tested, self.expression(value, scope, keys))
                named |= set(here.only or ())
            elif case.type == "switch_default":
                here = _Keys(None, frozenset(named)) if isinstance(tested, _Key) else _EVERY
            else:
                continue
            falling = falling | here
            statements = [c for c in case.named_children if c is not value]
            through = keys & falling
            for statement in statements:
                through = self.statement(statement, scope, through)
            if statements and any(s.type in _ENDS for s in statements):
                falling = _NONE
        return keys

    # -- what it does ------------------------------------------------------------------------------------------------

    def expression(self, node: Any, scope: dict[str, Any], keys: _Keys, doing: bool = False) -> Any:
        """What an expression comes to, and what it does for ``keys`` where it calls or sets something: ``doing``
        where it is a statement's own, and its value is not used."""
        if node is None:
            return _UNKNOWN
        kind = node.type
        if kind == "parenthesized_expression":
            return self.expression(next((c for c in node.named_children), None), scope, keys, doing)
        if kind == "identifier":
            name = self.text(node)
            if name in scope:
                return scope[name]
            if name == "undefined":
                return _UNDEFINED
            named = self.table_named(name)
            return self.table(named) if named is not None else _UNKNOWN
        if kind == "member_expression":
            whose = self.expression(node.child_by_field_name("object"), scope, _EVERY)
            name = self.text(node.child_by_field_name("property"))
            held = self.member(whose, name)
            if held is _UNKNOWN and not isinstance(whose, (_Event, _Key)):
                named = self.table_named(name)
                return self.table(named) if named is not None else _UNKNOWN
            return held
        if kind == "subscript_expression":
            whose = self.expression(node.child_by_field_name("object"), scope, _EVERY)
            index = self.expression(node.child_by_field_name("index"), scope, _EVERY)
            if isinstance(whose, _Table) and isinstance(index, _Key):
                looked = [(key, held) for key, held in ((_a_key(n, index.coded), h) for n, h in whose.holds) if key]
                self.found.heard(_Keys(frozenset(k for k, _ in looked)))
                return _Looked(tuple(looked))
            return _UNKNOWN
        if kind == "object":
            return self.table(node)
        if kind == "array":
            items = tuple(self.constant(c) for c in node.named_children)
            return _List(items) if all(i is not _UNKNOWN for i in items) else _UNKNOWN
        if kind == "binary_expression":
            op = self.text(node.child_by_field_name("operator"))
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            if op in ("||", "??"):
                held = self.expression(left, scope, keys)
                return held if held is not _UNKNOWN else self.expression(right, scope, keys)
            if op == "&&":
                true, _false = self.test(left, scope)
                self.expression(right, scope, keys & true, doing)
                return _UNKNOWN
            if op in ("===", "==", "!==", "!=", "in"):
                true, false = self.test(node, scope)
                return _Test(true, false)
            return _UNKNOWN
        if kind == "ternary_expression":
            true, false = self.test(node.child_by_field_name("condition"), scope)
            one = self.expression(node.child_by_field_name("consequence"), scope, keys & true, doing)
            other = self.expression(node.child_by_field_name("alternative"), scope, keys & false, doing)
            keyed = [v for v in (one, other) if isinstance(v, _Key)]
            # The key as the program renames it ("Space" for " ") is still the key.
            if keyed and all(isinstance(v, _Key) or _a_key(v, None) for v in (one, other)):
                return keyed[0]
            return _UNKNOWN
        if kind in ("assignment_expression", "augmented_assignment_expression"):
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            held = self.expression(right, scope, keys)
            if left is not None and left.type == "identifier":
                name = self.text(left)
                if doing and name not in scope:
                    self.found.give(keys, f"set {_words(name)}")
                if kind == "assignment_expression":
                    scope[name] = held
            if doing and left is not None and left.type == "member_expression":
                whose = self.expression(left.child_by_field_name("object"), scope, _EVERY)
                if not isinstance(whose, _Event):
                    set_ = _words(self.text(left.child_by_field_name("property")))
                    self.found.give(keys, lambda key: f"set {set_}" if set_ else "")
            return _UNKNOWN
        if kind == "call_expression":
            return self.call(node, scope, keys if doing else _EVERY)
        if kind == "sequence_expression":
            held = _UNKNOWN
            for part in node.named_children:
                held = self.expression(part, scope, keys, doing)
            return held
        if kind == "await_expression":
            return self.expression(next((c for c in node.named_children), None), scope, keys, doing)
        return self.constant(node)

    def call(self, node: Any, scope: dict[str, Any], keys: _Keys) -> Any:
        callee = node.child_by_field_name("function")
        args = _arguments(node)
        if callee is None:
            return _UNKNOWN
        if callee.type == "member_expression":
            method = self.text(callee.child_by_field_name("property"))
            whose = self.expression(callee.child_by_field_name("object"), scope, _EVERY)
            if isinstance(whose, _Key) and method in _THE_SAME_KEY:
                return whose
            if isinstance(whose, _Key) and method in ("startsWith", "endsWith") and args and not whose.coded:
                said = self.constant(args[0])
                if isinstance(said, str) and said:
                    named = _keys_named_by(said, method == "startsWith")
                    self.found.heard(named)
                    return _Test(named, ~named)
            if isinstance(whose, (_Event, _Key)):
                return _UNKNOWN
            if method in _CALLING_IT:
                inner = callee.child_by_field_name("object")
                named = self.text(inner.child_by_field_name("property")) if inner is not None and \
                    inner.type == "member_expression" else self.text(inner)
                given = args[1:] if method == "call" else ()
                self._does(keys, named, given, scope)
                self._follow(self.the_function(inner), given, scope, keys)
                return _UNKNOWN
            self._does(keys, method, args, scope)
            return self._follow(self.function_named(method), args, scope, keys)
        if callee.type == "identifier":
            held = scope.get(self.text(callee))
            if isinstance(held, _Looked):
                self._each_held(held, args, scope, keys)
                return _UNKNOWN
            self._does(keys, self.text(callee), args, scope)
            return self._follow(self.function_named(self.text(callee)), args, scope, keys)
        if callee.type == "subscript_expression":
            held = self.expression(callee, scope, _EVERY)
            if isinstance(held, _Looked):
                self._each_held(held, args, scope, keys)
            return _UNKNOWN
        if callee.type == "call_expression":
            # A bound function called: f.bind(this)(event).
            inner = callee.child_by_field_name("function")
            if inner is not None and inner.type == "member_expression" and \
                    self.text(inner.child_by_field_name("property")) == "bind":
                bound = inner.child_by_field_name("object")
                named = self.text(bound.child_by_field_name("property")) if bound is not None and \
                    bound.type == "member_expression" else self.text(bound)
                self._does(keys, named, args, scope)
                self._follow(self.the_function(bound), args, scope, keys)
            return _UNKNOWN
        if callee.type in _FUNCTIONS:
            self._follow(callee, args, scope, keys)
        return _UNKNOWN

    def _does(self, keys: _Keys, name: str, args: Iterable[Any], scope: dict[str, Any]) -> None:
        """Each of ``keys`` calls ``name`` with ``args``: said as the program names it, with what it passes."""
        if keys.only is None or not name:
            return
        values = [self.expression(a, scope, _EVERY) for a in args]

        def said(key: str) -> str:
            passed = []
            for value in values:
                if isinstance(value, _Looked):
                    value = dict(value.holds).get(key, _UNKNOWN)
                if isinstance(value, _Key):
                    value = key
                if isinstance(value, bool) or value is None or value is _UNKNOWN or value is _UNDEFINED:
                    continue
                if isinstance(value, (int, float, str)) and len(str(value)) <= 40:
                    passed.append(_words(value) if isinstance(value, str) and " " not in value else str(value))
            return " ".join([_words(name), *passed]).strip()

        self.found.give(keys, said)

    def _each_held(self, held: _Looked, args: list[Any], scope: dict[str, Any], keys: _Keys) -> None:
        """A function a table holds for the key, called: read as each key's own."""
        values = [self.expression(a, scope, _EVERY) for a in args]
        for key, value in held.holds:
            here = keys & _Keys(frozenset({key}))
            if not here.only or not hasattr(value, "type"):
                continue
            if value.type not in _FUNCTIONS:
                # A function the table names: its name says what the key does, before what it does in turn.
                named = value.child_by_field_name("property") if value.type == "member_expression" else value
                self._does(here, self.text(named), args, scope)
            function = value if value.type in _FUNCTIONS else self.the_function(value)
            if function is None:
                continue
            inner: dict[str, Any] = {}
            for param, given in zip(_parameters(function), values, strict=False):
                if param.type == "identifier":
                    inner[self.text(param)] = given
            self.run(function, inner, here)

    def _follow(self, function: Any, args: Iterable[Any], scope: dict[str, Any], keys: _Keys) -> Any:
        """A function handed the event or the key, read with its parameters bound to what it is handed; what it
        returns, where that is the key."""
        if function is None:
            return _UNKNOWN
        values = [self.expression(a, scope, _EVERY) for a in args]
        if not any(isinstance(v, (_Event, _Key, _Looked, _Test)) for v in values):
            return _UNKNOWN
        inner: dict[str, Any] = {}
        for param, value in zip(_parameters(function), values, strict=False):
            if param.type == "identifier":
                inner[self.text(param)] = value
            elif param.type == "object_pattern":
                self._destructure(param, value, inner)
        return self.run(function, inner, keys)


_FUNCTIONS = frozenset({"function_expression", "function", "arrow_function", "function_declaration",
                        "generator_function", "generator_function_declaration", "method_definition"})


def _parameters(function: Any) -> list[Any]:
    params = function.child_by_field_name("parameters")
    if params is None:
        one = function.child_by_field_name("parameter")
        return [one] if one is not None else []
    out = []
    for p in params.named_children:
        if p.type == "assignment_pattern":
            p = p.child_by_field_name("left") or p
        out.append(p)
    return out


def _event_named(said: str | None) -> bool:
    # jQuery and others name an event with a namespace after a dot: "keydown.menu".
    return bool(said) and said.split(".", 1)[0].lower() in _KEY_EVENTS


def _on_event(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith("on") and lowered[2:] in _KEY_EVENTS


def _ends(node: Any) -> bool:
    """Whether a statement always ends the block it is in: it is, or its block's last statement is, a return,
    a throw, a break or a continue."""
    if node is None:
        return False
    if node.type in _ENDS:
        return True
    if node.type == "statement_block":
        last = [c for c in node.named_children if c.type != "comment"]
        return bool(last) and _ends(last[-1])
    if node.type == "else_clause":
        return _ends(next((c for c in node.named_children), None))
    if node.type == "if_statement":
        then, otherwise = node.child_by_field_name("consequence"), node.child_by_field_name("alternative")
        return _ends(then) and otherwise is not None and _ends(otherwise)
    return False


#: Where a script gives a name to a function or an object literal (tree-sitter's query language).
_DECLARING = """
(function_declaration name: (identifier) @name) @value
(generator_function_declaration name: (identifier) @name) @value
(method_definition name: (property_identifier) @name) @value
(variable_declarator name: (identifier) @name value: (_) @value)
(assignment_expression left: (identifier) @name right: (_) @value)
(assignment_expression left: (member_expression property: (property_identifier) @name) right: (_) @value)
(pair key: (property_identifier) @name value: (_) @value)
(pair key: (string) @name value: (_) @value)
(field_definition property: (property_identifier) @name value: (_) @value)
"""


@functools.lru_cache(maxsize=1)
def _javascript() -> Any:
    import tree_sitter_javascript
    from tree_sitter import Language, Query

    language = Language(tree_sitter_javascript.language())
    return language, Query(language, _DECLARING)


def _parser() -> Any:
    """A parser of its own: one is not to be shared between threads, and programs are read on several."""
    from tree_sitter import Parser

    return Parser(_javascript()[0])


def _declarations() -> Any:
    from tree_sitter import QueryCursor

    return QueryCursor(_javascript()[1])


#: A script element's contents, in a page.
_SCRIPT = re.compile(rb"<script\b([^>]*)>(.*?)</script\s*>", re.IGNORECASE | re.DOTALL)
#: A script element's type, where it names one that is not JavaScript (a template, JSON, a shader).
_NOT_JAVASCRIPT = re.compile(rb"\btype\s*=\s*['\"]?(?!(?:text|application)/(?:x-)?(?:java|ecma)script|module)[\w/+.-]+",
                             re.IGNORECASE)


def _scripts_of(data: bytes, page: bool) -> list[bytes]:
    if not page:
        return [data]
    return [m.group(2) for m in _SCRIPT.finditer(data) if not _NOT_JAVASCRIPT.search(m.group(1)) and m.group(2).strip()]


def keys_listened_for(data: bytes, page: bool = False) -> dict[str, str]:
    """The keys a script's (or a page's own scripts') key handlers listen for, each with what it does ("" where that
    could not be read); empty where it has no key handler that can be read."""
    found: dict[str, str] = {}
    for script in _scripts_of(data, page):
        lowered = script.lower()
        if not any(event.encode() in lowered for event in _KEY_EVENTS):
            continue
        try:
            reader = _Reader(script)
            for handler in reader.handlers():
                reader.read_handler(handler)
        except (RecursionError, ValueError) as exc:
            logger.info("a script's key handlers could not be read: %s", exc)
            continue
        for key, purpose in reader.found.keys.items():
            if not found.get(key):
                found[key] = purpose
    return found
