"""How a program's key handler tests its key, and the values it tests it with, read from the handler as parsed.

A handler is given an event, and the event says which key it was for by its key and code (the key as the layout
names it, and the physical key) or its legacy keyCode, which and charCode (W3C UI Events). Whatever the handler makes
of that is followed as a value: the key itself, a table looked up by it and what the table holds for each key, a list
of constants, a test kept in a variable. A condition is read as the keys it holds for and those it does not: an
equality, a table's having the key ("in", hasOwnProperty), a list's including it (includes, or indexOf against -1
or 0), and the "and", "or" and "not" of those. Any other condition is about something else, and holds either way for
every key.

What the handler does with what it tests is read by core/perception/the_keys_a_program_listens_for.py, whose reader
is one of these.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__: list[str] = []

#: What a KeyboardEvent says of its key: the key as the layout names it, the physical key, and the legacy codes.
_NAMED_BY = frozenset({"key", "code"})
_CODED_BY = frozenset({"keyCode", "which", "charCode"})


@dataclass(frozen=True)
class _Keys:
    """A set of keys: these ``only``, or every key but these where ``only`` is None."""

    only: frozenset[str] | None = None
    but: frozenset[str] = frozenset()

    def __and__(self, other: _Keys) -> _Keys:
        if self.only is None and other.only is None:
            return _Keys(None, self.but | other.but)
        if self.only is None:
            return _Keys(other.only - self.but)
        if other.only is None:
            return _Keys(self.only - other.but)
        return _Keys(self.only & other.only)

    def __or__(self, other: _Keys) -> _Keys:
        if self.only is not None and other.only is not None:
            return _Keys(self.only | other.only)
        if self.only is None and other.only is None:
            return _Keys(None, self.but & other.but)
        named, every = (self, other) if self.only is not None else (other, self)
        return _Keys(None, every.but - (named.only or frozenset()))

    def __invert__(self) -> _Keys:
        return _Keys(None, self.only) if self.only is not None else _Keys(self.but)


_EVERY = _Keys()
_NONE = _Keys(frozenset())


@dataclass(frozen=True)
class _Key:
    """The key an event was for: by its name, or by its code."""

    coded: bool


@dataclass(frozen=True)
class _Event:
    """The event a handler is given."""


@dataclass(frozen=True)
class _Table:
    """An object literal: what each of its property names holds (a constant, or the node of what it holds)."""

    holds: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class _Looked:
    """What a table holds for the key: for each key named among its properties, what that is."""

    holds: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class _Test:
    """A test kept in a variable: the keys it holds for, and those it does not."""

    true: _Keys
    false: _Keys


@dataclass(frozen=True)
class _List:
    """An array literal of constants."""

    items: tuple[Any, ...]


_UNKNOWN = object()
_UNDEFINED = object()


@dataclass
class _Found:
    keys: dict[str, str] = field(default_factory=dict)

    def heard(self, keys: _Keys) -> None:
        """Each of ``keys`` is listened for, whatever it does."""
        for key in keys.only or ():
            self.keys.setdefault(key, "")

    def give(self, keys: _Keys, purpose: Any) -> None:
        """Each of ``keys`` does ``purpose`` (a string, or a function of the key), where it has no purpose yet."""
        for key in sorted(keys.only or ()):
            said = purpose(key) if callable(purpose) else purpose
            if said and not self.keys.get(key):
                self.keys[key] = said


def _a_key(said: Any, coded: bool | None) -> str:
    """A key as a program writes it (a name or a code), as the hands press it; "" where it is not one."""
    from core.perception.reading_a_program import key_code_named, key_named

    if isinstance(said, bool) or said is None or said is _UNKNOWN or said is _UNDEFINED:
        return ""
    if isinstance(said, (int, float)) or (coded is not False and isinstance(said, str) and said.isdigit()):
        return key_code_named(int(said)) if float(said).is_integer() else ""
    return key_named(str(said)) if isinstance(said, str) else ""


def _arguments(node: Any) -> list[Any]:
    args = node.child_by_field_name("arguments")
    return [c for c in args.named_children if c.type != "comment"] if args is not None else []


def _keys_named_by(part: str, beginning: bool) -> _Keys:
    """The keys whose names, as programs write them, begin (or end) with ``part``: "Arrow" begins four."""
    from core.perception.reading_a_program import key_name_spellings, key_named

    part = part.lower()
    return _Keys(frozenset(key_named(n) for n in key_name_spellings()
                           if (n.startswith(part) if beginning else n.endswith(part)) and key_named(n)))


def _found_where(left: Any, a: Any, b: Any, reader: _Tests) -> tuple[Any, Any] | None:
    # typeof x === "undefined" tests what x is; nothing else here needs this.
    if left is not None and left.type == "unary_expression" and \
            reader.text(left.child_by_field_name("operator")) == "typeof" and b == "undefined":
        return reader.expression(left.child_by_field_name("argument"), {}, _EVERY), _UNDEFINED
    return None


class _Tests:
    """What a script's expressions come to as values, and the keys its conditions hold for. What an expression does
    is its reader's (``expression``)."""

    def __init__(self, source: bytes) -> None:
        self.source = source
        self.found = _Found()

    def expression(self, node: Any, scope: dict[str, Any], keys: _Keys, doing: bool = False) -> Any:
        """What an expression comes to, where only what is written as a constant is read; the handler reader reads
        the rest, and what it does."""
        return self.constant(node) if node is not None else _UNKNOWN

    def text(self, node: Any) -> str:
        return self.source[node.start_byte:node.end_byte].decode("utf-8", "replace") if node is not None else ""

    def string(self, node: Any) -> str | None:
        if node is not None and node.type == "string":
            return self.text(node)[1:-1]
        if node is not None and node.type == "template_string" and not any(c.type == "template_substitution"
                                                                           for c in node.children):
            return self.text(node)[1:-1]
        return None

    def test(self, node: Any, scope: dict[str, Any]) -> tuple[_Keys, _Keys]:
        """The keys a condition holds for, and those it does not; every key either way where it is not about the key."""
        if node is None:
            return _EVERY, _EVERY
        kind = node.type
        if kind == "parenthesized_expression":
            return self.test(next((c for c in node.named_children), None), scope)
        if kind == "unary_expression" and self.text(node.child_by_field_name("operator")) == "!":
            true, false = self.test(node.child_by_field_name("argument"), scope)
            return false, true
        if kind == "binary_expression":
            op = self.text(node.child_by_field_name("operator"))
            left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
            if op == "&&":
                (t1, f1), (t2, f2) = self.test(left, scope), self.test(right, scope)
                return t1 & t2, f1 | f2
            if op == "||":
                (t1, f1), (t2, f2) = self.test(left, scope), self.test(right, scope)
                return t1 | t2, f1 & f2
            if op in ("===", "==", "!==", "!="):
                a, b = self.expression(left, scope, _EVERY), self.expression(right, scope, _EVERY)
                if _found_where(left, a, b, self):
                    a, b = _found_where(left, a, b, self)
                true = self.equal(a, b)
                if true is _EVERY:
                    return _EVERY, _EVERY
                return (true, ~true) if op in ("===", "==") else (~true, true)
            if op == "in":
                a, b = self.expression(left, scope, _EVERY), self.expression(right, scope, _EVERY)
                if isinstance(a, _Key) and isinstance(b, _Table):
                    held = _Keys(frozenset(k for k in (_a_key(n, a.coded) for n, _ in b.holds) if k))
                    self.found.heard(held)
                    return held, ~held
            if op in (">", ">=", "<", "<=") and right is not None:
                # A list's index of the key against -1 or 0: whether the list has it.
                found = self._index_of(left, scope)
                bound = self.expression(right, scope, _EVERY)
                if found is not None and isinstance(bound, (int, float)):
                    has = (op == ">" and bound == -1) or (op == ">=" and bound == 0)
                    lacks = (op == "<" and bound == 0) or (op == "<=" and bound == -1)
                    if has:
                        return found, ~found
                    if lacks:
                        return ~found, found
            return _EVERY, _EVERY
        if kind == "call_expression":
            kept = self.expression(node, scope, _EVERY)
            if isinstance(kept, _Test):
                return kept.true, kept.false
            callee = node.child_by_field_name("function")
            args = _arguments(node)
            if callee is not None and callee.type == "member_expression" and args:
                method = self.text(callee.child_by_field_name("property"))
                whose = self.expression(callee.child_by_field_name("object"), scope, _EVERY)
                given = self.expression(args[0], scope, _EVERY)
                if method == "includes" and isinstance(whose, _List) and isinstance(given, _Key):
                    held = _Keys(frozenset(k for k in (_a_key(i, given.coded) for i in whose.items) if k))
                    self.found.heard(held)
                    return held, ~held
                if method == "hasOwnProperty" and isinstance(whose, _Table) and isinstance(given, _Key):
                    held = _Keys(frozenset(k for k in (_a_key(n, given.coded) for n, _ in whose.holds) if k))
                    self.found.heard(held)
                    return held, ~held
            return _EVERY, _EVERY
        held = self.expression(node, scope, _EVERY)
        if isinstance(held, _Test):
            return held.true, held.false
        if isinstance(held, _Looked):
            truthy = _Keys(frozenset(k for k, v in held.holds if v is not _UNDEFINED and v not in (0, "", None, False)))
            return truthy, ~truthy
        return _EVERY, _EVERY

    def _index_of(self, node: Any, scope: dict[str, Any]) -> _Keys | None:
        if node is None or node.type != "call_expression":
            return None
        callee = node.child_by_field_name("function")
        args = _arguments(node)
        if callee is None or callee.type != "member_expression" or not args or \
                self.text(callee.child_by_field_name("property")) != "indexOf":
            return None
        whose = self.expression(callee.child_by_field_name("object"), scope, _EVERY)
        given = self.expression(args[0], scope, _EVERY)
        if isinstance(whose, _List) and isinstance(given, _Key):
            held = _Keys(frozenset(k for k in (_a_key(i, given.coded) for i in whose.items) if k))
            self.found.heard(held)
            return held
        return None

    def equal(self, a: Any, b: Any) -> _Keys:
        """The keys for which ``a`` equals ``b``; every key where neither is the key."""
        if isinstance(b, (_Key, _Looked)) and not isinstance(a, (_Key, _Looked)):
            a, b = b, a
        if isinstance(a, _Key):
            key = _a_key(b, a.coded)
            if key:
                self.found.heard(_Keys(frozenset({key})))
            return _Keys(frozenset({key})) if key else (_NONE if b is not _UNKNOWN else _EVERY)
        if isinstance(a, _Looked):
            if b is _UNKNOWN:
                return _EVERY
            if b is _UNDEFINED or b is None:
                return _Keys(None, frozenset(k for k, _ in a.holds))
            return _Keys(frozenset(k for k, v in a.holds if v == b))
        return _EVERY

    def member(self, value: Any, name: str) -> Any:
        if isinstance(value, _Event):
            if name in _NAMED_BY:
                return _Key(coded=False)
            if name in _CODED_BY:
                return _Key(coded=True)
        if isinstance(value, _Table):
            return dict(value.holds).get(name, _UNKNOWN)
        return _UNKNOWN

    def constant(self, node: Any) -> Any:
        kind = node.type
        if kind == "number":
            try:
                return float(self.text(node).replace("_", "")) if "." in self.text(node) else int(self.text(node), 0)
            except ValueError:
                return _UNKNOWN
        if kind in ("string", "template_string"):
            said = self.string(node)
            return said if said is not None else _UNKNOWN
        if kind == "true":
            return True
        if kind == "false":
            return False
        if kind == "null":
            return None
        if kind == "undefined" or (kind == "identifier" and self.text(node) == "undefined"):
            return _UNDEFINED
        if kind == "unary_expression" and self.text(node.child_by_field_name("operator")) == "-":
            inside = self.constant(node.child_by_field_name("argument"))
            return -inside if isinstance(inside, (int, float)) and not isinstance(inside, bool) else _UNKNOWN
        return _UNKNOWN

    def table(self, node: Any) -> _Table:
        holds = []
        for pair in node.named_children:
            if pair.type != "pair":
                continue
            key, value = pair.child_by_field_name("key"), pair.child_by_field_name("value")
            if key is None or value is None:
                continue
            name = self.text(key)
            if key.type == "string":
                name = name[1:-1]
            elif key.type == "computed_property_name":
                continue
            held = self.constant(value)
            holds.append((name, value if held is _UNKNOWN else held))
        return _Table(tuple(holds))
