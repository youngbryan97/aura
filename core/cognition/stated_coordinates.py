"""Bind points, constructions and planar queries to a single simultaneous system."""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from core.reasoning.point_constraints import AXES, PointProof, Relation, Span, solve_point_constraints

_NUM = r"[+-]?(?:\d{1,8}/[1-9]\d{0,6}|\d{1,8}(?:\.\d{1,6})?)"
_PAIR = rf"\(\s*{_NUM}(?:\s*,\s*{_NUM}){{1,{len(AXES) - 1}}}\s*\)"
_NAME = r"[A-Za-z][A-Za-z0-9_]{0,23}"
_REF = rf"(?:{_NAME}|{_PAIR})"
_DECLARATION = re.compile(rf"(?:point\s+)?({_NAME})\s*(?:(?:is(?: located)? at|is|=|has coordinates)\s*)?({_PAIR})", re.I)
_SENTENCE = re.compile(r"(?:[^.?!;\n]|\.(?=\d))+[.?!;]?")
_PREDICATE = re.compile(rf"(?:point )?({_NAME})\s*(?:\bis\b|\blies\b|=)\s*(.+)", re.I)
_REQUEST = re.compile(r"(?:what (?:is|are)|find|calculate|determine|compute) (?:the )?(.+)", re.I)
_FORM = re.compile(r"\$([^$]+)\$")


@dataclass(frozen=True, slots=True)
class CoordinateReading:
    answers: tuple[tuple[Span, str], ...]
    how: str
    certificate: dict[str, Any]


def _pair(text: str) -> tuple[Fraction, ...]:
    return tuple(Fraction(value.strip()) for value in text[1:-1].split(","))


def _sentence(words: str) -> str:
    if words.count("$") % 2:
        raise ValueError("Unclosed math.")
    body = _FORM.sub(lambda m: m[1], words).replace("−", "-")
    body = re.sub(r"\\(?:left|right)(?=[()])", "", body)
    return " ".join(body.split())


class _Construction:
    def __init__(self) -> None:
        self.rows: list[Relation] = []
        self.literals: dict[tuple[Fraction, ...], str] = {}

    def point(self, word: str, span: Span) -> str:
        if not word.startswith("("):
            return word
        values = _pair(word)
        if values not in self.literals:
            name = f"#{len(self.literals) + 1}"
            self.literals[values] = name
            self.rows.append(Relation("at", (name,), values, span))
        return self.literals[values]

    def declare(self, words: str, span: Span) -> bool:
        words = re.sub(r"^(?:(?:let|given|suppose)(?: that)? |the points? )", "", words, flags=re.I)
        pred = _PREDICATE.fullmatch(words)
        if pred and (shift := re.fullmatch(rf"({_PAIR}) relative to ({_REF})", pred[2], re.I)):
            names = pred[1], self.point(shift[2], span)
            self.rows.append(Relation("offset", names, _pair(shift[1]), span))
            return True
        # Consume a complete list. The comma inside a coordinate is
        # consumed by the coordinate itself and cannot separate two facts.
        at = 0
        rows = []
        while match := _DECLARATION.match(words, at):
            rows.append(Relation("at", (match[1],), _pair(match[2]), span))
            if match.end() == len(words):
                self.rows.extend(rows)
                return True
            sep = re.match(r"(?:,\s*(?:and )?| and )", words[match.end():], re.I)
            if not sep:
                return False
            at = match.end() + sep.end()
        if rows:
            return False
        if match := re.fullmatch(rf"({_REF}),\s*({_REF}),? and ({_REF}) are collinear", words, re.I):
            self.rows.append(Relation("collinear", tuple(self.point(v, span) for v in match.groups()), (), span))
            return True
        if match := re.fullmatch(rf"(?:the )?distance (?:from|between) ({_REF}) (?:and|to) ({_REF}) is ({_NUM})", words, re.I):
            names = self.point(match[1], span), self.point(match[2], span)
            self.rows.append(Relation("distance", names, (Fraction(match[3]),), span))
            return True
        if not pred:
            return False
        subject, relation = pred.groups()
        for kind, syntax in (
            ("mean", rf"(?:the )?midpoint (?:of|between) ({_REF}) and ({_REF})"),
            ("mean", r"(?:the )?midpoint of (?:segment )?([A-Z])([A-Z])"),
            ("mean", r"(?:the )?centroid of (?:triangle )?([A-Z])([A-Z])([A-Z])"),
            ("equal_distance", rf"equidistant from ({_REF}) and ({_REF})"),
            ("projection", rf"(?:the )?(?:orthogonal )?projection of ({_REF}) onto (?:the )?line (?:through )?({_REF}) and ({_REF})"),
            ("reflection", rf"(?:the )?reflection of ({_REF}) (?:over|across) (?:the )?line (?:through )?({_REF}) and ({_REF})"),
        ):
            if match := re.fullmatch(syntax, relation, re.I):
                names = (subject, *(self.point(v, span) for v in match.groups()))
                self.rows.append(Relation(kind, names, (), span))
                return True
        return False

    def query(self, words: str, span: Span) -> Relation | None:
        if axis := re.fullmatch(rf"([{''.join(AXES)}])[- ]coordinate of (?:point )?({_NAME})", words, re.I):
            return Relation(axis[1].lower(), (axis[2],), (), span)
        for kind, syntax in (
            ("position", rf"(?:coordinates|position) of (?:point )?({_NAME})"),
            ("midpoint", rf"midpoint (?:of|between) ({_REF}) and ({_REF})"),
            ("squared_distance", rf"(?:square of the distance|squared distance) (?:from|between) ({_REF}) (?:to|and) ({_REF})"),
            ("distance", rf"distance (?:from|between) ({_REF}) (?:to|and) ({_REF})"),
            ("distance", r"length of (?:segment )?([A-Z])([A-Z])"),
            ("area", r"area of (?:the )?triangle ([A-Z])([A-Z])([A-Z])"),
            ("area", rf"area of (?:(?:the|a) )?triangle with vertices ({_REF}),\s*({_REF}),? and ({_REF})"),
        ):
            if match := re.fullmatch(syntax, words, re.I):
                return Relation(kind, tuple(self.point(v, span) for v in match.groups()), (), span)
        return None


def _read(text: str) -> tuple[Span, PointProof] | None:
    frame = _Construction()
    request = None
    cursor = 0
    for part in _SENTENCE.finditer(text):
        if text[cursor:part.start()].strip():
            return None
        cursor = part.end()
        words = _sentence(part[0].strip().rstrip(".?!;"))
        if not words or len(words) > 512:
            return None
        start = part.start() + len(part[0]) - len(part[0].lstrip())
        # Conditional coordinates can precede the query in one sentence.
        # Split at a complete question, never at a bare comma.
        if joint := re.search(r",\s*(?:then\s+)?(?=(?:what|find|calculate|determine|compute)\s+)", part[0], re.I):
            prior = re.sub(r"^if ", "", _sentence(part[0][:joint.start()]), flags=re.I)
            if not frame.declare(prior, (start, part.start() + joint.start())):
                return None
            words = _sentence(part[0][joint.end():].strip().rstrip(".?!;"))
            start = part.start() + joint.end()
        if ask := _REQUEST.fullmatch(words):
            if request or not (request := frame.query(ask[1], (start, part.end()))):
                return None
        elif part[0].endswith("?") or not frame.declare(words, part.span()):
            return None
    if text[cursor:].strip() or not request or not frame.rows:
        return None
    proof = solve_point_constraints(tuple(frame.rows), request)
    return (request.source, proof) if proof else None


def asked_about_coordinates(text: str) -> CoordinateReading | None:
    if not 0 < len(text) <= 2048 or "(" not in text or ")" not in text or text.count("?") > 1:
        return None
    try:
        result = _read(text)
    except (ValueError, ArithmeticError):
        return None
    if not result:
        return None
    span, proof = result
    return CoordinateReading(((span, proof.value),), proof.explanation, proof.evidence)
