"""Bind named readings to their own historical means, with full clause coverage.

The caller supplies the fields of one instrument. A question about a
different owner, series, time window or statistic has no such binding.
"""
from __future__ import annotations

import re
from collections.abc import Collection

from core.language.formal_clauses import formal_clauses
from core.language.source_wordings import one_edit

_ITEM = r"(?:(?:current|latest|present) )?(?:measured |settled )?[a-z]+(?: reading)?"
_FIELD = rf"your (?P<fields>{_ITEM}(?:, (?:your )?{_ITEM}){{0,6}}(?:,? and (?:your )?{_ITEM})?)"
_MEAN = (
    r"(?:(?P<owner>its|your|their|the) )?(?:(?:earlier|previous|historical|usual|long-term) )?"
    r"(?P<stat>means?|averages?|baselines?)"
)
_RELATION = r"(?:with|to|against|versus|vs)"
_NOW = r"(?: (?:right )?now)?"
_COMPARE = re.compile(rf"how (?:does|do) {_FIELD}{_NOW} compare {_RELATION} {_MEAN}")
_IMPERATIVE = re.compile(
    rf"(?:(?:can|could|would) you )?(?:please )?compare {_FIELD}{_NOW} {_RELATION} {_MEAN}"
)
_FRAGMENT = re.compile(rf"{_FIELD}{_NOW} (?:vs|versus) {_MEAN}")
_DIRECTION = re.compile(
    rf"(?:is|are) {_FIELD}{_NOW} (?:above|below|higher than|lower than|the same as) {_MEAN}"
)
_TWO = r"(?:give|show|tell|list)(?: me)? (?:the two|both) (?:readings|numbers|values)"
_WHICH = r"(?:(?:tell|show) me )?which (?:one |reading |value )?is (?:higher|lower|larger|smaller)"
_DETAIL = re.compile(rf"(?:please )?(?:{_TWO}(?: and {_WHICH})?|{_WHICH}(?: and {_TWO})?)")
_NAME = re.compile(
    r"(?:(?:current|latest|present) )?(?P<instrument>measured |settled )?(?P<name>[a-z]+)(?: reading)?"
)


def requested_baselines(message: str, fields: Collection[str]) -> tuple[str, ...]:
    """Resolve one comparison per field, retaining the requested order."""
    clauses = formal_clauses(message, limit=3)
    selected: list[str] = []
    details = 0
    for clause in clauses:
        if clause.repairs:
            return ()
        words = clause.words.lower()
        if _DETAIL.fullmatch(words):
            details += 1
            continue
        match = _COMPARE.fullmatch(words) or _IMPERATIVE.fullmatch(words) or _DIRECTION.fullmatch(words)
        if match is None and clause.ending == "?":
            match = _FRAGMENT.fullmatch(words)
        if match is None:
            return ()
        operands = re.split(r"(?:,? and |, )(?:your )?", match["fields"])
        plural = len(operands) > 1
        if (match["owner"] == ("its" if plural else "their")
                or plural != match["stat"].endswith("s")):
            return ()
        for operand in operands:
            name = _NAME.fullmatch(operand)
            if name is None:
                return ()
            field = name["name"]
            if field not in fields:
                # A named instrument narrows the spelling search. The
                # grammar and ownership still have to bind before this.
                if not name["instrument"] or len(field) < 5:
                    return ()
                candidates = {known for known in fields if len(known) >= 5 and one_edit(field, known)}
                if len(candidates) != 1:
                    return ()
                field, = candidates
            if field in selected:
                return ()
            selected.append(field)
    # "Which one" could compare the channels with each other.
    if details and len(selected) != 1:
        return ()
    return tuple(selected)
