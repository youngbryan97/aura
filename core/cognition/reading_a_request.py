"""A request in anybody's words, read as one thing a tool does and what it is to be given. No language model writes any of it.

Her exact reader (what_each_input_is.py) knows sentences: each way of asking that it takes is written down in it. On 22 December 2026
six sets of requests by two outside authors, 233 of 240 in sentences it had not met, had it read 7 of 180 complete ones. This
reader knows no sentence. A tool says what is wanted when it is wanted, and which question each input answers
(core/runtime/what_is_wanted.py), and three things follow:

1. What is asked for. Each thing a tool does is put as a question to a reader that points (core/language/pointing_at_words.py): is
   this being asked for, and in which words? Telling of it, forbidding it, and wondering about it are none of them asking. A tool
   that has no place for an address, a path or a quotation in those words is not the one that is meant. Several things may be asked
   at once. Each is read from its own words, and what no tool is asked for is kept as a part too, so none of it is dropped unsaid.
2. What it is given. An address, a path, a number and a quotation are exact, so they are taken as they are written and placed all
   together, each in one input. The rest are words of the request, pointed at. Nothing is given that the request does not hold.
3. What is missing. An input the tool cannot do without and the request does not give is left open by its name. So is one the
   reader finds an answer to that cannot be made out, such as an amount in words nobody can count.
4. What it waits for. "Delete it if the tests pass" and "tell them at six" do not ask for anything to be done now. A part that
   waits for something is left unread, so it is never carried out as if it had not said so. So is a part her grammar reads as an
   act she is told to leave out, whatever the reader made of it.

It is asked only where the exact reader found nothing, and what it hands on is what that one does: a tool, an action and inputs,
to be checked against the tool's own form and her authority before anything is done.
"""
from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, get_args, get_origin

import numpy as np

from core.cognition.explicit_role_addresses import adjacent_roles
from core.cognition.formal_quantities import quantities
from core.cognition.said_without_its_name import only_described, stands_for_what_was_named_before
from core.cognition.units_asked_about import nominal_role, number_role, unit_asked_in, unit_role
from core.cognition.values_in_words import (
    NEEDS_A_PLACE,
    _in_its_unit,
    an_amount,
    apart,
    exact_in,
    named_values,
    of_the_options,
)
from core.cognition.what_each_input_is import (
    _COMPONENT_LITERAL,
    _COMPONENT_PRODUCT,
    Held,
    _argument_metadata,
    _could_be,
    _measure_in_unit,
    _number_role_head,
    _role_label,
    _role_words,
    _semantic_type,
    held_in,
)
from core.conversation.argument_sources import ArgumentSource
from core.engineering.units import QuantityInput
from core.language.action_authority import action_source
from core.language.english_grammar import parse
from core.language.how_a_reply_is_to_be_written import is_writing_no_tool_was_told_of
from core.language.pointing_at_words import Pointed, point
from core.language.what_she_is_asked_to_do import (
    asked_clause,
    denied_predicates,
    directed_predicates,
    requested_predicates,
)
from core.runtime.app_target_resolution import is_an_app_bundle
from core.runtime.argument_types import ArgumentType, SequenceComponent
from core.runtime.what_is_wanted import Wanted, one_of_few, wants_of

logger = logging.getLogger("Aura.Cognition.ReadingARequest")

__all__ = ["ASKED", "WAITS", "Bars", "Part", "Read", "parts_of", "reading_of", "tools_that_say", "waits_for_nothing"]

#: How a thing a tool does is put to the reader. It was taught with these words (tools/teach_her_to_point.py).
ASKED = "Is this being asked for? "
#: What is asked of every request, whatever it is for. One with an answer is not for now, and nothing here can wait for it.
WAITS = "What has to happen or be so, or what time has to come, before this is done?"
#: The longest request it is asked about, in characters: the reader takes 512 pieces of words at once, the question among them.
_LONGEST = 1200

Points = Callable[[str, Sequence[str]], "list[Pointed] | None"]


@dataclass(frozen=True, slots=True)
class Read:
    """One thing asked for: the tool, the field its action is kept in and the action, what it is given, and what it lacks."""

    tool: str
    selector: str
    action: str
    given: Mapping[str, Any]
    open: tuple[str, ...]
    sure: float
    argument_sources: tuple[ArgumentSource, ...] = ()

    @property
    def arguments(self) -> dict[str, Any]:
        return {**({self.selector: self.action} if self.selector else {}), **self.given}


@dataclass(frozen=True, slots=True)
class Bars:
    """How much better than silence the words that ask for a thing have to be, and than the words that ask for another. A thing
    that would be done at once needs more than one that still has to be asked about."""

    asks: float = 0.0
    acts: float = 4.0
    apart: float = 1.0


@dataclass(frozen=True, slots=True)
class Part:
    """One part of what was said: where it is, and what it asks of a tool. None where it asks none of them for anything, or for
    one of two that nobody can tell apart."""

    at: tuple[int, int]
    read: Read | None


@dataclass(frozen=True, slots=True)
class _Placement:
    exact: Mapping[str, Held]
    ambiguous: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _Way:
    """One thing one tool does."""

    tool: str
    form: type
    selector: str
    action: str
    wanted: Wanted
    asked_for: Mapping[str, str]

    def as_the_input(self, name: str, one: Held, *, separate_unit: QuantityInput | None = None) -> Any | None:
        """``one`` as the input ``name`` takes it; None where it cannot be that."""
        info = self.form.model_fields[name]
        kind = self.wanted.sorts.get(name) or _semantic_type(info)
        if one.sort in _ADDRESSES and kind is not _ADDRESSES[one.sort] and not (
                kind is ArgumentType.APPLICATION and is_an_app_bundle(str(one.value))):
            # Words are wanted here, or another sort of address, and an address by itself is no words.
            return None
        if one.sort in ("quoted words", "words") and kind in (ArgumentType.QUOTED_TEXT, *_NAMES):
            # What is quoted, or pointed at as the answer, is the text or the name that was asked for.
            kind = None
        question_unit = None
        if one.measure is not None and {int, float} & _kinds(info):
            question_unit = unit_asked_in(self.asked_for.get(name, ""))
        if separate_unit is not None:
            # A tool that fixes the numeric unit cannot also take the
            # original magnitude as a bare number in a different unit.
            if question_unit or any(isinstance(item, QuantityInput) for item in _argument_metadata(info)):
                return None
            question_unit = separate_unit
        fits, value = _could_be(one, info, kind, question_unit=question_unit)
        return value if fits else None

    def names_a_thing(self, name: str) -> bool:
        """Whether the input is what something is called."""
        return (self.wanted.sorts.get(name) or _semantic_type(self.form.model_fields[name])) in _NAMES

    def takes_words(self, name: str) -> bool:
        """Whether the input is words of any kind, which may have a path or an address among them, as a command does."""
        return not self.names_a_thing(name) and self.as_the_input(name, _ANY_WORDS) is not None

    def sizes(self, said: str) -> tuple[dict[str, Any], tuple[int, int] | None]:
        """A size written as one number by another, in the inputs that say they are its parts, and where it is.

        Only numbers those inputs could be: "a 2 by 4 shelf" is no size for a picture, and stays words."""
        parts = {entry.index: name for name in self.wanted.takes for entry in _argument_metadata(self.form.model_fields[name])
                 if isinstance(entry, SequenceComponent) and entry.written_as == "product"}
        for run in _COMPONENT_PRODUCT.finditer(said) if parts else ():
            numbers = [Held(one[0], "number", "number", "what was said", run.span()) for one in _COMPONENT_LITERAL.finditer(run[0])]
            given = {name: self.as_the_input(name, numbers[at]) for at, name in parts.items() if at < len(numbers)}
            if len(given) == len(numbers) == len(parts) and None not in given.values():
                return given, run.span()
        return {}, None


_NEVER = -1e6
_NAMES = (ArgumentType.ENTITY_NAME, ArgumentType.APPLICATION)
_ANY_WORDS = Held("some words", "words", "words", "what was said")
_ADDRESSES = {"web address": ArgumentType.WEB_ADDRESS, "email address": ArgumentType.MAILBOX_ADDRESS,
              "file path": ArgumentType.FILESYSTEM_PATH}


_BARS = Bars()
#: How far below being there at all a condition has to be before nothing is taken to wait. Less sure than this, nothing is done.
#: MEASURED 22 December 2026: of 158 requests that wait for nothing it holds one ("pick up prescriptions before 5"). Of 20 lines
#: written afterwards that do wait it lets one go, where taking a condition only when it is more likely than not lets four go.
_SURE_OF_NO_WAIT = 20.0


def _ways(tools: Mapping[str, type]) -> list[_Way]:
    return [_Way(tool, form, selector, action, wanted, asked) for tool, form in tools.items()
            for selector, wants, asked in [wants_of(form)] for action, wanted in wants.items()]


def scale_fields(way: _Way) -> tuple[str, str, str] | None:
    """Read the magnitude, existing and requested scale from the declared interface."""
    if len(way.wanted.needs) != 3:
        return None
    numeric = [name for name in way.wanted.needs if _kinds(way.form.model_fields[name]) & {int, float}]
    if len(numeric) != 1:
        return None
    amount = numeric[0]
    roles = {unit_role(way.asked_for[name]): name for name in way.wanted.needs
             if name != amount and str in _kinds(way.form.model_fields[name])}
    if roles.keys() != {"existing", "requested"}:
        return None
    return amount, roles["existing"], roles["requested"]


def _separate_units(way: _Way, said: str, exact: Sequence[Held], answers: Mapping[str, Pointed],
                    given: dict[str, Any]) -> list[tuple[int, int]] | None:
    """Bind the original number and both written units together. Never discard a unit to fit a numeric field."""
    measured = [one for one in exact if one.measure is not None]
    if not measured or given or set(way.wanted.needs) - answers.keys() or not (fields := scale_fields(way)):
        return []
    amount, existing, requested = fields
    if len(measured) != 1:
        return None
    one = measured[0]
    document = parse(said)
    if not document or answers[amount].of(*one.at) <= 0:
        return None
    # Only a direct relation in one clause, with no alternate target or compound units.
    sources = [word for word in document if word.idx + len(word) == one.at[1]
               and word.idx > one.at[0] and _measure_in_unit(one.measure.value, word) == one.measure]
    targets = [(word, unit) for word in document if word.dep_ == "pobj" and word.head.lemma_ in {"in", "to", "into"}
               and word.head.i + 1 == word.i
               and (unit := _in_its_unit("1", word.text) or _measure_in_unit(Fraction(1), word)) is not None]
    if len(sources) == 1 and not any(token.sent == sources[0].sent for token, _unit in targets):
        # A unit mentioned in a different sentence is context, not a
        # conversion relation. Leave the usual missing-input questions
        # available without stripping the unit off the source number.
        return []
    if len(sources) != 1 or len(targets) != 1:
        return None
    source, (target, unit) = sources[0], targets[0]
    target_span = (target.idx, target.idx + len(target))
    if (target.head.i != source.i + 1 or target.head.head not in (source, source.head)
            or any(not child.is_punct for child in target.children)
            or answers[requested].of(*target_span) <= 0):
        return None
    try:
        QuantityInput(unit.unit).value_of(one.measure)
    except ValueError:
        return None
    values = {amount: way.as_the_input(amount, one, separate_unit=QuantityInput(one.measure.unit))}
    for name, token in ((existing, source), (requested, target)):
        words = Held(token.text, "words", "words", "what was said", (token.idx, token.idx + len(token)))
        values[name] = way.as_the_input(name, words)
    if None in values.values():
        return None
    given.update(values)
    return [one.at, target_span]


def _quote_bindings(way: _Way, exact: Sequence[Held], held: Sequence[Held], said: str) -> dict[tuple[int, int], str] | None:
    """Only the request can name a literal's role. The form can identify which field that role belongs to."""
    quotes = {one.at: one.value for one in exact if one.sort == "quoted words" and one.at is not None}
    labelled: dict[tuple[int, int], set[str]] = {}
    for one in held:
        if (one.sort == "quoted words" and one.at in quotes and one.value == quotes[one.at]
                and not (one.outside or one.reference or one.asks) and one.antecedent is None
                and one.source == "what was said"):
            roles = {one.role_label, one.role_designation} - {""}
            if roles:
                labelled.setdefault(one.at, set()).update(roles)
    fields: dict[str, list[str]] = {}
    for name in way.wanted.takes:
        if name in way.asked_for and (role := nominal_role(way.asked_for[name])):
            fields.setdefault(role, []).append(name)
    if quotes and fields and said:
        for span, roles in adjacent_roles(said, exact, fields.keys()).items():
            labelled.setdefault(span, set()).update(roles)
    if not labelled or all(roles.isdisjoint(fields) for roles in labelled.values()):
        return {}
    pinned = {}
    for span, roles in labelled.items():
        if len(roles) != 1 or roles.isdisjoint(fields):
            return None
        role, = roles
        if len(fields[role]) != 1:
            return None
        pinned[span], = fields[role]
    return pinned


def _placed(way: _Way, exact: Sequence[Held], answers: Mapping[str, Pointed], *, occupied: Iterable[str] = (),
            held: Sequence[Held] = (), said: str = "") -> _Placement | None:
    """Each exact thing in one input, by how well it answers that input's question; None where one that needs a place has none.
    One that is only a part of the words that answer an input is left to them: "run wc -l /tmp/a.txt inside /tmp".

    With no answers yet, whether there is a place for each."""
    from scipy.optimize import linear_sum_assignment

    ones = [one for one in exact if answers or one.sort in NEEDS_A_PLACE]
    names = [name for name in way.wanted.takes if name in way.asked_for and name not in occupied]
    if not ones:
        return _Placement({})
    pinned = _quote_bindings(way, ones, held, said) if answers and (held or said) else {}
    if pinned is None:
        return None
    wordy = [name for name in names if way.takes_words(name)]
    roles = {}
    if answers and any(one.sort == "number" and one.role_label and one.measure is None for one in ones):
        for name in names:
            if {int, float} & _kinds(way.form.model_fields[name]) and (role := number_role(way.asked_for[name])):
                roles.setdefault(role, []).append(name)
    # "How many pixels wide is it?" and "How many pixels high?" count the same thing, so the word says nothing of which is meant.
    roles = {role: named for role, named in roles.items() if len(named) == 1}
    # A number may also take no input, for nothing: a column of its own for each thing, open to numbers and to parts of words.
    worth = np.full((len(ones), len(names) + len(ones)), _NEVER)
    values: dict[tuple[int, int], Any] = {}
    incompatible: set[str] = set()
    for row, one in enumerate(ones):
        # Fix this edge before comparing span scores. Two claims on one
        # field cannot both fit, even if a longer text span covers one.
        if one.at in pinned:
            name = pinned[one.at]
            if name not in names or (value := way.as_the_input(name, one)) is None:
                return None
            column = names.index(name)
            values[row, column] = value
            worth[row, column] = 0.0
            continue
        declared = roles.get(one.role_label, ()) if one.sort == "number" and one.measure is None else ()
        for column, name in enumerate(names):
            if declared and name not in declared:
                continue
            if (value := way.as_the_input(name, one)) is not None:
                score = answers[name].of(*one.at) if answers else 0.0
                if np.isfinite(score):
                    worth[row, column] = score
                    values[row, column] = value
            elif declared and isinstance(one.value, Fraction):
                # A uniquely named role still owns an incompatible expression.
                # Reserve it for clarification, without supplying a value.
                worth[row, column] = 0.0
                values[row, column] = None
                incompatible.add(name)
        if not declared and one.sort not in NEEDS_A_PLACE:
            worth[row, len(names) + row] = 0.0
        elif among := [sure for name in wordy if answers for sure, start, end in [answers[name].best()]
                       if sure > 0.0 and start <= one.at[0] and one.at[1] <= end and end - start > one.at[1] - one.at[0] + 1]:
            worth[row, len(names) + row] = max(among)
    rows, columns = linear_sum_assignment(worth, maximize=True)
    if (worth[rows, columns] <= _NEVER / 2).any():
        return None
    assigned = {int(column): int(row) for row, column in zip(rows, columns, strict=True)}
    exact_by_name = {name: ones[assigned[column]] for column, name in enumerate(names) if column in assigned}
    if not answers:
        return _Placement(exact_by_name)
    ambiguous = _contested_fields(worth, assigned, values, names)
    return _Placement(exact_by_name, ambiguous.union(incompatible))


def _contested_fields(worth: np.ndarray, assigned: Mapping[int, int], values: Mapping[tuple[int, int], Any],
                      names: Sequence[str]) -> frozenset[str]:
    """Find exactly which normalized field values differ across optimal assignments."""
    from scipy.optimize import linear_sum_assignment

    optimum = sum(worth[row, col] for col, row in assigned.items())
    contested = set()
    for col, name in enumerate(names):
        available = [row for row in range(worth.shape[0]) if (row, col) in values]
        if not available:
            continue
        other = worth.copy()
        if col in assigned:
            value = values[assigned[col], col]
            # Forbid the value, including a second spelling that normalizes to it.
            for row in available:
                if values[row, col] == value:
                    other[row, col] = _NEVER
        else:
            # Force a use of this column if any complete assignment can use it.
            # Compare the resulting assignment on the original, unmodified scores.
            bonus = 1 + 2 * np.abs(worth[worth > _NEVER / 2]).sum()
            other[available, col] += bonus
        rows, columns = linear_sum_assignment(other, maximize=True)
        if col not in assigned and col not in columns:
            continue
        score = worth[rows, columns]
        if (other[rows, columns] > _NEVER / 2).all() and np.isclose(score.sum(), optimum, rtol=0, atol=1e-8):
            contested.add(name)
    return frozenset(contested)


def reading_of(said: str, tools: Mapping[str, type], *, points: Points = point, bars: Bars = _BARS) -> Read | None:
    """The one thing ``said`` asks for, of all that ``tools`` do; None where it asks for none of them, for one of two nobody can
    tell apart, or for something else besides. Not on the event loop: the reader may load."""
    parts = parts_of(said, tools, points=points, bars=bars)
    return parts[0].read if len(parts) == 1 else None


def parts_of(said: str, tools: Mapping[str, type], *, points: Points = point, bars: Bars = _BARS) -> tuple[Part, ...]:
    """Each thing ``said`` asks for, in the order it is said; nothing where it asks for nothing ``tools`` do. Not on the event loop:
    the reader may load."""
    if not said.strip() or len(said) > _LONGEST:
        return ()
    ways = _ways(tools)
    source = action_source(said)
    # Slicing a clause loses the enclosing quotation or withdrawal. Check the
    # final offsets again after any recursive split or extension of a request.
    parts = [part if source.allows(*part.at) else Part(part.at, None) for part in _parts(said, ways, points, bars)]
    asks = {(way.tool, way.action, way.selector): way.asked_for for way in ways}
    # New writing with nowhere named for it to go is for her reply, and no tool is asked for anything.
    kept = tuple(Part(part.at, None) if (read := part.read) is not None and is_writing_no_tool_was_told_of(
        said[slice(*part.at)], [asks[read.tool, read.action, read.selector].get(name, "") for name in read.open]) else part for part in parts)
    return kept if any(part.read is not None for part in kept) or any(part.read is None for part in parts) else ()


def _parts(said: str, ways: Sequence[_Way], points: Points, bars: Bars) -> list[Part]:
    asked = points(said, [*(ASKED + way.wanted.sentence for way in ways), WAITS]) if ways else None
    if not asked:
        return []
    *asked, waits = asked
    source = action_source(said)
    # "Did it ever get saved? Just check it's there": by themselves the last words sound like something nobody asked for. Whatever a
    # few of the words ask for, all of them together ask for as well.
    heard = [way for one, way in zip(asked, ways, strict=True) if one.best()[0] > bars.acts]
    found: list[tuple[float, tuple[int, int], Read | None]] = []
    #: Words that something else is asked for in too, or in some of them.
    contested: set[tuple[int, int]] = set()
    for (sure, *at), way in sorted(zip((one.best() for one in asked), ways, strict=True), key=lambda one: one[0][0], reverse=True):
        if sure <= bars.asks:
            break
        start, end = _without_space(said, *at)
        if not source.allows(start, end):
            continue
        rivals = [index for index, (_, other, _) in enumerate(found) if not apart((start, end), other)]
        has_places = _placed(way, exact_in(said[start:end], held_in(said[start:end])), {}) is not None
        if not has_places and (rivals or not any(way.takes_words(name) for name in way.wanted.takes if name in way.asked_for)):
            # What is exact in it can at best be a part of other words, and that is seen only once they are read.
            continue
        for index in rivals:
            whole = found[index][1]
            if whole[0] <= start and end <= whole[1]:
                contested.add(whole)
            # Two things asked for in the same words, and nobody can tell which.
            if found[index][0] - sure < bars.apart:
                found[index] = (*found[index][:2], None)
        if not rivals:
            words = said[start:end]
            held = held_in(words)
            read = _given_to(way, words, held, exact_in(words, held), sure, points)
            if read is None and not has_places:
                continue
            if read is not None:
                end, read = _as_far_as_it_goes(way, words, start, read, heard, points, bars)
            found.append((sure, (start, end), read if read is None or read.open or sure > bars.acts else None))
    if not found:
        return []
    found = _without_what_is_denied(said, _without_what_waits(found, waits))
    if len(found) == 1 and found[0][1] not in contested and (whole := _with_its_details(said, found[0], ways, heard, points, bars)) is not None:
        return [Part((0, len(said)), whole)]
    parts = [one for _, at, read in found for one in (at in contested and _half_by_half(said, at, heard, points, bars) or (Part(at, read),))]
    for start, end, clause in _said_besides(said, [at for _, at, _ in found]):
        # The same thing may be asked for twice, and its question was answered with the first. "Open Notes" has no verb in it that
        # her grammar sees, so a few words are read too, though they are no part where nothing is asked in them.
        inside = _parts(said[start:end], heard, points, bars)
        parts += [Part((start + part.at[0], start + part.at[1]), part.read) for part in inside]
        if clause and not inside:
            parts.append(Part((start, end), None))
    return _one_told_in_two(said, sorted(parts, key=lambda part: part.at), ways, points)


def _half_by_half(said: str, at: tuple[int, int], ways: Sequence[_Way], points: Points, bars: Bars) -> list[Part]:
    """Two things asked for over the same words, each found in its own half of them: "close this one and open that one". Nothing where
    a half asks for nothing by itself, or both ask for the same."""
    words = said[slice(*at)]
    document = parse(words)
    if document is None:
        return []
    places = {(word.idx, word.idx + len(word)) for word in document if word.pos_ == "CCONJ"}
    places |= {(sentence.start_char, sentence.start_char) for sentence in document.sents if sentence.start}
    for first_ends, second_begins in sorted(places):
        halves = _without_space(words, 0, first_ends), _without_space(words, second_begins, len(words))
        read = [[Part((at[0] + start + part.at[0], at[0] + start + part.at[1]), part.read)
                 for part in _parts(words[start:end], ways, points, bars)] for start, end in halves]
        asked = [part.read for half in read for part in half]
        if all(read) and all(asked) and len({(one.tool, one.action) for one in asked}) > 1:
            return [part for half in read for part in half]
    return []


def _as_far_as_it_goes(way: _Way, words: str, start: int, read: Read, ways: Sequence[_Way], points: Points, bars: Bars) -> tuple[int, Read]:
    """Where the asking for ``read`` ends, and what is read of it there. A later sentence, or a later act in the same breath ("and
    tell me what you think of it"), is something else that is asked where leaving it out changes nothing that was read."""
    document = parse(words)
    if document is None:
        return start + len(words), read
    asks = requested_predicates(document)
    acts = {min(word.i for word in asked_clause(document[act])) for act in sorted(directed_predicates(document))[1:]}
    whole = [one.at for one in exact_in(words, held_in(words))]
    for first in sorted({*acts, *(sentence.start for sentence in document.sents)} - {0}, reverse=True):
        if any(start < document[first].idx < end for start, end in whole):
            continue  # Nothing ends in the middle of a path, whatever verb her grammar sees in it.
        rest = [part.read for part in _parts(words[document[first].idx:], ways, points, bars)]
        while first and document[first - 1].pos_ in ("CCONJ", "PUNCT", "SPACE") and document[first - 1].text not in ".?!":
            first -= 1
        if any(one is not None and (one.tool, one.action) == (read.tool, read.action) and one.given.items() <= read.given.items()
               for one in rest):
            break  # "It isn't there. Could you install it?" asks once, and the asking is at the end.
        if not any(rest) and not any(act >= first for act in asks):
            continue  # Why it is asked, or how things are.
        without = words[:document[first].idx].rstrip()
        held = held_in(without)
        shorter = _given_to(way, without, held, exact_in(without, held), read.sure, points) if without else None
        another = shorter is not None and any(
            one is not None and _asks_for_another(way, words, shorter, one, words[document[first].idx:], points) for one in rest)
        if shorter is None or (not another and (shorter.given, shorter.open) != (read.given, read.open)):
            break
        words, read = without, shorter
    return start + len(words), read


def _asks_for_another(way: _Way, words: str, first: Read, later: Read, said_later: str, points: Points) -> bool:
    """Whether ``said_later``, in ``words``, asks for the same act again and not for more of the first: "draw a fox. Draw an owl".

    Each is whole by itself, they are done to different things, and nothing in the later one stands for what the first named:
    "make it a watercolor" does. What each is done to is still an answer when all of it is read together, where a word that only
    says what sort of thing is wanted is none: "square image. Pixel art: a vending machine"."""
    if (first.tool, first.action) != (way.tool, way.action) or (later.tool, later.action) != (way.tool, way.action):
        return False
    apart = [name for name in way.wanted.needs if first.given.get(name) != later.given.get(name)]
    if first.open or later.open or not apart or stands_for_what_was_named_before(said_later):
        return False
    answers = points(words, [way.asked_for[name] for name in apart]) or []
    begins = words.rindex(said_later)
    for name, answer in zip(apart, answers, strict=False):
        for value, since in ((str(first.given[name]), 0), (str(later.given[name]), begins)):
            at = words.find(value, since)
            if at >= 0 and answer.of(at, at + len(value)) <= 0.0:
                return False
    return bool(answers)


def _one_told_in_two(said: str, parts: list[Part], ways: Sequence[_Way], points: Points) -> list[Part]:
    """Two halves of one request, read together: "I need something square for the flyer. Make it three envelopes on a table"."""
    if len(parts) != 2 or any(part.read is None or part.read.open for part in parts):
        return parts
    first, later = (part.read for part in parts)
    if (first.tool, first.action) != (later.tool, later.action):
        return parts
    way = next(way for way in ways if (way.tool, way.action) == (first.tool, first.action))
    (start, _), (begins, end) = parts[0].at, parts[1].at
    words = said[start:end]
    if _asks_for_another(way, words, first, later, said[begins:end], points):
        return parts
    held = held_in(words)
    whole = _given_to(way, words, held, exact_in(words, held), min(first.sure, later.sure), points)
    kept = whole is not None and not whole.open and later.given.items() <= whole.given.items() and all(
        whole.given.get(name) == one for name, one in first.given.items() if name not in later.given)
    return [Part((start, end), whole)] if kept else parts


def _without_what_waits(found: list[tuple[float, tuple[int, int], Read | None]], waits: Pointed,
                        ) -> list[tuple[float, tuple[int, int], Read | None]]:
    """``found`` with nothing read of a part that waits for something, or may: what it waits for is in its words, or next to them
    with no other part between."""
    worth, *at = waits.best()
    if worth <= -_SURE_OF_NO_WAIT:
        return found
    kept = []
    for sure, (start, end), read in found:
        reach = (max((other[1] for _, other, _ in found if other[1] <= start), default=0),
                 min((other[0] for _, other, _ in found if other[0] >= end), default=at[1]))
        kept.append((sure, (start, end), read if apart(reach, (at[0], at[1])) else None))
    return kept


def _without_what_is_denied(said: str, found: list[tuple[float, tuple[int, int], Read | None]],
                            ) -> list[tuple[float, tuple[int, int], Read | None]]:
    """``found`` with nothing read of a part the grammar calls an act she is told to leave out.

    The reader was taught that forbidding is not asking. This is a second look that does not rest on what it learned, since an act
    done after "don't" is worse than one left undone. Where what is denied takes another act, as in "don't forget to close it" and
    "don't try to close it", which of the two it is lies in what the verb means, so that is left to the reader."""
    document = parse(said)
    denied = [index for index in (denied_predicates(document) if document is not None else ())
              if not any(child.dep_ in ("xcomp", "ccomp") for child in document[index].children)]
    if not denied:
        return found
    asked = directed_predicates(document)

    def holds(acts: Iterable[int], at: tuple[int, int]) -> bool:
        return any(not apart((document[index].idx, document[index].idx + len(document[index])), at) for index in acts)

    return [(sure, at, None if holds(denied, at) and not holds(asked, at) else read) for sure, at, read in found]


def _with_its_details(said: str, found: tuple[float, tuple[int, int], Read | None], ways: Sequence[_Way], heard: Sequence[_Way],
                      points: Points, bars: Bars) -> Read | None:
    """The one thing asked for, read from all that was said, where what stands beside it only gives it more: "Give it 12 seconds".
    "Draw an owl in watercolor" gives a fox drawn before it nothing."""
    sure, at, read = found
    if read is None or at == (0, len(said)):
        return read
    way = next(way for way in ways if (way.tool, way.selector, way.action) == (read.tool, read.selector, read.action))
    held = held_in(said)
    whole = _given_to(way, said, held, exact_in(said, held), sure, points)
    more = whole is not None and len(whole.given) > len(read.given) and all(whole.given.get(name) == one for name, one in read.given.items())
    if not more or any(part.read is not None and _asks_for_another(way, said, read, part.read, said[start:end], points)
                       for start, end, _ in _said_besides(said, [at]) for part in _parts(said[start:end], heard, points, bars)):
        return None
    return whole


def _said_besides(said: str, parts: Sequence[tuple[int, int]]) -> Iterable[tuple[int, int, bool]]:
    """Each stretch between and around ``parts``, without what only joins it on, and whether it is a clause."""
    document = parse(said) or ()
    edges = [0, *(edge for at in sorted(parts) for edge in at), len(said)]
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        words = [word for word in document if word.idx >= start and word.idx + len(word) <= end]
        says = [word.pos_ not in ("PUNCT", "SPACE", "CCONJ") for word in words]
        clause = any(word.pos_ in ("VERB", "AUX") for word in words)
        if clause or sum(says) > 1:
            first, last = words[says.index(True)], words[len(says) - 1 - says[::-1].index(True)]
            closing = said[last.idx + len(last):end]
            yield first.idx, last.idx + len(last) + len(closing) - len(closing.lstrip(".?!")), clause


def waits_for_nothing(said: str, *, points: Points = point) -> bool:
    """Whether the reader is sure that what ``said`` asks for can be done now. "When you get a moment" and "if you don't mind" are
    put the way a condition is, and are none. Never so where there is no reader to ask."""
    read = points(said, [WAITS])
    return read is not None and read[0].best()[0] <= -_SURE_OF_NO_WAIT


def _without_space(said: str, start: int, end: int) -> tuple[int, int]:
    words = said[start:end]
    return start + len(words) - len(words.lstrip()), end - len(words) + len(words.rstrip())


def _given_to(way: _Way, said: str, held: Sequence[Held], exact: Sequence[Held], sure: float, points: Points) -> Read | None:
    few = {name: ways for name, ways in one_of_few(way.form).items() if name in way.wanted.takes}
    names = [name for name in way.wanted.takes if name not in few]
    choices = [(name, value, sentence) for name, ways in few.items() for value, sentence in ways.items()]
    pointed = points(said, [*(way.asked_for[name] for name in names), *(ASKED + sentence for _, _, sentence in choices), WAITS])
    if pointed is None or pointed.pop().best()[0] > 0.0:
        return None
    answers = dict(zip(names, pointed, strict=False))
    given, sized = way.sizes(said)
    if sized is not None:
        exact = [one for one in exact if apart(one.at, sized)]
    separate = _separate_units(way, said, exact, answers, given)
    if separate is None:
        return None
    if separate:
        exact = [one for one in exact if all(apart(one.at, span) for span in separate)]
    digest = hashlib.sha256(said.encode()).hexdigest()
    local = [one for one in held if one.utterance_digest == digest]
    placed = _placed(way, exact, answers, occupied=given if separate else (), held=local, said=said)
    if placed is None or placed.exact.keys() & given.keys():
        return None
    given |= {name: way.as_the_input(name, one) for name, one in placed.exact.items() if name not in placed.ambiguous}
    chosen: dict[str, float] = {}
    for (name, value, _), one in zip(choices, pointed[len(names):], strict=True):
        if (worth := one.best()[0]) > max(0.0, chosen.get(name, 0.0)):
            given[name], chosen[name] = value, worth
    taken = separate + [_number_span(way, name, one, said) for name, one in placed.exact.items()]
    if sized:
        taken.append(sized)
    available = {name: point for name, point in answers.items() if name not in placed.ambiguous}
    unresolved = [name for name in names if name in placed.ambiguous]
    unclear = unresolved + _pointed_at(way, said, held, available, given, taken)
    if any(all(apart(one.at, at) for at in taken) for one in exact):
        # Something exact was said that is no input and no part of one, so something that was said has not been read.
        return None
    lacks = [name for name in way.wanted.needs if name not in given and name not in unclear]
    return Read(way.tool, way.selector, way.action, given, (*lacks, *unclear), sure)


def _number_span(way: _Way, name: str, one: Held, said: str) -> tuple[int, int]:
    """Reserve a directly addressed number and its contiguous nominal label."""
    if (one.sort != "number" or one.measure is not None or not one.role_label
            or number_role(way.asked_for[name]) != one.role_label):
        return one.at
    document = parse(said)
    for word in document or ():
        if word.idx != one.at[0] or word.dep_ not in {"appos", "nummod"}:
            continue
        head = _number_role_head(word, word.head)
        if head.pos_ != "NOUN" or _role_label(head, unit_at=word.i) != one.role_label:
            continue
        words = sorted((*_role_words(head, unit_at=word.i), word), key=lambda token: token.i)
        if len(words) == words[-1].i - words[0].i + 1:
            return words[0].idx, max(one.at[1], words[-1].idx + len(words[-1]))
    return one.at


def _pointed_at(way: _Way, said: str, held: Sequence[Held], answers: Mapping[str, Pointed], given: dict[str, Any],
                taken: list[tuple[int, int]]) -> list[str]:
    """Give each input that is still open the words that answer its question best, the surest first and no word twice. The
    inputs that were answered with something that cannot be made out."""
    unclear: list[str] = []
    waiting = answers.keys() - given.keys()
    options = getattr(way.form, "literal_option_inventory", {})
    formal = tuple(quantities(said))
    while waiting:
        # Words another input has taken answer nothing else, so what is left is looked at again each time.
        (worth, start, end), name = max((answers[name].best(taken), name) for name in waiting)
        if worth <= 0.0:
            break
        waiting.discard(name)
        # A piece of a word is marked from the space before it.
        words = said[start:end].strip()
        start = said.index(words, start)
        at = (start, start + len(words))
        kinds = _kinds(way.form.model_fields[name])
        if {int, float} & kinds and any(not apart(at, item.source) for item in formal):
            # The exact placement step owns whole formulas. A later pointer
            # cannot salvage a digit or fraction from a rejected formula.
            unclear.append(name)
            taken.append(at)
            continue
        amount = an_amount(words, at, held) if {int, float} & kinds else None
        meant = named_values(words) if dict in kinds else of_the_options(words, options.get(name, ()))
        evidence = amount or (None if meant is None else Held(meant, "words", "words", "what was said", at))
        value = way.as_the_input(name, evidence) if evidence is not None else None
        if value is None or (way.names_a_thing(name) and only_described(said, at)):
            unclear.append(name)
        else:
            given[name] = value
        taken.append(at)
    return unclear


def _kinds(info: Any) -> set[Any]:
    takes = {info.annotation, *get_args(info.annotation)}
    return takes | {get_origin(one) for one in takes}


def tools_that_say(registrations: Iterable[tuple[str, Any]]) -> dict[str, type]:
    """Of the abilities registered, those whose form says what is wanted of it, by name."""
    from core.cognition.invoking_herself import form_of

    return {name: form for name, one in registrations if (form := form_of(one)) is not None and getattr(form, "wanted", None)}
