"""What each input of an ability is, worked out from what she was told and what she has found. Her model has no part in it.

Skill inputs, the steps of a plan, what is tried again and her tool loops each had her model write what an ability was to
be given, since nothing else of hers could say. It can write what nobody said, and put what was said in the wrong place.
Bryan, 30 November 2026: "I wonder if it's the model trying to be/use the tool when it should be the body."

It is worked out in four steps:

1. What she has (``held_in``, ``found``). An address, a path, what is quoted and a number are taken out of the words
   exactly, and what is asked about is taken from their grammar. What another ability gave is taken as it was given. Each
   is kept with where it came from and the part it plays there: in "move a to b", what is moved, and what it is moved to.
2. What can go where. Each input's own type and limits, in the ability's form, say which of these it could be.
3. Which goes where. The part each plays is put as what it would answer: in "move a to b", "the file path to move", and
   "the file path to move it to". Her encoder says how near that is to what each input is for, beside how near everyday
   thoughts come to it (what_fits.py). That tells one sort of thing from another, and hardly tells two of one sort
   apart. Where each of two could go where the other does, which goes where is read by her reader of what follows from
   what was said, and learned from other subjects where that reader is not there (which_goes_where.py). All of them are
   placed together, and no words are used twice. One is given only where competing assignments of values and spans
   come to clearly less (``AHEAD``). Of two readings of one thing, the one that leaves out less of what was said is taken, but
   nothing is added to a name. One of a set is the one an act asked of her names, or the one a question put to her is
   clearly nearest by what each does, of those the inputs given are for (``_one_of``).
4. What is left. An input an ability cannot do without, and that this does not settle, is left open with why. A question
   is not its own answer. "Install what you need" was as near the name of a package as "numpy" was. A query-taking
   lookup can receive the question. A role that needs its answer remains open (``to_find_out``).

What came from outside, such as a page's words or somebody's message, can be what is looked up and never what is done.
A page could name a file for her to delete, or somebody for her to write to. So it fills an input only of what finds
things out. For anything else it is put aside before anything is placed. As one of those placed it could still have
moved what she was told to the wrong input.

Nothing here chooses an ability, runs one, or gives a yes or no that a form leaves to whoever asks. What an ability says
is for her own words is hers to word, unless somebody said what it is to be.

Measured 2 December 2026 (tools/measure_what_each_input_is.py), with the bars settled on SETTLED_ON alone: of its 32,
30 exact, 2 short and none wrong, where it had been 22, 10 and none. Of the 32 held out, 19, 12 and 1, where it had been
9, 20 and 3. Of 52 written blind that day before any of this was changed, 24, 22 and 6, where it had been 21, 24 and 7.
HELD_OUT was read case by case while this was worked on, so the blind set is the one to go by, and there it did little
better: three more exact and one fewer wrong. Her readers run on the GPU and do not give exactly the same figures each
time, and one of the 52 sits on a bar: of four runs, one gave 24, 21 and 7. Only its counts were read, after every change. Twice its wrong ones rose,
and that sent the change back to be looked at on the other two, where what was done about it was decided; so it is not
wholly blind either. What none of this does yet: a clause still goes in an input for a name ("an
alert saying ...", read as a sound); an act asked in other words than any of a set's names is left to be asked about;
what is on disk is not read to tell where a file is from and where it is going, since none of the paths measured on are
there; a word that stands for a thing said before ("install it") is not read as that thing.
"""
from __future__ import annotations

import enum
import hashlib
import logging
import math
import re
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import TYPE_CHECKING, Annotated, Any, Literal, get_args, get_origin

import numpy as np

from core.engineering.units import QuantityInput, UnitMagnitude
from core.language.english_grammar import LARGE, PARSER, UNIVERSAL, fronted_preposition, held as grammar_is_loaded, parse
from core.language.named_paths import trim_sentence_punctuation
from core.language.stated_window import stretch_named
from core.language.what_she_is_asked_to_do import (
    denied_predicates,
    directed_predicates,
    requested_predicates,
    the_acts_asked_of_her,
    the_questions_put_to_her,
    the_verbs_asked_of_her,
)
from core.language.words_of_the_language import is_a_word
from core.learning.semantic_argument_optimization import (
    ArgumentOptimizationIncompleteError,
    solve_factored_binary_assignment,
)
from core.runtime.app_target_resolution import is_an_app_bundle
from core.runtime.argument_types import (
    ArgumentRole,
    ArgumentType,
    ArtifactSubject,
    ClauseContent,
    CommandOperand,
    CommandOutcome,
    HowFarBack,
    InquiryContent,
    IntervalEndpoint,
    IntervalSource,
    LiteralAction,
    OperationField,
    OperationObservation,
    OperationPayload,
    OptionArguments,
    PrepositionalOperand,
    RelativeQuantity,
    SequenceComponent,
    UnresolvedEndpoint,
    operation_argument_contracts,
)
from core.runtime.evidence_ancestry import MODEL_ROOT, UNKNOWN_ROOT
from core.runtime.named_referents import name_key
from core.runtime.pending_arguments import PendingArguments

if TYPE_CHECKING:
    from core.cognition.semantic_argument_options import ComputedArgument, OperationEffectEvidence
    from core.learning.semantic_program_ir import SemanticProgramIR

__all__ = ["AHEAD", "FITS", "FITS_HER_WORDS", "ArgumentComputations", "ArgumentExpression", "Held", "Inputs",
           "InquiryQualifierObservation", "InquiryQualifierRole", "ReferenceFrame", "ReferenceObservation",
           "found", "held_in", "what_each_input_is"]

logger = logging.getLogger("Aura.Cognition.WhatEachInputIs")

#: How near, in deviations of everyday thoughts, the part something plays must be to what an input is for; and how much
#: less every other way of placing them all must come to. Settled on SETTLED_ON alone (tests/fixtures/inputs_to_work_out.py),
#: with FITS_HER_WORDS, 2 December 2026: fewest wrong, then most exact, then the highest bars, came to 30 exact, 2 short
#: and none wrong. On 1 December, before what is above was changed, they were 5.0 and 0.5.
FITS, AHEAD = 4.75, 0.25
#: How near the part quoted words play must be to an input for her own words, where they are the only words quoted and it
#: is the only such input. Those take nothing but what somebody quoted, so what they could be is settled before the part
#: is read.
FITS_HER_WORDS = 3.5

#: What can be told from how it is written, in the order it is looked for. What is found first is not looked in again.
_WRITTEN: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("quoted words", re.compile(r"""`([^`]+)`|"([^"]+)"|“([^”]+)”|(?<!\w)'([^']+)'(?!\w)|‘([^’]+)’""")),
    ("web address", re.compile(r"""https?://[^\s<>"'\]})]+""", re.IGNORECASE)),
    ("email address", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("file path", re.compile(r"(?<![\w/])(?:~|\.{1,2})?/(?:[\w.@%+-]+/?)+")),
    ("number", re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.]*\w)")),
)


@dataclass(frozen=True, slots=True)
class ReferenceObservation:
    """One recorded entity a turn can refer to again."""

    identity: str
    kind: ArgumentType
    value: str
    principal: str
    session: str
    observed_at: float
    roots: frozenset[str]
    valid_until: float | None = None
    outside: bool = False
    #: A source interface relation supplied by the caller's observation.
    inquiry_predicate: str = ""
    #: The spoken adjunct relation this source accepts, when it is a locator.
    inquiry_preposition: str = ""


class InquiryQualifierRole(enum.StrEnum):
    TOPIC = "topic"
    LOOKUP_SOURCE = "lookup_source"


@dataclass(frozen=True, slots=True)
class InquiryQualifierObservation:
    """An independently settled attachment in a particular inquiry."""

    utterance_digest: str
    qualifier_span: tuple[int, int]
    role: InquiryQualifierRole
    principal: str
    session: str
    observed_at: float
    roots: frozenset[str]
    outside: bool = False


@dataclass(frozen=True, slots=True)
class ReferenceFrame:
    """The caller's authenticated scope and the observed entities available in it."""

    principal: str
    session: str
    admitted_at: float
    observations: tuple[ReferenceObservation, ...]
    inquiry_qualifiers: tuple[InquiryQualifierObservation, ...] = ()

    def resolve_inquiry_qualifier(
        self, digest: str, span: tuple[int, int],
    ) -> InquiryQualifierObservation | None:
        """Apply the latest scoped observation only to its original words."""
        if not self.principal or not self.session or not math.isfinite(self.admitted_at):
            return None
        admissible = [one for one in self.inquiry_qualifiers
                      if one.utterance_digest == digest and one.qualifier_span == span
                      and (one.principal, one.session) == (self.principal, self.session)
                      and 0 < one.observed_at <= self.admitted_at and isinstance(one.role, InquiryQualifierRole)
                      and one.roots and not one.outside and not one.roots & {MODEL_ROOT, UNKNOWN_ROOT}]
        latest = max((one.observed_at for one in admissible), default=0.0)
        current = [one for one in admissible if one.observed_at == latest]
        return current[0] if len({one.role for one in current}) == 1 else None

    def _current(self, kind: ArgumentType, *, finds_out: bool) -> dict[tuple[str, str, str, str], ReferenceObservation]:
        if not self.principal or not self.session or not math.isfinite(self.admitted_at):
            return {}
        latest: dict[str, list[ReferenceObservation]] = {}
        for item in self.observations:
            if (item.kind is not kind or (item.principal, item.session) != (self.principal, self.session)
                    or not item.identity or not item.roots or item.roots & {MODEL_ROOT, UNKNOWN_ROOT}
                    or not 0 < item.observed_at <= self.admitted_at):
                continue
            previous = latest.get(item.identity)
            if not previous or item.observed_at > previous[0].observed_at:
                latest[item.identity] = [item]
            elif item.observed_at == previous[0].observed_at:
                previous.append(item)
        # Settle which revision is current before checking what it can do.
        # A newer observation can close an old binding even when its source
        # is only admissible for reading. Expiry also leaves a gap.
        current: dict[tuple[str, str, str, str], ReferenceObservation] = {}
        for revision in latest.values():
            valid = [item for item in revision if item.valid_until is None or (
                math.isfinite(item.valid_until) and self.admitted_at < item.valid_until
            )]
            if not finds_out and len({item.value for item in valid}) > 1:
                # Selecting a spelling from the request cannot settle a
                # contradiction in the evidence about this identity.
                continue
            for item in valid:
                identity = (item.identity, item.value, item.inquiry_predicate, item.inquiry_preposition)
                if not finds_out and item.outside:
                    continue
                previous = current.get(identity)
                if previous is None or (previous.outside and not item.outside):
                    current[identity] = item
        return current

    def resolve(self, kind: ArgumentType, *, finds_out: bool) -> ReferenceObservation | None:
        matching = self._current(kind, finds_out=finds_out)
        return next(iter(matching.values())) if len(matching) == 1 else None

    def resolve_named(self, kind: ArgumentType, name: str, *, finds_out: bool = False) -> ReferenceObservation | None:
        """Resolve a label against a scoped type inventory, preserving its identity."""
        def key(value: str) -> str:
            if not isinstance(value, str):
                return ""
            if kind is ArgumentType.PYTHON_DISTRIBUTION:
                from packaging.utils import InvalidName, canonicalize_name

                try:
                    return canonicalize_name(value, validate=True)
                except InvalidName:
                    return ""
            return name_key(value) if kind in (
                ArgumentType.ENTITY_NAME, ArgumentType.INQUIRY_SOURCE,
            ) else value

        named = key(name)
        if not named:
            return None
        matches = [one for one in self._current(kind, finds_out=finds_out).values() if key(one.value) == named]
        return matches[0] if len(matches) == 1 else None

    def resolve_inquiry_source(self, name: str, predicate: str, preposition: str = "") -> ReferenceObservation | None:
        """Match a named source's observed inquiry relation in the current scope."""
        candidates = self._current(ArgumentType.INQUIRY_SOURCE, finds_out=False).values()
        matching = [item for item in candidates if name_key(item.value) == name_key(name)]
        if len({item.identity for item in matching}) != 1:
            return None
        return next((item for item in matching if (item.inquiry_predicate, item.inquiry_preposition)
                     == (predicate, preposition)), None)


@dataclass(frozen=True, slots=True)
class ArgumentExpression:
    """One observed program over a span of a request."""

    character_span: tuple[int, int]
    source_token_ids: tuple[int, ...]
    offset_mapping: tuple[tuple[int, int], ...]
    program: SemanticProgramIR
    result_group: str | None = None


@dataclass(frozen=True, slots=True)
class ArgumentComputations:
    """Checked expressions from the request, within the caller's current custody."""

    source: str
    scope: tuple[str, ...]
    tick: int
    expressions: tuple[ArgumentExpression, ...] = ()
    arithmetic_spans: tuple[tuple[int, int], ...] = ()
    mathematical_spans: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Held:
    """Something she has that an input could be: what it is, what sort of thing, the part it plays where it came from,
    and where that was."""

    value: Any
    sort: str
    part: str
    source: str
    #: Where in the words it was; None for what an ability gave.
    at: tuple[int, int] | None = None
    #: The part it plays, with what is done and what sort of thing it is left out: "the thing to do it to".
    plainly: str = ""
    #: Whether it is a question, whose answer is still to be found out.
    asks: bool = False
    #: Whether it came from outside, such as a page's words or a message: anybody's, and not hers or who asked her.
    outside: bool = False
    #: The grammar supplied a singular reference. Its words are never a value.
    reference: bool = False
    antecedent: ReferenceObservation | None = None
    measure: UnitMagnitude | None = None
    computation: ComputedArgument | None = None
    utterance_digest: str = ""
    role_label: str = ""
    role_designation: str = ""
    address_only: bool = False
    result_group: str | None = None
    component_index: int | None = None
    component_spans: tuple[tuple[int, int], ...] = ()
    inquiry_source: ReferenceObservation | None = None
    inquiry_qualifier: InquiryQualifierObservation | None = None
    clause_content: ClauseContent | PrepositionalOperand | None = None
    clause_at: int | None = None
    interval_endpoint: IntervalEndpoint | None = None
    #: Full grammatical construction, when a checked relation supplies a narrower value.
    construction_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class Inputs:
    """What an ability is to be given: each input and where it came from; what is for her own words; and what it cannot
    do without that is still open, with why."""

    given: dict[str, Any] = field(default_factory=dict)
    came_from: dict[str, Held] = field(default_factory=dict)
    hers_to_word: tuple[str, ...] = ()
    open: dict[str, str] = field(default_factory=dict)
    #: Each question whose answer an input is, for what only finds things out to be given first.
    to_find_out: dict[str, Held] = field(default_factory=dict)
    unresolved_references: dict[str, Held] = field(default_factory=dict)
    assignment_complete: bool = True

    @property
    def ready(self) -> bool:
        return self.assignment_complete and not self.open


# ── 1. what she has ───────────────────────────────────────────────────────────

#: What a part of a sentence is joined to it by, where it says more about one thing: "a kite" and "red", "line" and "ten".
_OF_ONE_THING = frozenset({"compound", "amod", "nummod", "nmod", "appos", "poss", "npadvmod", "det", "quantmod"})
_ASKED_ABOUT = frozenset({"dobj", "pobj", "attr", "oprd", "obj"})
#: What a sentence is about, where it does what the sentence says or has it done to it: "Sam" in "Sam wants to know".
_WHO_DOES = frozenset({"nsubj", "nsubjpass"})
_ASKS_WITH = frozenset({"WP", "WRB", "WDT", "WP$"})
#: What stands in the words for each thing written there. With "the", it can only be a thing. A name was read as one with
#: the word before it: of "move Thing to Thing", "Move Thing" was taken for a name, and nothing was left to be done.
_STANDS_IN, _ITSELF = "the thing", "thing"
#: What a sentence with no verb at its root is read again after, as something she is asked to do. "Please" left
#: "Book Elena with Dr Osei" one name, and "substitute" a word of "substitute honey".
_ASKED_AS = "You should "
#: The part a sentence that is itself a question plays, put as what it would answer.
_A_QUESTION = "the question to answer"


def _written_in(said: str) -> list[tuple[str, str, int, int]]:
    """What can be told from how it is written: the sort, what it is, and where it begins and ends."""
    out: list[tuple[str, str, int, int]] = []
    for sort, pattern in _WRITTEN:
        for match in pattern.finditer(said):
            start, end = match.span()
            value = next((one for one in match.groups() if one is not None), match.group(0))
            if sort not in ("quoted words", "number"):
                value = trim_sentence_punctuation(value)
                end = start + len(value)
            if value.strip() and not any(start < other_end and other < end for _s, _v, other, other_end in out):
                out.append((sort, value, start, end))
    return sorted(out, key=lambda one: one[2])



def has_argument_literal(said: str, kind: ArgumentType) -> bool:
    """Check whether the utterance supplied a literal of the required kind."""
    return any(_has_the_semantic_type(Held(value, sort, sort, "what was said"), kind)
               for sort, value, _, _ in _written_in(said))


def literals_under_denial(said: str) -> frozenset[str]:
    """Find literals governed by a denied act in the user's own request."""
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None:
        return frozenset()
    denied = denied_predicates(document)
    if not denied:
        return frozenset()
    excluded = set()
    for token in document:
        index = begins.get(token.idx - ahead)
        if index is None:
            continue
        owner = next((word for word in token.ancestors if word.pos_ in {"VERB", "AUX"}), None)
        if owner is not None and owner.i in denied:
            excluded.add(written[index][1])
    return frozenset(excluded)


def pending_argument_clause(said: str) -> str | None:
    """Locate a single request followed by statements about the speaker.

    The excerpt can establish an input gap only. A binding for the excerpt
    cannot authorize an effect for the complete utterance.
    """
    written = _written_in(said)
    document, ahead = _read_as_asked(_in_plain_words(said, written)[0])
    sentences = tuple(document.sents) if document is not None else ()
    if not sentences:
        return None
    first, *rest = sentences
    requested = requested_predicates(document)
    if len(requested) != 1 or next(iter(requested)) not in range(first.start, first.end):
        return None
    if rest:
        if any(not any(word.dep_ == "nsubj" and "1" in word.morph.get("Person")
                       for word in sentence.root.children) for sentence in rest):
            return None
        end = _back(written, first.end_char - ahead)
    else:
        root = first.root
        if requested != {root.i}:
            return None
        reports = [word for word in root.children if word.dep_ == "conj" and word.pos_ == "VERB"]
        links = [word for word in root.children if word.dep_ == "cc" and word.pos_ == "CCONJ"]
        if len(reports) != 1 or len(links) != 1:
            return None
        report, = reports
        link, = links
        if not root.i < link.i < report.i:
            return None
        report_terms = {word.i for word in report.subtree if not word.is_punct}
        if report_terms != {word.i for word in first if word.i > link.i and not word.is_punct}:
            return None
        if not (any(word.dep_ == "nsubj" and "1" in word.morph.get("Person") for word in report.children)
                and any(word.dep_ == "neg" for word in report.children)
                and any(word.dep_ in {"iobj", "dative"} and "2" in word.morph.get("Person")
                        for word in report.children)):
            return None
        if any(word.pos_ in {"VERB", "AUX"} and word != report and word.dep_ != "aux" for word in report.subtree):
            return None
        end = _back(written, link.idx - ahead)
    if any(stop > end for _, _, _, stop in written):
        return None
    return said[:end].rstrip(" ,")


def unresolved_endpoint_request(form: Any, said: str) -> tuple[str, str] | None:
    """Find a directed endpoint request whose type is known but whose address is absent."""
    contracts = [
        (name, entry) for name, info in form.model_fields.items() for entry in _argument_metadata(info)
        if isinstance(entry, UnresolvedEndpoint)
    ]
    if not contracts or _written_in(said):
        return None
    document, ahead = _read_as_asked(said)
    first = _closed_endpoint_request(document, contracts) or _addressless_protocol_request(form, document, contracts)
    if first is not None:
        return first
    predicates = {entry.predicate for _, entry in contracts}
    if document is None or not document:
        return None
    directed = {document[index].lemma_.casefold() for index in requested_predicates(document)}
    leading = next((word.text.casefold() for word in document if word.idx >= ahead and not word.is_space), "")
    instrument = getattr(form, "operation_endpoint_instrument", None)
    if instrument:
        predicates.add(instrument[0])
    if not predicates.intersection(directed | {leading}):
        return None
    for grammar in (LARGE, UNIVERSAL):
        document, _ = _read_as_asked(said, grammar=grammar)
        if result := _closed_endpoint_request(document, contracts) or _addressless_protocol_request(form, document, contracts):
            return result
    return None


def _addressless_protocol_request(
    form: Any, document: Any, contracts: Sequence[tuple[str, UnresolvedEndpoint]],
) -> tuple[str, str] | None:
    """Recognize a declared protocol request whose operation and address remain open."""
    protocol = str(getattr(form, "operation_protocol", "")).casefold()
    if not protocol or document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    selectors = _operation_selectors(form.model_fields)
    labels = {role.label for name in selectors for role in _argument_metadata(form.model_fields[name])
              if isinstance(role, ArgumentRole)}
    fields = {name for name, _ in contracts}
    if len(fields) != 1:
        return None
    instrument = _endpoint_instrument(form, root, labels, {protocol}, {rule.resource for _, rule in contracts})
    if instrument is not None:
        return instrument[0], next(iter(fields))
    if root.lemma_ not in getattr(form, "operation_carriers", ()) or requested_predicates(document) != {root.i}:
        return None
    nouns = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.lemma_ in labels]
    if len(nouns) != 1:
        return None
    noun, = nouns
    modifiers = [word for word in noun.children if word.dep_ in {"compound", "amod"}
                 and word.text.casefold() == protocol and not tuple(word.children)]
    if len(modifiers) != 1:
        return None
    absent = [(edge, word) for owner in (root, noun) for edge in owner.children
              if edge.dep_ == "prep" and edge.lemma_ == "without"
              for word in edge.children if word.dep_ == "pobj"
              and any(rule.resource == word.lemma_ for _, rule in contracts)]
    if len(absent) > 1:
        return None
    covered = {root.i, noun.i, modifiers[0].i}
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if absent:
        (relation, endpoint), = absent
        covered.update((relation.i, endpoint.i))
        covered.update(word.i for word in root.children if word.dep_ == "advmod" and word.lemma_ == "yet"
                       and word.i == endpoint.right_edge.i + 1 and not tuple(word.children))
    covered.update(word.i for word in document if word.head.i in covered and word.dep_ == "det"
                   and "Art" in word.morph.get("PronType"))
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in document):
        return None
    return noun.lemma_, next(iter(fields))


def _endpoint_instrument(
    form: Any, root: Any, labels: Collection[str], markers: Collection[str], resources: Collection[str],
) -> tuple[str, str] | None:
    """Prove a transport instrument and account for its whole addressed act."""
    instrument = getattr(form, "operation_endpoint_instrument", None)
    if (not instrument or instrument[0] != root.lemma_
            or requested_predicates(root.doc) != {root.i}):
        return None
    objects = [(word, set(word.subtree), root) for word in root.children
               if word.dep_ in {"dobj", "obj"} and word.pos_ in {"NOUN", "PROPN"}]
    # A catalogued endpoint noun can receive a verbal parse after an unusual
    # nominal label. Recover only the noun and its adjacent nominal modifier,
    # with an explicit instrument. This reading can only ask for an address.
    for word in root.children:
        if word.dep_ != "ccomp" or word.text.casefold() not in resources or word.tag_ not in {"VB", "VBP"}:
            continue
        modifiers = [part for part in word.children if part.dep_ in {"nsubj", "compound"} and part.i + 1 == word.i]
        if len(modifiers) == 1:
            modifier, = modifiers
            if modifier.pos_ in {"NOUN", "PROPN", "DET"}:
                articles = {part for part in word.children if part.dep_ == "det" and "Art" in part.morph.get("PronType")}
                objects.append((word, {word, *modifier.subtree, *articles}, word))
    readings = []
    for entity, nominal, owner in objects:
        if any(part != entity and part.dep_ not in {"nsubj", "det", "amod", "compound"} for part in nominal):
            continue
        for edge in dict.fromkeys((*root.children, *owner.children)):
            if edge.dep_ != "prep" or edge.lemma_ != instrument[1]:
                continue
            for noun in edge.children:
                if noun.dep_ != "pobj" or noun.lemma_ not in labels:
                    continue
                found = [part for part in noun.children if part.dep_ in {"compound", "amod"}
                         and part.text.casefold() in markers and not tuple(part.children)]
                if len(found) != 1:
                    continue
                marker, = found
                articles = {part for part in noun.children if part.dep_ == "det" and "Art" in part.morph.get("PronType")}
                covered = {root, edge, noun, marker, *nominal, *articles}
                covered.update(part for part in root.children if part.dep_ in {"nsubj", "aux", "intj"})
                if all(part in covered or part.is_punct or part.is_space for part in root.sent):
                    readings.append((noun.lemma_, marker.text.casefold()))
    return readings[0] if len(readings) == 1 else None


def _closed_endpoint_request(
    document: Any, contracts: Sequence[tuple[str, UnresolvedEndpoint]],
) -> tuple[str, str] | None:
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if requested_predicates(document) != {root.i}:
        return None
    nouns = [word for word in root.children if word.dep_ in {"obj", "dobj"} and word.pos_ in {"NOUN", "PROPN"}]
    if len(nouns) != 1:
        return None
    noun, = nouns
    nominal = set(noun.subtree)
    if any(word != noun and not word.is_punct and word.dep_ not in {"det", "compound", "amod", "nummod"}
           and not (word.dep_ == "npadvmod" and word.pos_ in {"NOUN", "PROPN"} and word.head.tag_ == "VBG"
                    and word.head.dep_ in {"compound", "amod"} and word.head.head == noun)
           for word in nominal):
        return None
    covered = {root, *nominal}
    covered.update(word for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    for edge in root.children:
        if edge.lemma_ != "for" or edge.dep_ not in {"prep", "dative"}:
            continue
        beneficiaries = tuple(edge.children)
        if (len(beneficiaries) == 1 and beneficiaries[0].dep_ == "pobj" and beneficiaries[0].pos_ == "PRON"
                and "1" in beneficiaries[0].morph.get("Person") and not tuple(beneficiaries[0].children)):
            covered.update((edge, beneficiaries[0]))
    if any(word not in covered and not (word.is_punct or word.is_space) for word in document):
        return None
    bindings = {(entry.predicate, name) for name, entry in contracts
                if entry.predicate == root.lemma_.casefold() and entry.resource == noun.lemma_.casefold()}
    return next(iter(bindings)) if len(bindings) == 1 else None


def unresolved_transport_request(said: str, predicates: Collection[str]) -> PendingArguments | None:
    """Keep a directed resource reference where no capability established its transport."""
    if not predicates or _written_in(said):
        return None
    document, ahead = _read_as_asked(said)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    operation = root.lemma_.casefold()
    if (operation not in predicates or requested_predicates(document) != {root.i}
            or the_verbs_asked_of_her(document.text) != [operation]):
        return None

    objects = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
    if len(objects) != 1:
        return None
    target, = objects
    nominal = tuple(target.subtree)
    if target.pos_ != "NOUN" or any(
        word != target and word.dep_ not in {"det", "compound", "amod", "nummod"} for word in nominal
    ):
        return None
    start, end = nominal[0].idx - ahead, nominal[-1].idx + len(nominal[-1].text) - ahead
    if start < 0 or not 0 < end - start <= 160:
        return None
    held = {root.i, *(word.i for word in nominal)}
    held.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    for prep in root.children:
        # A speaker beneficiary belongs to the request, not to the named target.
        if prep.dep_ != "prep" or prep.lemma_ != "for":
            continue
        one = tuple(prep.children)
        if len(one) == 1 and one[0].dep_ == "pobj" and one[0].pos_ == "PRON" and "1" in one[0].morph.get("Person"):
            held.update((prep.i, one[0].i))
    if any(token.i not in held and not (token.is_space or token.is_punct) for token in document if token.idx >= ahead):
        return None
    return PendingArguments(
        operation, {"target_reference": said[start:end]}, frozenset({"transport", "endpoint"}),
        "How should Aura reach that resource, and what address should she use?",
    )


def _in_plain_words(said: str, written: Sequence[tuple[str, str, int, int]]) -> tuple[str, dict[int, int]]:
    """``said`` with each thing written there as words its grammar can be read round, and where each one's own word now
    begins. A number is left as it is."""
    out, at, begins = [], 0, {}
    for number, (sort, value, start, end) in enumerate(written):
        out.append(said[at:start])
        begins[sum(map(len, out)) + (0 if sort == "number" else len(_STANDS_IN) - len(_ITSELF))] = number
        out.append(value if sort == "number" else _STANDS_IN)
        at = end
    return "".join([*out, said[at:]]), begins


def _back(written: Sequence[tuple[str, str, int, int]], at: int) -> int:
    """Where in what was said a place in its plain words is. Inside what stands for a thing, it is where that begins."""
    ahead = 0
    for sort, value, start, end in written:
        here, stands = start + ahead, len(value) if sort == "number" else len(_STANDS_IN)
        if at <= here:
            break
        if at < here + stands:
            return start
        ahead += stands - (end - start)
    return at - ahead


def _whose(token: Any) -> tuple[Any, list[Any]]:
    """The word a word says more about, and those between that say what it is one of."""
    top, of_one = token, []
    # By their places: each time a word is asked for its head it gives another object, so none is ever the same one.
    while top.dep_ in _OF_ONE_THING and top.head.i != top.i:
        top = top.head
        of_one.append(top)
    return top, of_one


def _named_by(token: Any) -> str:
    """What says what sort of thing a word is, right beside it: "title" in "the title 'Oven'", "pixels wide" in "512
    pixels wide", "wide" in "640 wide", and "title" in "'Garden' as the title", where the part is named after what plays
    it. It is read by their places, since a thing that is only set beside its name is often parsed as one thing more that
    the verb is done to."""
    doc = token.doc
    after = doc[token.i + 1:token.i + 4]
    if token.like_num and len(after) and after[0].pos_ == "NOUN":
        says = [after[0]] + ([after[1]] if len(after) > 1 and after[1].pos_ in ("ADJ", "ADV") else [])
        return " ".join(one.text for one in says)
    if token.like_num and len(after) and after[0].pos_ in ("ADJ", "ADV") and (len(after) == 1 or after[1].pos_ != "NOUN"):
        return after[0].text
    if len(after) > 1 and after[0].lower_ == "as" and after[0].pos_ == "ADP":
        named = after[2] if after[1].pos_ in ("DET", "PRON") and len(after) > 2 else after[1]
        if named.pos_ == "NOUN":
            return named.text
    before = token.i - (2 if token.i and doc[token.i - 1].pos_ == "DET" else 1)
    return doc[before].text if before >= 0 and doc[before].pos_ == "NOUN" else ""


def _is_a_name(token: Any) -> bool:
    """Whether a word is a name: it is read as one, or it is no word of the language. A word of the language written
    small is not one, whatever it is read as: "harmonica" in "the Hohner harmonica" is read as a name beside one."""
    if token.pos_ == "PROPN":
        return not (token.text.islower() and is_a_word(token.text))
    return token.pos_ in ("NOUN", "X", "ADJ") and not is_a_word(token.text) and not is_a_word(token.lemma_)


def _as_what_it_answers(token: Any, sort: str, *, named: str = "", stands_in: Collection[int] = (),
                        plainly: bool = False) -> str:
    """The part a word plays, put as what it would answer: "the file path to move it to", or ``plainly`` "the thing to do
    it to". ``stands_in`` is where the words begin that stand for something written there, and say nothing of it."""
    top, _of_one = _whose(token)
    path, at = [], top
    while at.head.i != at.i:
        at = at.head
        path.append(at)
        # A verb that says more of a thing is the thing's: "a notification that says" goes on to the notification.
        if at.pos_ in ("VERB", "AUX") and at.dep_ not in ("relcl", "acl"):
            break
    verb = next((one for one in reversed(path) if one.pos_ in ("VERB", "AUX")), None)
    if verb is None and top.pos_ in ("VERB", "AUX"):
        verb = top
    what = " ".join(filter(None, (named, "" if named and sort == "words" else sort))) or "thing"
    if top.dep_ in _WHO_DOES and verb is not None and path and path[0].i == verb.i:
        # Who does it, put as who it is: "the one who wants", and the one it is done to, "the one who is told". What can be
        # told from how it is written keeps its sort, which says more of what it could be than anything else here: "the
        # web address that does say", of "what does https://example.org say?", and not "the one who does say".
        done = [one.text for one in verb.children if one.dep_ in ("aux", "auxpass") and one.i < verb.i]
        who = f"the {what} that" if sort not in ("words", "") and not plainly else "the one who"
        return " ".join([who, *(["does it"] if plainly else [*done, verb.text])]).casefold()
    if token.like_num:
        what = f"number of {named}" if named else "number"
    if plainly and not named:
        what = "thing"
    if verb is None:
        return " ".join(["the", what, *(one.text for one in reversed(path) if one.pos_ != "DET" and one.idx not in stands_in)]).casefold()
    joined = [one for one in reversed(path[:next((n for n, one in enumerate(path) if one.i == verb.i), len(path))])
              if one.idx not in stands_in]
    words = ["do"] if plainly else [verb.lemma_, *(one.text for one in verb.children if one.dep_ == "prt")]
    # What it is done to is said where this is not that: "to move it to", and not "to move to".
    if joined and joined[0].pos_ == "ADP" and any(
            one.dep_ in ("dobj", "obj") and one.i != top.i for one in verb.children):
        words.append("it")
    words += [one.text for one in joined if one.pos_ == "ADP" or (not plainly and one.pos_ in ("NOUN", "PROPN", "VERB", "AUX", "SCONJ"))]
    whose = f" for the {verb.head.text}" if verb.dep_ in ("relcl", "acl") else ""
    return f"the {what}{whose} to {' '.join(words)}".casefold()


def _ends_of_a_range(doc: Any) -> dict[int, str]:
    """What each of two numbers is, where they say from where to where ("lines 10 to 25", "10-25 kilos", "between 6 and 9"):
    which end it is, and of what. What says that is beside one of them, and it is so of both."""
    ends: dict[int, str] = {}
    for first, joins, last in zip(doc, doc[1:], doc[2:], strict=False):
        # What the first is named by may be said again before the last: "from line 40 to line 60". The parser can read
        # that again as a verb, so it is the same word, whatever it is read as.
        kind = doc[first.i - 1] if first.i and doc[first.i - 1].pos_ == "NOUN" else None
        if kind is not None and not last.like_num and last.lemma_.lower() == kind.lemma_.lower() and last.i + 1 < len(doc):
            last = doc[last.i + 1]
        opens = first.i - (2 if kind is not None else 1)
        between = opens >= 0 and doc[opens].lemma_.lower() == "between" and joins.lemma_ == "and"
        if first.like_num and last.like_num and (joins.lemma_ == "to" or joins.text in ("-", "\u2013") or between):
            of_what = _named_by(first) or _named_by(last)
            ends[first.i], ends[last.i] = (f"{end} {of_what}".strip() for end in ("first", "last"))
    return ends


def _the_name_in(token: Any) -> tuple[list[Any], str] | None:
    """The words of a thing's own name, and what says what sort of thing it is, where it is told by both: "numpy" in "the
    Python package numpy", "Samantha" in "the Samantha voice"."""
    beside = sorted((one for one in token.children if one.dep_ == "compound"), key=lambda one: one.i)
    kinds = [one for one in beside if one.pos_ == "NOUN" and not _is_a_name(one)]
    if _is_a_name(token) and kinds:
        # Its name is what comes after the last word that says what it is.
        after = [one for one in beside if one.i > kinds[-1].i]
        return [*after, token], " ".join(one.text for one in beside if one.i <= kinds[-1].i)
    names = [one for one in beside if _is_a_name(one)]
    if token.pos_ in ("NOUN", "PROPN") and not _is_a_name(token) and names and not kinds:
        return names, token.text
    return None


def _itself(token: Any) -> list[Any]:
    """The words of a thing up to its own, without what comes after and says more of it: "a pony", of "a pony from Olga"."""
    return [one for one in token.subtree if one.i <= token.i]


def _role_words(noun: Any, *, unit_at: int | None = None) -> list[Any]:
    words = [noun]
    for child in noun.lefts:
        if child.i != unit_at and child.dep_ in ("compound", "amod"):
            words.extend(word for word in child.subtree if word.i != unit_at)
    return sorted(words, key=lambda word: word.i)


def _number_role_head(token: Any, head: Any) -> Any:
    # The parser can attach a count to the first noun in a compound.
    # Only a contiguous noun compound shares that count.
    if (token.dep_ == "nummod" and head.dep_ == "compound" and head.head.pos_ == "NOUN"
            and token.i + 1 == head.i and head.i + 1 == head.head.i):
        return head.head
    return head


def _role_label(noun: Any, *, unit_at: int | None = None) -> str:
    """Read the nominal label from its own modifiers, without its arguments."""
    return " ".join(word.lemma_.casefold() for word in _role_words(noun, unit_at=unit_at))


def _attribute_value(noun: Any) -> list[Any]:
    """Read a nominal attribute written as a modifier of the role noun."""
    if any(child.dep_ == "nummod" for child in noun.children):
        return []
    words = sorted((word for child in noun.lefts if child.dep_ in ("compound", "amod")
                    for word in child.subtree), key=lambda word: word.i)
    return words if words and words[-1].i + 1 == noun.i and not any(word.like_num for word in words) else []


def _nominal_name_address(head: Any) -> tuple[Any, tuple[Any, ...]] | None:
    """Read a role noun and its adjacent proper name under either nominal head."""
    if head.pos_ == "NOUN":
        values = [word for word in head.children if word.dep_ == "appos" and _is_a_name(word)
                  and word.left_edge.i == head.i + 1]
        if len(values) == 1:
            name = tuple(values[0].subtree)
            if all(word.pos_ == "PROPN" for word in name):
                return head, name
    if head.pos_ == "PROPN" and _is_a_name(head):
        roles = [word for word in head.lefts if word.dep_ == "compound" and word.pos_ == "NOUN"]
        if len(roles) == 1:
            role, = roles
            name = tuple(
                word for word in head.subtree if word not in role.subtree and not word.is_punct
                and not (word.head == head and word.dep_ == "det" and "Art" in word.morph.get("PronType"))
            )
            if name and name[0].i == role.i + 1 and all(word.pos_ == "PROPN" for word in name):
                return role, name
    return None


def _read_as_asked(plain: str, *, grammar: str = PARSER) -> tuple[Any | None, int]:
    """The parse of some words, and how far on in it they begin. Where the first sentence has no verb at its root, they
    are read again as what she is asked to do: "Rename Paulo to Pablo" is read as three names, and in "you should rename
    Paulo to Pablo" it is something to do. They are kept as they were where the first word is no verb even then."""
    doc = parse(plain) if grammar == PARSER else parse(plain, grammar)
    if doc is None or not plain[:1].isalpha() or next(iter(doc.sents)).root.pos_ in ("VERB", "AUX"):
        return doc, 0
    phrased = _ASKED_AS + plain[0].lower() + plain[1:]
    again = parse(phrased) if grammar == PARSER else parse(phrased, grammar)
    if again is not None and any(one.pos_ == "VERB" and one.idx == len(_ASKED_AS) for one in again):
        return again, len(_ASKED_AS)
    return doc, 0


def displaced_request_predicate(document: Any) -> Any | None:
    """Recover the location of a possible act parsed as the subject of its operand."""
    if document is None or len(tuple(document.sents)) != 1 or requested_predicates(document):
        return None
    root = next(document.sents).root
    if root.pos_ != "VERB":
        return None
    children = {word for word in root.children if not (word.is_punct or word.is_space)}
    subjects = [word for word in children if word.dep_ in {"csubj", "nsubj"}]
    if len(subjects) != 1:
        return None
    act, = subjects
    act_children = tuple(act.children)
    qualifier = fronted_preposition(act, governor=root)
    if children - {act, qualifier} or act.right_edge.i >= root.i:
        return None
    nominal_act = (qualifier is not None and act.dep_ == "nsubj" and act.tag_ == "NN" and root.tag_ == "VBG"
                   and act.left_edge == act and len(act_children) == 1 and act_children[0].dep_ == "prep")
    if act.tag_ != "VB" and not nominal_act:
        return None
    if (any(word.dep_ in {"nsubj", "nsubjpass", "neg", "mark", "auxpass"} for word in act_children)
            or any(word.dep_ in {"advcl", "parataxis"} or (word.dep_ == "conj" and word.pos_ in {"VERB", "AUX"})
                   for word in act.subtree)):
        return None
    return act


def _read_on(token: Any) -> list[Any]:
    """The words of a thing, with what follows it at once and was read as saying more of something it is in, up to what
    is done: "tide times in Whitby" and "tomorrow", "a snowy street" and "at night" in "a picture of a snowy street at
    night", where the parser hung "at night" on the picture. [] where nothing does, or where it is a name, which is as
    it was said."""
    if _is_a_name(token):
        return []
    words, more, at = list(token.subtree), [], token
    while at.head.i != at.i:
        at = at.head
        for beside in sorted((one for one in at.children if one.i > (more or words)[-1].i), key=lambda one: one.i):
            its_own = list(beside.subtree)
            is_modifier = beside.dep_ in ("prep", "npadvmod", "advmod") or (
                beside.dep_ == "acl" and not any(child.dep_ in _WHO_DOES or child.dep_ in ("mark", "aux", "auxpass")
                                                for child in beside.children)
            )
            if not is_modifier or its_own[0].i != (more or words)[-1].i + 1:
                break
            more += its_own
        if at.pos_ in ("VERB", "AUX"):
            break
    return [*words, *more] if more else []


def _adjacent_measure_unit(token: Any) -> tuple[Any | None, Any | None]:
    """Read the literal unit after a quantity and any internal word joiner."""
    if token.i + 1 >= len(token.doc):
        return None, None
    unit = token.doc[token.i + 1]
    if (unit.text in {"-", "‐", "‑"} and unit.idx == token.idx + len(token.text)
            and unit.i + 1 < len(unit.doc) and unit.doc[unit.i + 1].idx == unit.idx + len(unit.text)):
        return unit.doc[unit.i + 1], unit
    return unit, None


def _measure_in_unit(value: Fraction, unit: Any) -> UnitMagnitude | None:
    if unit.pos_ not in {"NOUN", "PROPN", "ADJ", "SYM", "X"}:
        return None
    for symbol in dict.fromkeys((unit.text, unit.lemma_)):
        try:
            return UnitMagnitude(value, symbol)
        except (KeyError, ValueError, OverflowError):
            continue
    return None


def _written_measure(number: str, token: Any) -> tuple[UnitMagnitude | None, int]:
    """Find a complete adjacent unit on the parsed magnitude's source span."""
    unit, _ = _adjacent_measure_unit(token)
    if unit is not None and (measured := _measure_in_unit(Fraction(Decimal(number)), unit)) is not None:
        return measured, unit.idx + len(unit.text)
    return None, 0



def _spoken_measure_amount(token: Any) -> tuple[int, Any] | None:
    """Read a complete number constituent before a measure unit."""
    from core.voice.duplex.spoken_form import two_digit_cardinal

    terms = tuple(token.subtree)
    if terms[-1] != token or len(terms) != token.i - terms[0].i + 1:
        return None
    first = terms[0]
    if any(word.head != token or not (word.dep_ == "compound" and word.pos_ == "NUM"
                                     or word.dep_ == "punct") for word in terms[:-1]):
        return None
    if first.i and (previous := token.doc[first.i - 1]).idx < first.idx and (
        previous.like_num or previous.text in {"-", "−", "‐", "‑", "–"}
    ):
        return None
    reading = two_digit_cardinal(token.doc.text[first.idx:token.idx + len(token.text)])
    return (reading, first) if reading is not None else None


def _partitive_measure(token: Any) -> tuple[UnitMagnitude, Any, Any] | None:
    """Read the exact half of a unit from a closed partitive noun phrase."""
    if token.lemma_ != "half" or token.i + 2 >= len(token.doc) or tuple(token.children):
        return None
    article, unit = token.doc[token.i + 1:token.i + 3]
    if article.head != unit or article.dep_ != "det" or "Ind" not in article.morph.get("Definite"):
        return None
    direct = token.dep_ == "predet" and token.head == unit and tuple(unit.children) == (token, article)
    of = token.head
    split = (token.dep_ == "pobj" and of.dep_ == "prep" and of.lemma_ == "of"
             and tuple(of.children) == (token,) and unit.dep_ == "npadvmod" and unit.head == of.head
             and tuple(unit.children) == (article,) and of.i + 1 == token.i)
    if not (direct or split):
        return None
    measure = _measure_in_unit(Fraction(1, 2), unit)
    return (measure, unit, article) if measure is not None else None


def _one_of_a_unit(token: Any) -> tuple[UnitMagnitude, Any, Any] | None:
    """Read one of a unit from the indefinite article that is all its noun phrase holds: "for an hour", "a minute". Not
    where the noun says more ("an hour and a half", "a few hours"), which is another quantity."""
    if token.dep_ != "det" or "Ind" not in token.morph.get("Definite") or token.i + 1 >= len(token.doc):
        return None
    unit = token.doc[token.i + 1]
    if token.head != unit or tuple(unit.children) != (token,) or "Sing" not in unit.morph.get("Number"):
        return None
    measure = _measure_in_unit(Fraction(1), unit)
    return (measure, unit, token) if measure is not None else None


_REQUEST_OBSERVATIONS: ContextVar[dict[tuple[str, str], tuple[Held, ...]] | None] = ContextVar(
    "argument_observations_for_request", default=None,
)


@contextmanager
def share_held_observations() -> Iterator[None]:
    """Reuse the same observations while one request consults its capability schemas."""
    observations: dict[tuple[str, str], tuple[Held, ...]] = {}
    token = _REQUEST_OBSERVATIONS.set(observations)
    try:
        yield
    finally:
        observations.clear()
        _REQUEST_OBSERVATIONS.reset(token)


def held_in(said: str, source: str = "what was said", *, outside: bool = False) -> list[Held]:
    """What is in ``said`` that an input could be. ``outside`` is that the words are from outside."""
    cache = _REQUEST_OBSERVATIONS.get()
    key = (said, source)
    observed = cache.get(key) if cache is not None else None
    if observed is None:
        # With the grammar loading, the reader can only see literals. A
        # later capability can still obtain the complete observations.
        cacheable = cache is not None and grammar_is_loaded()
        digest = hashlib.sha256(said.encode("utf-8")).hexdigest()
        observed = tuple(replace(one, utterance_digest=digest) for one in _held_in(said, source))
        if cacheable:
            cache[key] = observed
    return [replace(one, outside=True) for one in observed] if outside else list(observed)


def _is_quotative_complement(
    token: Any, predicates: Collection[int], begins: Mapping[int, int], written: Sequence[tuple[str, str, int, int]],
) -> bool:
    """Read a literal quote as what the requested communication is to say."""
    complement = token.head if token.dep_ == "conj" else token
    speech = complement.head
    if (len(predicates) != 1 or complement.dep_ not in ("dobj", "obj") or speech.tag_ != "VBG"
            or speech.lemma_ != "say" or any(
                word.dep_ in _WHO_DOES | {"neg", "aux", "auxpass", "mark"} for word in speech.children
            )):
        return False
    owner = speech.head
    if speech.dep_ == "advcl":
        return owner.i in predicates and _requested_governor(owner, predicates) is not None
    if speech.dep_ != "acl":
        return False
    if owner.dep_ in ("dobj", "obj"):
        between = token.doc[owner.i + 1:speech.i]
        return (owner.head.i in predicates and _requested_governor(owner.head, predicates) is not None
                and all(word.is_punct for word in between))

    # The parser only sees a nominal placeholder for the literal delivery
    # address. The address is a transport argument and cannot own a speech
    # clause. Recover that argument's governing action and its direct object.
    locator = begins.get(owner.idx)
    if (locator is None or written[locator][0] != "email address"
            or owner.dep_ != "pobj" or owner.head.dep_ not in ("prep", "dative")):
        return False
    action = owner.head.head
    return (action.i in predicates and _requested_governor(action, predicates) is not None
            and sum(word.dep_ in ("obj", "dobj") for word in action.children) == 1)


def _held_in(
    said: str, source: str, *, written: list[tuple[str, str, int, int]] | None = None, grammar: str = PARSER,
) -> list[Held]:
    if written is None:
        written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain, grammar=grammar)
    if doc is None:
        return [Held(value, sort, sort, source, (start, end)) for sort, value, start, end in written]
    begins = {at + ahead: number for at, number in begins.items()}
    ends = _ends_of_a_range(doc)
    stands_in = frozenset(at for at, number in begins.items() if written[number][0] != "number")
    predicates = requested_predicates(doc)
    out: list[Held] = []

    def in_request(token: Any) -> bool:
        return _requested_governor(token, predicates) is not None

    def parts_of(token: Any, sort: str, named: str = "") -> tuple[str, str]:
        return (_as_what_it_answers(token, sort, named=named, stands_in=stands_in),
                _as_what_it_answers(token, sort, named=named, stands_in=stands_in, plainly=True))

    def of(words: Sequence[Any], parts: tuple[str, str], *, asks: bool = False, reserved_for: str = "",
           clause_content: ClauseContent | None = None) -> None:
        # Words with others between them are no one thing's, and neither are ones that nobody said. The parser gives a
        # word's own words out of order where one that asks is moved to the front: "what" in "what will it be like".
        words = sorted(words, key=lambda one: one.i)
        if not words or len(words) != words[-1].i - words[0].i + 1 or words[0].idx < ahead:
            return
        first, last = words[0].idx - ahead, words[-1].idx - ahead + len(words[-1].text)
        start, end = _back(written, first), _back(written, last)
        # Where it ends in something written there, all of that is in it.
        end = next((to for _sort, _value, began, to in written if began == end and last > first and end > start), end)
        value = said[start:end].rstrip(" ?!.,;:")
        if value and not any(one.value == value and one.part == parts[0] and one.role_label == reserved_for
                             and one.clause_content is clause_content for one in out):
            out.append(Held(value, "words", parts[0], source, (start, start + len(value)), parts[1], asks,
                            role_label=reserved_for, address_only=bool(reserved_for) or clause_content is not None,
                            clause_content=clause_content))

    for token in doc:
        number = begins.get(token.idx)
        measure = None
        unit_end = 0
        partitive = (_partitive_measure(token) or _one_of_a_unit(token)) if number is None else None
        if partitive is not None and in_request(token):
            measure, unit, _ = partitive
            sort, value, start = "number", token.text, _back(written, token.idx - ahead)
            unit_end = unit.idx + len(unit.text)
        elif number is None:
            if token.pos_ != "NUM" or token.dep_ != "nummod":
                continue
            unit, _ = _adjacent_measure_unit(token)
            if unit != token.head or not in_request(token):
                continue
            amount = _spoken_measure_amount(token)
            if amount is None:
                continue
            count, first = amount
            measure, unit_end = _written_measure(str(count), token)
            if measure is None:
                continue
            start = _back(written, first.idx - ahead)
            sort, value = "number", said[start:_back(written, token.idx + len(token.text) - ahead)]
        else:
            sort, value, start, end = written[number]
            if sort == "number" and token.text == value:
                measure, unit_end = _written_measure(value, token)
        if measure is not None:
            end = _back(written, unit_end - ahead)
        if token.i in ends:
            parts = tuple(part.replace("the number", f"the number of the {ends[token.i]}", 1).replace("the thing", f"the {ends[token.i]}", 1)
                          for part in parts_of(token, ""))
        else:
            parts = parts_of(token, sort, _named_by(token))
        head = token.head
        role_label = ""
        unit = partitive[1] if partitive is not None else (
            _adjacent_measure_unit(token)[0] if measure is not None else None
        )
        if unit is not None and head == unit and head.dep_ in ("compound", "amod"):
            head = unit.head
        role_head = _number_role_head(token, head) if sort == "number" else head
        if (token.dep_ in ("appos", "nummod") and role_head.pos_ == "NOUN" and role_head.idx not in stands_in
                and in_request(token)):
            role_label = _role_label(role_head, unit_at=unit.i if unit is not None else token.i)
        if sort == "number" and unit is not None:
            relation = _quantity_genitive(token, unit)
            if relation is not None and in_request(relation[0]) and in_request(token):
                role_label = _role_label(relation[0])
        role_designation = ""
        if sort == "quoted words" and in_request(token):
            roles = [noun for edge in token.children if edge.dep_ == "prep" and edge.lemma_ == "as"
                     for noun in edge.children if noun.dep_ == "pobj" and noun.pos_ == "NOUN"
                     and all(child.dep_ == "det" and "Art" in child.morph.get("PronType") for child in noun.children)]
            if len(roles) == 1:
                role_designation = roles[0].lemma_
        literal = Held(value, sort, parts[0], source, (start, end), parts[1], measure=measure,
                       role_label=role_label, role_designation=role_designation)
        predicate = _requested_governor(token, predicates)
        locator_owner = head.head
        if (head.dep_ == "prep" and locator_owner.dep_ in {"dobj", "obj"}
                and locator_owner.idx in stands_in and locator_owner.head.i == predicate):
            # A parser can attach a complement to the direct literal instead
            # of to the predicate. The literal has no internal qualifier. The
            # consuming contract still has to name this preposition and anchor.
            locator_owner = locator_owner.head
        literal_children = {child.i for child in token.children if child.dep_ in ("det", "punct")}
        if sort == "email address":
            literal_children.update(child.i for child in token.children if any(
                quote.idx in begins and written[begins[quote.idx]][0] == "quoted words"
                and _is_quotative_complement(quote, predicates, begins, written) for quote in child.children
            ))
        if token.dep_ in ("dobj", "obj") and predicate == head.i:
            out.append(replace(literal, clause_content=ClauseContent.DIRECT_OPERAND,
                               clause_at=_back(written, head.idx - ahead)))
        elif (token.dep_ == "pobj" and head.dep_ == "prep" and head.pos_ == "ADP"
              and head.lemma_.isalpha() and predicate == locator_owner.i
              and sum(child.dep_ in ("dobj", "obj") for child in locator_owner.children) == 1
              and all(child.i in literal_children for child in token.children)):
            operand = PrepositionalOperand(head.lemma_.casefold())
            out.append(replace(literal, clause_content=operand, clause_at=_back(written, locator_owner.idx - ahead),
                               construction_span=(_back(written, head.idx - ahead), end)))
        else:
            out.append(literal)
        if sort == "quoted words" and _is_quotative_complement(token, predicates, begins, written):
            clause_at = _back(written, doc[predicate].idx - ahead) if predicate is not None else None
            out.append(replace(literal, address_only=True, clause_content=ClauseContent.QUOTATION, clause_at=clause_at))

    for token in doc:
        if token.idx in begins:
            continue
        # What is asked about: a thing, with all that says more of it, or a question inside the sentence.
        # A word read as saying what a thing is like, where it is what something is done to, is that thing: "Spanish" in
        # "from French to Spanish".
        if (token.dep_ in _ASKED_ABOUT and (token.pos_ in ("NOUN", "PROPN") or (token.pos_ == "ADJ" and token.dep_ in ("pobj", "dobj")))
                or (token.dep_ in _WHO_DOES and token.pos_ in ("NOUN", "PROPN"))):
            parts = parts_of(token, "words")
            for words in (list(token.subtree), _itself(token), _read_on(token)):
                of(words, parts)
            named = _the_name_in(token)
            if named is not None:
                of(named[0], parts_of(token, "words", named[1]))
            if token.pos_ == "NOUN" and in_request(token):
                of(_attribute_value(token), parts, reserved_for=token.lemma_.casefold())
                for child in token.children:
                    if child.dep_ == "poss" and child.pos_ == "PROPN":
                        name = [word for word in child.subtree if word.dep_ != "case"]
                        of(name, parts_of(token, "words", token.lemma_), reserved_for=_role_label(token))
            if in_request(token) and (address := _nominal_name_address(token)) is not None:
                noun, name = address
                of(name, parts, reserved_for=_role_label(noun))
        # A question in it begins with a word that asks, and hangs from what is done. From a thing, it says which thing.
        elif (token.pos_ in ("VERB", "AUX") and token.head.i != token.i and token.left_edge.tag_ in _ASKS_WITH
              and token.head.pos_ in ("VERB", "AUX", "ADP")):
            of(list(token.subtree), parts_of(token, "words"), asks=True)
    # A preposition of exclusion qualifies the action only when it governs
    # its own complement directly from that action. Exclusions within a noun
    # phrase still describe that noun, such as a jacket without sleeves.
    for operator in doc:
        if (operator.pos_ != "ADP" or operator.dep_ != "prep" or operator.lemma_ != "without"
                or operator.head.i not in predicates or not in_request(operator.head)):
            continue
        operands = [child for child in operator.children if child.dep_ == "pobj" and child.pos_ in ("NOUN", "PROPN")]
        if len(operands) != 1:
            continue
        operand, = operands
        # A separated adjunct has its own scope. A bare trailing phrase
        # can also modify the object, even in a verb-attached parse.
        before, after = operator.i - 1, operand.right_edge.i + 1
        separated = (before >= operator.sent.start and doc[before].text == ",") or (
            operator.i < operator.head.i and after < operator.sent.end and doc[after].text == ","
        )
        if separated:
            of(list(operand.subtree), parts_of(operand, "words"), clause_content=ClauseContent.EXCLUSION)
    for token in doc:
        morphology = token.morph
        if (token.idx < ahead or token.pos_ != "PRON" or token.dep_ not in _ASKED_ABOUT
                or "Sing" not in morphology.get("Number")
                or ("3" not in morphology.get("Person") and "Dem" not in morphology.get("PronType"))):
            continue
        predicate = next((head for head in token.ancestors if head.pos_ in ("AUX", "VERB")), None)
        if predicate is None or predicate.i not in predicates:
            continue
        start = _back(written, token.idx - ahead)
        end = _back(written, token.idx - ahead + len(token.text))
        parts = parts_of(token, "words")
        out.append(Held(said[start:end], "reference", parts[0], source, (start, end), parts[1], reference=True))
    # A sentence that is itself a question begins with a word that asks: "what is this thing?". "Can you find out when
    # it was found?" asks something of her, and the question is the one inside it.
    for sentence in doc.sents:
        if sentence.root.pos_ in ("VERB", "AUX") and sentence.root.left_edge.tag_ in _ASKS_WITH:
            of(list(sentence.root.subtree), (_A_QUESTION, _A_QUESTION), asks=True)
    return out


def found(results: Mapping[str, Any], ability: str, *, outside: bool) -> list[Held]:
    """What an ability gave that an input could be: each thing it gave, under the name it gave it. Whoever calls this says
    whether any of it could be from ``outside``, since the name of a result says nothing of whose its words are."""
    return [Held(value, name.replace("_", " "), name.replace("_", " "), f"{ability}.{name}", outside=outside)
            for name, value in results.items() if value not in (None, "", [], {})]


# ── 2. what can go where ──────────────────────────────────────────────────────

def _set_of(takes: Any) -> list[Any]:
    """What an input is one of, where its type is a set; [] where it is not."""
    if get_origin(takes) is Literal:
        return list(get_args(takes))
    if isinstance(takes, type) and issubclass(takes, enum.Enum):
        return list(takes)
    parts = [one for one in get_args(takes) if one is not type(None)]
    return _set_of(parts[0]) if get_origin(takes) is not Literal and len(parts) == 1 and len(get_args(takes)) == 2 else []


def _argument_metadata(info: Any) -> tuple[Any, ...]:
    metadata = tuple(info.metadata)
    annotation = info.annotation
    alternatives = get_args(annotation)
    if type(None) in alternatives and len(alternatives) == 2:
        annotation = next(part for part in alternatives if part is not type(None))
    if get_origin(annotation) is Annotated:
        metadata += get_args(annotation)[1:]
    return metadata


def _semantic_type(info: Any) -> ArgumentType | None:
    kinds = {item for item in _argument_metadata(info) if isinstance(item, ArgumentType)}
    return next(iter(kinds)) if len(kinds) == 1 else None


def _nominal(value: str) -> bool:
    if (doc := parse(value)) is None:
        return False
    return (
        len(sentences := tuple(doc.sents)) == 1
        and sentences[0].root.pos_ in {"NOUN", "PROPN"}
        and all(token.pos_ not in {"VERB", "AUX"} for token in doc)
    )


def _has_the_semantic_type(one: Held, kind: ArgumentType | None) -> bool:
    """Check the argument's shape without resolving a reference or performing an effect."""
    if kind is None:
        return True
    if one.asks or not isinstance(one.value, str) or not one.value.strip():
        return False
    value = one.value
    if kind is ArgumentType.QUOTED_TEXT:
        return one.sort == "quoted words"
    if kind is ArgumentType.FILESYSTEM_PATH:
        from pathlib import PurePath

        # Preserve the literal text. Resolve it against the caller's granted
        # scope only at the capability boundary, where the base is known.
        return '\x00' not in value and (PurePath(value).is_absolute() or one.sort == "file path")
    if kind is ArgumentType.WEB_ADDRESS:
        from urllib.parse import urlsplit

        try:
            parsed = urlsplit(value)
            return parsed.scheme in {"http", "https"} and bool(parsed.hostname) and not any(map(str.isspace, value))
        except ValueError:
            return False
    if kind is ArgumentType.MAILBOX_ADDRESS:
        from email.errors import HeaderParseError
        from email.headerregistry import Address

        try:
            address = Address(addr_spec=value)
            return bool(address.username and address.domain)
        except (ValueError, HeaderParseError):
            return False
    if kind is ArgumentType.PYTHON_DISTRIBUTION:
        from packaging.utils import InvalidName, canonicalize_name

        try:
            canonicalize_name(value, validate=True)
            return True
        except InvalidName:
            return False
    named = kind in (ArgumentType.ENTITY_NAME, ArgumentType.APPLICATION) and _nominal(value)
    return named or (kind is ArgumentType.APPLICATION and is_an_app_bundle(value))


def _could_be(
    one: Held, info: Any, kind: ArgumentType | None = None, *, question_unit: QuantityInput | None = None,
) -> tuple[bool, Any]:
    """Whether what she has could be an input, by the input's own type and limits, and what it is as that type."""
    from pydantic import TypeAdapter, ValidationError

    takes = Annotated[(info.annotation, *info.metadata)] if info.metadata else info.annotation
    kinds = set(get_args(info.annotation)) | {info.annotation}
    if one.reference:
        return False, None
    if one.sort == "number" and not kinds & {int, float}:
        return False, None
    if not _has_the_semantic_type(one, kind):
        return False, None
    observed = one.value
    if one.sort == "integer sequence":
        if one.computation is None or type(observed) is not tuple:
            return False, None
        containers = {get_origin(candidate) or candidate for candidate in kinds}
        for container in (tuple, list):
            if container not in containers:
                continue
            try:
                value = TypeAdapter(takes).validate_python(container(observed), strict=True)
            except (ValidationError, TypeError, ValueError):
                continue
            if type(value) is container and all(type(item) is int for item in value) and tuple(value) == observed:
                return True, value
        return False, None
    try:
        unit = next((item for item in _argument_metadata(info) if isinstance(item, QuantityInput)), question_unit)
        if one.measure is not None:
            if unit is None:
                return False, None
            value = unit.value_of(one.measure)
            if value.denominator == 1:
                observed = value.numerator
            elif float in kinds:
                observed = float(value)
                if observed == 0.0 or isinstance(one.value, Fraction) and Fraction.from_float(observed) != value:
                    return False, None
            else:
                return False, None
        if one.sort == "number" and isinstance(observed, str):
            if one.at is None:
                return False, None
            number = Decimal(observed)
            if not number.is_finite():
                return False, None
            if number == number.to_integral_value():
                observed = int(number)
            elif float in kinds:
                observed = float(number)
                if observed == 0.0:
                    return False, None
            else:
                return False, None
        if one.sort == "number" and isinstance(observed, Fraction):
            if one.at is None:
                return False, None
            if observed.denominator == 1:
                observed = observed.numerator
            elif float in kinds and Fraction.from_float(float(observed)) == observed:
                observed = float(observed)
            else:
                return False, None
        if type(observed) is float and not math.isfinite(observed):
            return False, None
        value = TypeAdapter(takes).validate_python(observed, strict=True)
        if (type(value) is bool) != (type(observed) is bool):
            return False, None
        if type(observed) is int and type(value) is float and value != observed:
            return False, None
        return True, value
    # not a failure: it is not what this input takes.
    except (ValidationError, InvalidOperation, OverflowError, TypeError, ValueError):
        return False, None


def _source_qualified_inquiry(
    said: str, observations: Sequence[Held], digest: str, *,
    admits_relation: Callable[[tuple[str, str, str]], bool] | None = None,
    allow_reference_topic: bool = False,
    topic_particles: Collection[tuple[str, str]] = (),
) -> tuple[tuple[str, str, str] | None, Held | None, list[Held]] | None:
    """Read the source and topic of a query as separate constituents."""
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None:
        return None
    sentences = tuple(doc.sents)
    requested = requested_predicates(doc)
    candidates = []
    restored_act: set[int] = set()
    literal_topics = {word.i for word in doc if (index := positions.get(word.idx - ahead)) is not None
                      and written[index][0] == "quoted words"}
    for sentence in sentences:
        predicate = sentence.root
        children = tuple(predicate.children)
        if sentence.text.rstrip().endswith("?") and any(
            word.dep_ in ("dobj", "obj") and word.tag_ == "WP" for word in children
        ):
            subjects = [word for word in children if word.dep_ == "nsubj" and word.pos_ in ("NOUN", "PROPN")]
            topics = [word for edge in children if edge.dep_ == "prep" and edge.lemma_ == "about"
                      for word in edge.children if word.dep_ in ("pobj", "pcomp")]
            if len(subjects) == 1:
                candidates.extend((predicate, subjects[0], topic, "") for topic in topics)
            continue

        # A clause-level adjunct can specify where to look. Its preposition
        # and verb must be admitted by the referenced source. A locator in
        # the topic's subtree is a different reading.
        topics = [word for word in children if word.dep_ in ("dobj", "obj") and word.i > predicate.i]
        topics.extend(word for particle in children if particle.tag_ == "RP" and particle.i > predicate.i
                      for word in particle.children if word.dep_ in ("pobj", "pcomp"))
        topics.extend(word for complement in children
                      if complement.dep_ == "prep" and complement.lemma_ == "for" and complement.i > predicate.i
                      for word in complement.children if word.dep_ in ("pobj", "pcomp"))
        topics.extend(word for particle in children if particle.dep_ == "prep" and particle.i == predicate.i + 1
                      and (predicate.lemma_, particle.lemma_) in topic_particles
                      for word in particle.children if word.dep_ == "pobj" and word.i in literal_topics)
        # In a subjectless imperative a postverbal nominal immediately after
        # its particle can be tagged as a subject. The particle and the
        # entire remaining nominal must form the complement.
        if (not topics and not requested and predicate.tag_ == "VB"
                and not any(word.dep_ in ("aux", "auxpass", "neg") for word in children)):
            particles = [word for word in children if word.dep_ == "prt" and word.i == predicate.i + 1]
            subjects = [word for word in children if word.dep_ == "nsubj"]
            if (len(particles) == len(subjects) == 1
                    and subjects[0].pos_ in ("NOUN", "PROPN")
                    and subjects[0].left_edge.i == particles[0].i + 1
                    and not any(word.pos_ in ("VERB", "AUX") for word in subjects[0].subtree)):
                topics.append(subjects[0])
        for locator in children:
            if locator.dep_ != "prep" or locator.pos_ != "ADP":
                continue
            sources = [word for word in locator.children if word.dep_ == "pobj" and word.pos_ in ("NOUN", "PROPN")]
            if len(sources) != 1:
                continue
            end = locator.right_edge.i + 1
            fronted = end < predicate.i and doc[end].text == ","
            for topic in topics:
                boundary = topic.right_edge.i + 1
                while (boundary < locator.left_edge.i and doc[boundary].dep_ == "prt"
                       and doc[boundary].head == predicate):
                    boundary += 1
                trailing = (admits_relation is not None and boundary == locator.left_edge.i) or (
                    boundary == locator.left_edge.i - 1 and doc[boundary].text == ","
                )
                enclosed = (
                    admits_relation is not None and predicate.i < locator.i and locator.right_edge.i + 1 == topic.head.i
                    and topic.head.head == predicate and topic.head.lemma_ == "for"
                )
                if fronted or trailing or enclosed:
                    if enclosed:
                        covered = {predicate.i, *(word.i for word in locator.subtree),
                                   *(word.i for word in topic.head.subtree)}
                        if any(word.i not in covered and not (word.is_punct or word.is_space or
                               (word.head == predicate and word.dep_ in {"nsubj", "aux", "intj"}))
                               for word in sentence if word.idx >= ahead):
                            continue
                    if topic.dep_ == "nsubj":
                        covered = {predicate.i, predicate.i + 1}
                        covered.update(token.i for component in (locator, topic) for token in component.subtree)
                        if not fronted or any(token.i not in covered and not (token.is_punct or token.is_space)
                                              for token in sentence):
                            continue
                        restored_act.add(predicate.i)
                    elif fronted and not requested and (topic.dep_ in {"dobj", "obj"} or (
                        topic.dep_ in {"pobj", "pcomp"} and topic.head.lemma_ == "for" and topic.head.head == predicate
                    )):
                        covered = {predicate.i}
                        covered.update(token.i for component in (locator, topic) for token in component.subtree)
                        if topic.head != predicate:
                            covered.add(topic.head.i)
                        suffix = doc[predicate.i:sentence.end].text
                        reparsed, _ = _read_as_asked(suffix)
                        if (reparsed is not None and the_verbs_asked_of_her(reparsed.text) == [predicate.lemma_.casefold()]
                                and not any(token.i not in covered and not (token.is_punct or token.is_space)
                                            for token in sentence)):
                            restored_act.add(predicate.i)
                    candidates.append((predicate, sources[0], topic, locator.lemma_.casefold()))

        # A locator attached to a quoted topic stands outside the quote.
        # Source ownership is checked against the same catalog as clause-level locators.
        if admits_relation is not None:
            for topic in topics:
                if topic.i not in literal_topics:
                    continue
                for locator in topic.children:
                    if locator.dep_ != "prep" or locator.i != topic.i + 1:
                        continue
                    sources = [word for word in locator.children if word.dep_ == "pobj" and word.pos_ in ("NOUN", "PROPN")]
                    if len(sources) == 1:
                        candidates.append((predicate, sources[0], topic, locator.lemma_.casefold()))

        # A result noun can name the collection and topic together. The
        # locator must be a separate sibling before the complete topic.
        for result in children:
            if result.dep_ not in ("dobj", "obj") or result.pos_ not in ("NOUN", "PROPN"):
                continue
            modifiers = [word for word in result.children if word.dep_ == "prep" and word.pos_ == "ADP"]
            if len(modifiers) == 1:
                # The topic can be a sibling of the result phrase ("find
                # entries in SOURCE on TOPIC"). Keep its source attachment
                # exact and require the following topic to stand alone.
                tail = [word for word in children if word.dep_ == "prep" and word.pos_ == "ADP"
                        and word.i == modifiers[0].right_edge.i + 1]
                if len(tail) == 1:
                    modifiers.extend(tail)
            if len(modifiers) != 2:
                continue
            locator, subject = modifiers
            if not result.i < locator.i <= locator.right_edge.i < subject.i:
                continue
            sources = [word for word in locator.children if word.dep_ == "pobj" and word.pos_ in ("NOUN", "PROPN")]
            topics = [word for word in subject.children if word.dep_ in ("pobj", "pcomp")]
            if len(sources) == len(topics) == 1:
                candidates.append((predicate, sources[0], topics[0], locator.lemma_.casefold()))

    if not candidates:
        return None

    current = [item for item in observations if item.at is not None
               and not item.outside and item.utterance_digest == digest and item.computation is None]

    def spans(token: Any) -> tuple[int, int]:
        if token.i in literal_topics:
            return written[positions[token.idx - ahead]][2:]
        first, last = token.left_edge, token.right_edge
        return _back(written, first.idx - ahead), _back(written, last.idx + len(last.text) - ahead)

    def evidence(span: tuple[int, int], *, allow_reference: bool = False) -> Held | None:
        start, end = span
        value = next((value for _, value, begin, finish in written if (begin, finish) == span), said[start:end])
        matches = [item for item in current if item.at == span and item.value == value
                   and not item.asks and (allow_reference or not item.reference)]
        return matches[0] if len({item.source for item in matches}) == 1 else None

    def relation_of(predicate: Any, subject: Any, preposition: str) -> tuple[str, str, str]:
        name = " ".join(word.text.casefold() for word in subject.subtree
                        if word.dep_ != "det" or word.head.i != subject.i)
        return name, predicate.lemma_.casefold(), preposition

    regions = {spans(token) for _, subject, topic, _ in candidates for token in (subject, topic)}
    reserved = [item for item in current if any(
        item.at[0] < end and start < item.at[1] for start, end in regions
    )]
    if admits_relation is not None:
        candidates = [item for item in candidates if admits_relation(relation_of(item[0], item[1], item[3]))]
        if not candidates:
            return None
    if len(candidates) != 1 or len(sentences) != 1:
        return None, None, reserved
    (predicate, subject, topic, preposition), = candidates
    right_edge = max(subject.right_edge.i, topic.right_edge.i)
    trailing = predicate.doc[right_edge + 1:predicate.sent.end]
    if ((requested or restored_act) != {predicate.i} or any(not word.is_space and not word.is_punct for word in trailing)
            or any(child.dep_ == "conj" and child.pos_ in ("VERB", "AUX") for child in predicate.children)):
        return None, None, reserved
    if topic.i in literal_topics and preposition:
        locator = subject.head
        carrier = topic.head
        if locator.head == topic or (carrier.head == predicate and (predicate.lemma_, carrier.lemma_) in topic_particles):
            covered = {predicate.i, topic.i, *(word.i for word in locator.subtree)}
            if carrier != predicate:
                covered.add(carrier.i)
            covered.update(word.i for word in topic.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
            covered.update(word.i for word in predicate.children if word.dep_ in {"nsubj", "aux", "intj"})
            if any(word.i not in covered and not (word.is_space or word.is_punct)
                   for word in predicate.sent if word.idx >= ahead):
                return None, None, reserved

    subject_span, topic_span = spans(subject), spans(topic)
    subject_observation = evidence(subject_span)
    topic_observation = evidence(topic_span, allow_reference=allow_reference_topic)
    if (subject_observation is None or topic_observation is None
            or subject_observation.source != topic_observation.source):
        return None, None, reserved

    # Strip the subject's article. Possessives and identifying modifiers
    # remain part of the source name supplied to the scoped reference frame.
    return relation_of(predicate, subject, preposition), topic_observation, [subject_observation, topic_observation]


@dataclass(frozen=True, slots=True)
class _InquiryQualifier:
    full_topic: tuple[int, int]
    narrowed_topic: tuple[int, int]
    qualifier: tuple[int, int]
    relation: tuple[str, str, str]
    covers_request: bool


def _inquiry_qualifiers(said: str) -> tuple[_InquiryQualifier, ...]:
    """Find an unresolved attachment at the right edge of a nominal inquiry.

    A terminal oblique can qualify either the inquiry or its content.
    The interior obliques remain part of the topic under both readings,
    which means claiming either the entire topic or a bare head can lose
    part of what the person requested.
    """
    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None:
        return ()
    readings = []
    sentences = tuple(doc.sents)
    predicates = requested_predicates(doc)

    def span(first: Any, last: Any) -> tuple[int, int]:
        return _back(written, first.idx - ahead), _back(written, last.idx + len(last.text) - ahead)

    for at in sorted(predicates):
        predicate = doc[at]
        for result in predicate.children:
            if result.dep_ not in ("dobj", "obj") or result.pos_ not in ("NOUN", "PROPN"):
                continue
            for relation in result.children:
                if relation.dep_ != "prep" or relation.lemma_ != "about":
                    continue
                for topic in relation.children:
                    if topic.dep_ != "pobj" or topic.pos_ not in ("NOUN", "PROPN"):
                        continue
                    adjuncts = [word for word in topic.children if word.dep_ == "prep" and word.pos_ == "ADP"]
                    if len(adjuncts) < 2:
                        continue
                    tail = max(adjuncts, key=lambda word: word.i)
                    objects = [word for word in tail.children if word.dep_ == "pobj"]
                    if (tail.right_edge.i != topic.right_edge.i or len(objects) != 1
                            or not all(word.is_punct for word in doc[tail.right_edge.i + 1:predicate.sent.end])):
                        continue
                    affected, = objects
                    # Both alternatives must be contiguous spans in the
                    # original request. Never splice unrelated modifiers.
                    before = tail.left_edge.i - 1
                    if not topic.left_edge.i <= topic.i <= before:
                        continue
                    names = [word for word in affected.subtree if word.dep_ != "det" or word.head != affected]
                    label = " ".join(word.text.casefold() for word in names)
                    readings.append(_InquiryQualifier(
                        span(topic.left_edge, topic.right_edge), span(topic.left_edge, doc[before]),
                        span(tail.left_edge, tail.right_edge),
                        (label, predicate.lemma_.casefold(), tail.lemma_.casefold()),
                        len(sentences) == len(predicates) == 1 and not any(
                            child.dep_ == "conj" and child.pos_ in {"VERB", "AUX"} for child in predicate.children
                        ),
                    ))
    return tuple(dict.fromkeys(readings))


@dataclass(frozen=True, slots=True)
class InquiryScopeGap:
    """Two source-anchored readings that need the person's clarification."""

    utterance_digest: str
    qualifier_span: tuple[int, int]
    topic_with_qualifier: tuple[int, int]
    topic_without_qualifier: tuple[int, int]
    question: str
    restatements: tuple[str, str] | None = None
    retained_settings: tuple[tuple[str, str | int | bool], ...] = ()


def inquiry_scope_gap(said: str) -> InquiryScopeGap | str:
    """Describe an unsettled lookup scope without choosing a reading."""
    qualifiers = _inquiry_qualifiers(said) if 0 < len(said) <= 4096 else ()
    if not qualifiers:
        return ""
    if len(qualifiers) != 1 or not qualifiers[0].covers_request:
        return "The lookup source and topic were not settled for the complete request"
    one, = qualifiers
    phrase = said[slice(*one.qualifier)]
    return InquiryScopeGap(
        hashlib.sha256(said.encode()).hexdigest(), one.qualifier, one.full_topic, one.narrowed_topic,
        f"Does ‘{phrase}’ name the source to search, or is it part of the topic?",
    )


def _confirmed_inquiry_topic(
    said: str, digest: str, qualifiers: tuple[_InquiryQualifier, ...], observations: Sequence[Held],
    references: ReferenceFrame | None, contract: InquiryContent,
) -> Held | None:
    if len(qualifiers) != 1 or references is None:
        return None
    qualifier, = qualifiers
    if not qualifier.covers_request:
        return None
    attestation = references.resolve_inquiry_qualifier(digest, qualifier.qualifier)
    if attestation is None:
        return None
    candidates = [item for item in observations if item.at == qualifier.full_topic
                  and item.utterance_digest == digest and not (item.outside or item.asks or item.reference)
                  and item.computation is None and item.value == said[slice(*qualifier.full_topic)]]
    if len({item.source for item in candidates}) != 1:
        return None
    topic = candidates[0]
    if attestation.role is InquiryQualifierRole.TOPIC:
        return replace(topic, inquiry_qualifier=attestation) if contract.source_identity is None else None
    source = references.resolve_inquiry_source(*qualifier.relation)
    identity = contract.qualified_source_identity or contract.source_identity
    if source is None or source.identity != identity:
        return None
    value = said[slice(*qualifier.narrowed_topic)]
    return replace(topic, at=qualifier.narrowed_topic, value=value,
                   inquiry_qualifier=attestation, inquiry_source=source)


def _addressed_inquiry(
    said: str, observations: Sequence[Held], fields: Mapping[str, Any], hers: Collection[str],
    references: ReferenceFrame | None,
) -> tuple[dict[str, tuple[Any, Held]], dict[str, str], list[Held]]:
    """Project a question under its declared source or a separate direction to look."""
    targets = [(name, rule) for name, info in fields.items() if name not in hers
               for rule in _argument_metadata(info) if isinstance(rule, InquiryContent)]
    if len(targets) != 1 or not said:
        return {}, {}, []
    (name, contract), = targets
    digest = hashlib.sha256(said.encode()).hexdigest()
    if contract.source_identity is not None or (contract.qualified_source_identity is not None and references is not None):
        def current_source(relation: tuple[str, str, str]) -> bool:
            source = references.resolve_inquiry_source(*relation) if references else None
            return source is not None and source.identity == (contract.source_identity or contract.qualified_source_identity)

        reading = _source_qualified_inquiry(
            said, observations, digest, admits_relation=current_source if references else None,
            topic_particles=contract.topic_particles,
        )
        if reading is not None:
            relation, topic, reserved = reading
            source = references.resolve_inquiry_source(*relation) if relation and references else None
            if source is not None and topic is not None and source.identity == (contract.source_identity or contract.qualified_source_identity):
                topic = replace(topic, inquiry_source=source)
                compatible, value = _could_be(topic, fields[name], _semantic_type(fields[name]))
                if not compatible:
                    return {}, {name: "the source-qualified topic does not fit the query contract"}, reserved
                return {name: (value, topic)}, {}, reserved
            if contract.source_identity is not None:
                return {}, {name: "the request does not establish this inquiry's source or scope"}, reserved
        elif contract.source_identity is not None:
            # An unavailable, foreign or expired source must not turn its
            # topic and source name into generic candidates for this form.
            # Any independently addressed settings were read before this.
            return {}, {name: "the request does not establish this inquiry's source or scope"}, list(observations)
    direct = [item for item in observations if item.asks and item.part == _A_QUESTION
              and not item.outside and item.utterance_digest == digest and item.at is not None]
    if len(direct) != 1:
        qualifiers = _inquiry_qualifiers(said)
        if qualifiers:
            topic = _confirmed_inquiry_topic(said, digest, qualifiers, observations, references, contract)
            if topic is not None:
                compatible, value = _could_be(topic, fields[name], _semantic_type(fields[name]))
                if compatible:
                    return {name: (value, topic)}, {}, [topic]
                return {}, {name: "the confirmed topic does not fit the query contract"}, [topic]
            return {}, {name: "the final qualifier could name a lookup source or further limit the topic"}, []
        return {}, {}, []
    question, = direct
    from core.language.search_request import read_search_request

    # Reading only the rest makes it impossible for the question itself to
    # be mistaken for the source direction or for new words to be supplied.
    begin, end = question.at
    remainder = (said[:begin] + " " + said[end:]).strip(" .?!;")
    separately = read_search_request(remainder, grammar_only=True)
    requested = read_search_request(said, grammar_only=True)
    if (separately.decided_by != "instruction" or separately.query
            or requested.decided_by != "instruction" or requested.query != question.value
            or not separately.about_the_world):
        return {}, {}, []
    compatible, value = _could_be(question, fields[name])
    if not compatible:
        return {}, {name: "the complete question does not fit the query contract"}, [question]
    return {name: (value, question)}, {}, [question]


def _direct_operand(said: str, written: Sequence[tuple[str, str, int, int]]) -> tuple[int, int, str] | None:
    """Find the entire direct nominal operand of a single requested act."""
    plain, _ = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or not the_acts_asked_of_her(doc.text):
        return None
    sentences = tuple(doc.sents)
    requested = requested_predicates(doc)
    if len(sentences) != 1 or requested != frozenset({sentences[0].root.i}):
        return None
    predicate = sentences[0].root
    arguments = [word for word in predicate.children if word.dep_ in ("dobj", "obj")]
    if len(arguments) != 1 or arguments[0].pos_ not in ("NOUN", "PROPN"):
        return None
    operand, = arguments
    tokens = tuple(operand.subtree)
    if (any(word.dep_ in ("cc", "conj") or word.pos_ in ("VERB", "AUX") for word in tokens)
            or len(tokens) != operand.right_edge.i - operand.left_edge.i + 1):
        return None
    first, last = operand.left_edge, operand.right_edge
    begin = _back(written, first.idx - ahead)
    end = _back(written, last.idx + len(last.text) - ahead)
    observed = next((value for _, value, start, stop in written if (start, stop) == (begin, end)),
                    said[begin:end])
    return begin, end, observed


def literal_existence_question(
    said: str, kind: ArgumentType, *, observed_kinds: Collection[str] = (),
) -> Held | None:
    """Read a closed polar presence question about an exact written operand."""
    from core.language.search_request import asks_to_check

    written = _written_in(said)
    if len(written) != 1:
        return None
    sort, value, start, end = written[0]
    probe = Held(value, sort, "existential subject", "what was said", (start, end), clause_content=ClauseContent.DIRECT_OPERAND,
                 utterance_digest=hashlib.sha256(said.encode()).hexdigest())
    if not _has_the_semantic_type(probe, kind):
        return None

    plain, begins = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    markers = [word for word in doc if word.idx - ahead in begins]
    if len(markers) != 1:
        return None
    subject, = markers
    copula = subject.head
    extra = set()
    if subject.dep_ == "pobj" and copula.dep_ == "prep" and copula.lemma_ == "at" and observed_kinds:
        locator = copula
        verb = locator.head.head if locator.head.dep_ == "attr" else locator.head
        descriptions = [
            word for word in verb.children if word.dep_ == "attr"
            and (word.lemma_ in observed_kinds or (word.pos_ == "PRON" and "Ind" in word.morph.get("PronType")))
        ]
        there = [word for word in verb.children if word.dep_ == "expl" and word.tag_ == "EX"]
        if (verb.dep_ == "ROOT" and verb.lemma_ == "be" and "Pres" in verb.morph.get("Tense")
                and len(descriptions) == 1 and len(there) == 1 and locator.head in (verb, descriptions[0])
                and said.rstrip().endswith("?")):
            description, = descriptions
            covered = {verb.i, subject.i, locator.i, description.i, there[0].i}
            covered.update(word.i for noun in (description, subject) for word in noun.children
                           if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
            if all(word.i in covered or word.is_space or word.is_punct for word in doc if word.idx >= ahead):
                return probe
    if (subject.dep_ == "pobj" and copula.dep_ == "prep" and copula.lemma_ == "at"
            and copula.head.lemma_ == "exist"):
        locator, copula = copula, copula.head
        quantifiers = [word for word in copula.children if word.dep_ == "nsubj" and word.pos_ == "PRON"
                       and "Ind" in word.morph.get("PronType") and not tuple(word.children)]
        if len(quantifiers) != 1:
            return None
        extra = {locator.i, quantifiers[0].i}
    if subject.dep_ in {"nsubj", "appos"} and observed_kinds:
        # An exact address after a definite resource noun names the same
        # observed object. The parser may treat both as subjects.
        root = copula if subject.dep_ == "nsubj" else copula.head
        descriptions = [noun for noun in root.children if noun != subject and noun.dep_ == "nsubj"
                        and noun.lemma_ in observed_kinds and "Sing" in noun.morph.get("Number")
                        and noun.i < subject.i]
        if len(descriptions) == 1:
            noun, = descriptions
            articles = [word for word in noun.children if word.dep_ == "det" and "Def" in word.morph.get("Definite")
                        and "Art" in word.morph.get("PronType")]
            if (len(articles) == 1 and (subject.dep_ == "nsubj" or copula == noun)
                    and all(word.dep_ == "det" and word.head == subject for word in doc[noun.i + 1:subject.i])):
                extra.update((noun.i, articles[0].i))
                copula = root
    if (subject.dep_ == "nsubj" or extra) and copula.lemma_ == "exist" and copula.dep_ == "ROOT":
        auxiliary = [word for word in copula.children if word.dep_ == "aux" and word.lemma_ == "do"
                     and "Pres" in word.morph.get("Tense") and word.i < subject.i]
        if len(auxiliary) != 1 or not said.rstrip().endswith("?"):
            return None
        terms = {subject.i, copula.i, auxiliary[0].i, *extra, *(word.i for word in subject.children if word.dep_ == "det")}
        covered = {word.i for word in doc if word.idx >= ahead and not (word.is_space or word.is_punct)}
        return probe if covered == terms else None
    if subject.dep_ not in {"nsubj", "attr"} or copula.lemma_ != "be" or "Pres" not in copula.morph.get("Tense"):
        return None
    there = [word for word in (*copula.children, *subject.children) if word.dep_ in {"expl", "advmod"}
             and word.lemma_.casefold() == "there"]
    if len(there) != 1:
        return None
    # A literal presence test is independent of how the predicate is
    # qualified. Admit only the existential clause itself and, optionally,
    # a request the existing verification reader reads as its wrapper.
    terms = {subject.i, there[0].i, copula.i, *(word.i for word in subject.children if word.dep_ == "det")}
    inner = {word.i for word in copula.subtree if not (word.is_space or word.is_punct or word.dep_ == "mark")}
    if inner != terms:
        return None
    if copula.dep_ == "ROOT":
        return probe if said.rstrip().endswith("?") else None
    if copula.head.i not in requested_predicates(doc) or doc[0].sent.root.i != copula.head.i:
        return None
    checked = asks_to_check(said, explicit_only=True)
    lo, hi = min(terms), max(terms)
    clause_start = _back(written, doc[lo].idx - ahead)
    clause_end = _back(written, doc[hi].idx + len(doc[hi].text) - ahead)
    return probe if checked.only_explicit_claim and checked.claim == said[clause_start:clause_end] else None




def literal_container_membership(
    said: str, kind: ArgumentType, *, enumeration: str, locations: Collection[str],
    member_kinds: Collection[str] = (), container_kind: str = "",
) -> tuple[Held, Held | None] | None:
    """Read an enumeration or membership question grounded in one literal container."""
    written = _written_in(said)
    if len(written) != 1:
        return None
    sort, value, start, end = written[0]
    operand = Held(value, sort, "the container whose members were requested", "what was said", (start, end),
                   utterance_digest=hashlib.sha256(said.encode()).hexdigest(),
                   clause_content=ClauseContent.DIRECT_OPERAND)
    if not _has_the_semantic_type(operand, kind):
        return None
    plain, offsets = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    root = next(doc.sents).root
    question = root.lemma_ == "be" and "Pres" in root.morph.get("Tense") and said.rstrip().endswith("?")
    if not question and (root.lemma_ != enumeration or requested_predicates(doc) != {root.i}
                         or the_verbs_asked_of_her(plain) != [enumeration]):
        return None
    members = [word for word in root.children if (
        word.dep_ == "nsubj" and word.lemma_ in member_kinds if question
        else word.dep_ in {"obj", "dobj"} and (
            word.lemma_ in member_kinds or ("Ind" in word.morph.get("PronType") and word.lemma_ == "everything")
        )
    )]
    places = [word for word in doc if word.idx - ahead in offsets]
    if len(members) != 1 or len(places) != 1:
        return None
    (member,), (place,) = members, places
    enclosing = place.head if (place.dep_ == "compound" and place.head.lemma_ == container_kind) else place
    locator = enclosing.head
    if enclosing.dep_ != "pobj" or locator.dep_ != "prep" or locator.lemma_ not in locations:
        return None
    if locator.head not in (root, member):
        return None
    covered = {root.i, member.i, locator.i, place.i, enclosing.i}
    if question:
        interrogatives = [word for word in member.children if word.dep_ == "det" and word.tag_ in {"WP", "WDT"}]
        if len(interrogatives) != 1:
            return None
        covered.add(interrogatives[0].i)
    covered.update(word.i for noun in (member, place, enclosing) for word in noun.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if any(word.i not in covered and not (word.is_punct or word.is_space or (
            not question and word.head == root and word.dep_ in {"nsubj", "aux", "intj"}))
           for word in doc if word.idx >= ahead):
        return None
    if member.lemma_ not in member_kinds:
        return operand, None
    span = (_back(written, member.idx - ahead), _back(written, member.idx + len(member.text) - ahead))
    return operand, Held(member.lemma_, "words", "kind of member requested", operand.source, span,
                         utterance_digest=operand.utterance_digest)




def literal_ordered_replacement(
    said: str, kind: ArgumentType, fields: Mapping[str, Any],
) -> tuple[Held, Held, dict[str, tuple[Any, Held]]] | None:
    """Read a literal replacement inside an interval of a named resource."""
    written = _written_in(said)
    literals = [row for row in written if row[0] != "number"]
    if len(literals) != 2 or literals[1][0] != "quoted words":
        return None
    plain, begins = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    root = next(doc.sents).root
    if (root.lemma_ != "replace" or requested_predicates(doc) != {root.i}
            or the_verbs_asked_of_her(plain) != ["replace"]):
        return None
    participants = [
        token for token in doc if (index := begins.get(token.idx - ahead)) is not None
        and written[index][0] != "number"
    ]
    if len(participants) != 2:
        return None
    locator, replacement = participants
    for part, relation in ((locator, "in"), (replacement, "with")):
        if (part.dep_ != "pobj" or part.head.dep_ != "prep"
                or part.head.lemma_ != relation):
            return None
    if (locator.head.head != root or replacement.head.head not in (root, locator)
            or root.i >= replacement.i):
        return None
    input_values: dict[str, tuple[Any, Held]] = {}
    gaps: dict[str, str] = {}
    _addressed_intervals(said, held_in(said), fields, (), input_values, gaps, {})
    if gaps or len(input_values) != 2:
        return None
    intervals = {part.construction_span for _, part in input_values.values()}
    if len(intervals) != 1 or None in intervals:
        return None
    interval = next(iter(intervals))
    assert interval is not None
    covered = {root.i, locator.i, locator.head.i, replacement.i, replacement.head.i}
    covered.update(word.i for noun in participants for word in noun.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if any(word.i not in covered and not (word.is_space or word.is_punct
                or (word.head == root and word.dep_ in {"nsubj", "aux", "intj"})
                or interval[0] <= _back(written, word.idx - ahead) < interval[1])
           for word in doc if word.idx >= ahead):
        return None
    digest = hashlib.sha256(said.encode()).hexdigest()

    def observed(item: tuple[str, str, int, int], relation: ClauseContent) -> Held:
        sort, value, start, end = item
        return Held(value, sort, relation.value, "what was said", (start, end),
                    utterance_digest=digest, clause_content=relation)

    target = observed(literals[0], ClauseContent.DIRECT_OPERAND)
    payload = observed(literals[1], ClauseContent.QUOTATION)
    return (target, payload, input_values) if _has_the_semantic_type(target, kind) else None


def literal_owned_referent(
    said: str, kind: ArgumentType, *, nominal_class: str,
) -> tuple[str, Held] | None:
    """Resolve a unary instruction against its sole positive, same-turn referent."""
    from core.language.concepts import object_class_of

    written = _written_in(said)
    if len(written) != 1:
        return None
    sort, value, start, end = written[0]
    operand = Held(value, sort, "the stated referent", "what was said", (start, end),
                   utterance_digest=hashlib.sha256(said.encode()).hexdigest(),
                   clause_content=ClauseContent.DIRECT_OPERAND)
    if not _has_the_semantic_type(operand, kind):
        return None
    plain, starts = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None:
        return None
    sentences = tuple(doc.sents)
    if len(sentences) != 2:
        return None
    affirmation, instruction = sentences
    possession, action = affirmation.root, instruction.root
    if (possession.lemma_ != "have" or "Pres" not in possession.morph.get("Tense")
            or requested_predicates(doc) != {action.i}):
        return None
    names = object_class_of(nominal_class) or frozenset({nominal_class})
    resources = [
        word for word in possession.children if word.dep_ in {"obj", "dobj"}
        and word.lemma_.casefold() in names and "Sing" in word.morph.get("Number")
    ]
    speakers = [word for word in possession.children if word.dep_ == "nsubj" and word.pos_ == "PRON"
                and "1" in word.morph.get("Person") and "Sing" in word.morph.get("Number")]
    locations = [word for word in affirmation if word.idx - ahead in starts and word.dep_ == "pobj"
                 and word.head.dep_ == "prep" and word.head.lemma_ == "at"]
    if len(resources) != 1 or len(speakers) != 1 or len(locations) != 1:
        return None
    resource, = resources
    locator, = locations
    if locator.head.head not in (possession, resource):
        return None
    assertion_terms = {possession.i, speakers[0].i, resource.i, locator.i, locator.head.i}
    assertion_terms.update(word.i for part in (resource, locator) for word in part.children
                           if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if any(word.i not in assertion_terms and not (word.is_punct or word.is_space) for word in affirmation):
        return None
    pronouns = [word for word in action.children if word.dep_ in {"obj", "dobj"} and word.pos_ == "PRON"
                and "3" in word.morph.get("Person") and "Sing" in word.morph.get("Number")
                and "Neut" in word.morph.get("Gender")]
    if len(pronouns) != 1:
        return None
    pronoun, = pronouns
    if any(word.i not in {action.i, pronoun.i} and not (word.is_punct or word.is_space or (
            word.head == action and word.dep_ == "intj"))
           for word in instruction):
        return None
    return action.lemma_.casefold(), operand


def literal_ordered_selection(
    said: str, kind: ArgumentType, *, unit: str, result_kind: str | None = None,
) -> tuple[Held, Held, Held] | None:
    """Prove the requested closed interval of a typed resource."""
    from core.conversation.request_coverage import _count_value

    written = _written_in(said)
    plain, starts = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    root = next(doc.sents).root
    if requested_predicates(doc) != {root.i} or directed_predicates(doc) != {root.i}:
        return None
    if root.lemma_ not in {"read", "show"}:
        return None
    locations = [word for word in doc if (index := starts.get(word.idx - ahead)) is not None
                 and written[index][0] != "number" and word.dep_ == "pobj"
                 and word.head.dep_ == "prep" and word.head.lemma_ in {"of", "in", "from"}]
    axes = [word for word in root.children if word.lemma_.casefold() == unit and word.dep_ in {"dobj", "obj", "ccomp"}]
    result_terms: set[int] = set()
    result_heads: set[Any] = set()
    if not axes and result_kind is not None:
        results = [noun for noun in root.children if noun.dep_ in {"dobj", "obj"} and noun.lemma_ == result_kind]
        if len(results) == 1:
            result, = results
            located = [(edge, noun) for owner in (result, root) for edge in owner.children
                       if edge.i > result.i and edge.dep_ == "prep" and edge.lemma_ == "on"
                       for noun in edge.children if noun.dep_ == "pobj" and noun.lemma_ == unit]
            if len(located) == 1:
                (relation, axis), = located
                axes = [axis]
                result_heads.add(result)
                result_terms.update((result.i, relation.i))
                result_terms.update(word.i for word in result.children
                                    if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if len(locations) != 1 or len(axes) != 1:
        return None
    place, = locations
    axis, = axes
    recipients = [
        word for word in doc if word.pos_ == "PRON" and "1" in word.morph.get("Person")
        and "Sing" in word.morph.get("Number") and "Acc" in word.morph.get("Case")
        and root.i < word.i < axis.i
        and ((word.head == root and word.dep_ in {"dative", "iobj"})
             or (word.head == axis and axis.dep_ == "ccomp" and word.dep_ == "nsubj" and word.i + 1 == axis.i))
    ]
    if len(recipients) > 1:
        return None
    sort, value, begin, end = written[starts[place.idx - ahead]]
    digest = hashlib.sha256(said.encode()).hexdigest()
    source = Held(value, sort, "resource whose interval was requested", "what was said", (begin, end),
                  utterance_digest=digest, clause_content=ClauseContent.DIRECT_OPERAND)
    if not _has_the_semantic_type(source, kind):
        return None
    covered = {root.i, axis.i, place.i, place.head.i, *result_terms, *(word.i for word in recipients)}
    interval_heads = {axis, root, *result_heads}
    covered.update(word.i for word in axis.lefts if word.dep_ == "advmod" and word.lemma_ in {"just", "only"})
    covered.update(word.i for word in place.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))

    def raw(word: Any) -> tuple[int, int]:
        return _back(written, word.idx - ahead), _back(written, word.idx + len(word.text) - ahead)

    ordinal = [word for word in axis.lefts if word.lemma_ == "first" and word.dep_ == "amod"]
    extents = [word for word in axis.lefts if word.dep_ == "nummod" and word.like_num]
    if ordinal:
        if (place.head.head not in interval_heads or len(ordinal) != 1 or len(extents) != 1
                or not ordinal[0].i < extents[0].i < axis.i < place.head.i):
            return None
        count = _count_value(extents[0].text)
        if count is None or count < 1:
            return None
        lower, upper = (1, raw(ordinal[0])), (count, raw(extents[0]))
        covered.update((ordinal[0].i, extents[0].i))
        covered.update(word.i for word in axis.lefts if
                       word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    else:
        following = doc[axis.i + 1:place.head.i]
        if len(following) not in {1, 3}:
            return None
        last = following[-1]
        if place.head.head not in interval_heads | {last}:
            return None
        interval = re.fullmatch(r"([0-9]{1,12})[-–]([0-9]{1,12})", last.text)
        if interval is not None and last.i == axis.i + 1 and last.head in interval_heads:
            range_begin, _ = raw(last)
            lower = int(interval[1]), (range_begin + interval.start(1), range_begin + interval.end(1))
            upper = int(interval[2]), (range_begin + interval.start(2), range_begin + interval.end(2))
            covered.add(last.i)
        else:
            if last.i != axis.i + 3:
                return None
            first, bridge, last = following
            linked = (first.head in interval_heads and last.dep_ == "pobj" and last.head == bridge
                      and bridge.dep_ == "prep" and bridge.head in interval_heads)
            quantifies = (first.head == last and first.dep_ == "quantmod" and bridge.head == last
                          and bridge.dep_ == "quantmod" and last.head in interval_heads)
            if (not (linked or quantifies) or bridge.lemma_ not in {"through", "to"}
                    or not first.like_num or not last.like_num):
                return None
            low, high = _count_value(first.text), _count_value(last.text)
            if low is None or high is None:
                return None
            lower, upper = (low, raw(first)), (high, raw(last))
            covered.update((first.i, bridge.i, last.i))
        if not 1 <= lower[0] <= upper[0]:
            return None
    if any(word.i not in covered and not (word.is_punct or word.is_space or (
            word.head == root and word.dep_ in {"nsubj", "aux", "intj"}))
           for word in doc if word.idx >= ahead):
        return None
    endpoints = tuple(
        Held(str(value), "number", f"{unit} interval endpoint", source.source, span, utterance_digest=digest,
             interval_endpoint=IntervalEndpoint(unit, side))
        for side, (value, span) in zip(("lower", "upper"), (lower, upper), strict=True)
    )
    return source, endpoints[0], endpoints[1]

def literal_content_readback(said: str, kind: ArgumentType) -> Held | None:
    """Bind a resource opened so its contents can be reported to the requester."""
    written = _written_in(said)
    if len(written) != 1:
        return None
    plain, offsets = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None:
        return None
    markers = [word for word in doc if word.idx - ahead in offsets]
    if len(markers) != 1:
        return None
    resource, = markers
    opening = resource.head
    if resource.dep_ not in {"dobj", "obj"} or opening.dep_ != "ROOT" or opening.lemma_ != "open":
        return None
    predicates = requested_predicates(doc)
    if opening.i not in predicates or len(predicates) != 2:
        return None
    other, = predicates - {opening.i}
    report = doc[other]
    # The report either coordinates with the opening or is the very next
    # sentence. The literal resource must be the only possible antecedent.
    sentences = tuple(doc.sents)
    if len(sentences) == 1 and report.dep_ == "conj" and report.head == opening and report.lemma_ == "show":
        reports = [word for word in report.children if word.dep_ == "ccomp"]
        recipients = [word for word in report.children if word.dep_ in {"dobj", "iobj", "obj", "dative"}
                      and "1" in word.morph.get("Person") and "Sing" in word.morph.get("Number")]
        if len(reports) != 1 or len(recipients) != 1:
            return None
        contents, = reports
        conjunctions = [word for word in opening.children if word.dep_ == "cc" and word.lemma_ == "and"]
        if len(conjunctions) != 1:
            return None
        delivery = {report.i, recipients[0].i, conjunctions[0].i}
    elif len(sentences) == 2 and sentences[0].root == opening and sentences[1].root == report:
        contents = report
        delivery = {word.i for word in contents.children if word.dep_ == "aux" and word.lemma_ == "do"}
    else:
        return None
    if contents.lemma_ != "say":
        return None
    subjects = [word for word in contents.children if word.dep_ == "nsubj" and word.pos_ == "PRON"
                and "3" in word.morph.get("Person") and "Neut" in word.morph.get("Gender")
                and "Sing" in word.morph.get("Number")]
    objects = [word for word in contents.children if word.dep_ in {"dobj", "obj"} and word.tag_ == "WP"
               and word.lemma_ == "what"]
    if len(subjects) != 1 or len(objects) != 1:
        return None
    covered = {resource.i, opening.i, contents.i, subjects[0].i, objects[0].i, *delivery}
    covered.update(word.i for word in resource.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in doc if word.idx >= ahead):
        return None
    sort, value, start, end = written[0]
    source = Held(value, sort, "resource whose contents were requested", "what was said", (start, end),
                  utterance_digest=hashlib.sha256(said.encode()).hexdigest(), clause_content=ClauseContent.DIRECT_OPERAND)
    return source if _has_the_semantic_type(source, kind) else None


def literal_transfer_disposition(
    said: str, kind: ArgumentType, *, transfers: Mapping[str, bool] | None = None,
) -> tuple[Held, Held, bool] | None:
    """Compose a transfer between literal addresses with an explicit retention clause."""
    written = _written_in(said)
    if len(written) != 2:
        return None
    plain, offsets = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None:
        return None
    sentences = tuple(doc.sents)
    if len(sentences) not in {1, 2}:
        return None
    literals = [word for word in doc if word.idx - ahead in offsets]
    if len(literals) != 2:
        return None
    origin, destination = literals
    locator = destination.head
    transfer = locator.head
    declared = (transfers or {}).get(transfer.lemma_)
    if (origin.dep_ not in {"dobj", "obj"}
            or destination.dep_ != "pobj" or locator.dep_ != "prep"
            or locator.lemma_ not in ({"to", "into", "as"} if declared is not None else {"to"})
            or (declared is None and transfer.lemma_ != "send")):
        return None

    def refers_back(word: Any) -> bool:
        return (word.pos_ == "PRON" and "3" in word.morph.get("Person")
                and "Neut" in word.morph.get("Gender")
                and "Sing" in word.morph.get("Number"))

    first = sentences[0].root
    retention_first = origin.head == first and transfer != first
    referents = []
    if retention_first:
        keep = first
        original = origin
        referents = [word for word in transfer.children if word.dep_ in {"dobj", "obj"}
                     and refers_back(word)]
        if len(referents) != 1 or transfer.i <= origin.i:
            return None
    else:
        if transfer != origin.head or transfer != first:
            return None
        retention = ([sentences[1].root] if len(sentences) == 2 else
                     [word for word in transfer.children if word.dep_ == "conj"])
        if len(retention) != 1:
            return None
        keep, = retention
        originals = [word for word in keep.children if word.dep_ in {"dobj", "obj"}
                     and word.lemma_ == "original"]
        if len(originals) != 1:
            return None
        original, = originals

    second = transfer if retention_first else keep
    if len(sentences) == 2:
        if second != sentences[1].root:
            return None
        conjunction = []
    else:
        # A parser can attach coordination to the free-relative verb. The
        # relative must itself belong to the retained source.
        head = second.head
        if second.dep_ != "conj" or (
            head != first and not (
                retention_first and head.head in (original, keep)
                and head.dep_ in {"relcl", "advcl", "ccomp"}
            )
        ):
            return None
        conjunction = [word for word in head.children
                       if word.dep_ == "cc" and word.lemma_ == "and"]
        if len(conjunction) != 1:
            return None

    definite = [word for word in original.children if word.dep_ == "det" and "Def" in word.morph.get("Definite")]
    if len(definite) != 1:
        return None
    negation = [word for word in keep.children if word.dep_ == "neg" and "Neg" in word.morph.get("Polarity")]
    auxiliary = [word for word in keep.children if word.dep_ == "aux" and word.lemma_ == "do"]
    if len(negation) > 1 or len(negation) != len(auxiliary):
        return None
    if retention_first and negation:
        return None
    location = set()
    if keep.lemma_ in {"keep", "leave"} and not negation:
        for relative in (*original.children, *keep.children):
            if relative.dep_ not in {"relcl", "advcl", "ccomp"} or relative.lemma_ != "be" or "Pres" not in relative.morph.get("Tense"):
                continue
            members = tuple(word for word in relative.children if word != second and word not in conjunction)
            locatives = [word for word in members if word.tag_ == "WRB" and word.lemma_ == "where"]
            subjects = [word for word in members if word.dep_ == "nsubj" and refers_back(word)]
            if len(members) == 2 and len(locatives) == len(subjects) == 1:
                location.update(word.i for word in (relative, *members))
        if keep.lemma_ == "leave" and len(location) != 3:
            return None
        if retention_first and second.head != first and second.dep_ == "conj" and second.head.i not in location:
            return None
    elif keep.lemma_ != "keep":
        return None
    preserves = not negation
    if declared is not None and declared != preserves:
        return None
    expected = {transfer.i} if negation else {transfer.i, keep.i}
    if requested_predicates(doc) != expected:
        return None
    covered = {word.i for word in (origin, transfer, locator, destination, keep, original,
                                  *conjunction, *definite, *negation, *auxiliary, *referents)}
    covered.update(location)
    covered.update(word.i for word in transfer.children if word.dep_ in {"nsubj", "aux", "intj"})
    covered.update(word.i for word in transfer.children if word.dep_ == "prt" and word.lemma_ == "over")
    covered.update(word.i for target in literals for word in target.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in doc if word.idx >= ahead):
        return None
    digest = hashlib.sha256(said.encode()).hexdigest()
    clause_at = _back(written, transfer.idx - ahead)
    source, target = (
        Held(value, sort, "literal transfer endpoint", "what was said", (start, end), utterance_digest=digest,
             clause_content=role, clause_at=clause_at, construction_span=span)
        for (sort, value, start, end), role, span in zip(
            written, (ClauseContent.DIRECT_OPERAND, PrepositionalOperand(locator.lemma_)),
            (None, (_back(written, locator.idx - ahead), written[1][3])), strict=True,
        )
    )
    if source.value == target.value or any(not _has_the_semantic_type(point, kind) for point in (source, target)):
        return None
    return source, target, preserves


@dataclass(frozen=True, slots=True)
class ResourceRevision:
    """A closed change to a resource's identity, location, or complete content."""

    source: Held
    destination: Held | None = None
    replacement: Held | None = None
    retains_source: bool = False
    destination_mode: Literal["exact", "directory"] | None = None


def ambiguous_replica_addresses(said: str, kind: ArgumentType) -> tuple[str, str] | None:
    """Observe the two addresses when a name may modify either a replica or its source."""
    written = _written_in(said)
    if len(written) != 2:
        return None
    plain, offsets = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    root = next(doc.sents).root
    if root.lemma_ != "make" or requested_predicates(doc) != {root.i}:
        return None
    copies = [word for word in root.children if word.lemma_ == "copy" and word.dep_ in {"obj", "dobj"}]
    if len(copies) != 1:
        return None
    copy, = copies
    markers = [word for word in doc if word.idx - ahead in offsets]
    if len(markers) != 2:
        return None
    source, name = markers
    part, naming = source.head, name.head
    if (source.dep_ != "pobj" or part.dep_ != "prep" or part.lemma_ != "of" or part.head != copy
            or naming.lemma_ != "call" or naming.dep_ != "acl" or naming.tag_ != "VBN"
            or naming.head not in (copy, source) or name.dep_ not in {"obj", "dobj", "oprd"}):
        return None
    covered = {root.i, copy.i, source.i, name.i, part.i, naming.i}
    covered.update(word.i for noun in (copy, source, name) for word in noun.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    if any(word.i not in covered and not (word.is_space or word.is_punct) for word in doc if word.idx >= ahead):
        return None
    source, destination = (
        value if _has_the_semantic_type(Held(value, sort, "", "what was said", (start, end)), kind) else ""
        for sort, value, start, end in written
    )
    if source and destination and source != destination:
        return source, destination
    return None


def literal_resource_revision(
    said: str, kind: ArgumentType, *, transfers: Mapping[str, bool] | None = None,
) -> ResourceRevision | None:
    """Read a complete resource revision with typed, literal participants.

    Renaming changes the address of the same resource. Duplication creates a
    replica under a second address. A backup preserves the original and
    places a replica in the designated store. Erasure has the resource itself
    as its patient. Overwriting supplies a complete replacement of its content.
    """
    written = _written_in(said)
    if len(written) not in {1, 2}:
        return None
    plain, offsets = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    entities = [word for word in doc if word.idx - ahead in offsets]
    if len(entities) != len(written):
        return None
    patient, *others = entities
    act = patient.head
    if (patient.dep_ not in {"dobj", "obj"} or act.dep_ != "ROOT"
            or requested_predicates(doc) != {act.i}):
        return None
    covered = {act.i, *(word.i for word in entities)}
    addressees = [word for word in act.children if word.dep_ == "nsubj" and word.pos_ == "PRON"
                  and "2" in word.morph.get("Person")]
    if len(addressees) == 1:
        covered.add(addressees[0].i)
        covered.update(word.i for word in act.children if word.dep_ == "aux" and word.tag_ == "MD")
    nominal_heads = {word.i for word in entities}

    def complete() -> bool:
        return all(
            word.i in covered or word.is_space or word.is_punct or (
                word.dep_ == "det" and word.head.i in nominal_heads and "Art" in word.morph.get("PronType")
            )
            for word in doc if word.idx >= ahead
        )

    digest = hashlib.sha256(said.encode()).hexdigest()
    clause_at = _back(written, act.idx - ahead)

    def observed(which: int, role: ClauseContent | PrepositionalOperand, construction: tuple[int, int] | None = None) -> Held:
        sort, value, start, end = written[which]
        return Held(value, sort, "typed resource revision", "what was said", (start, end), utterance_digest=digest,
                    clause_content=role, clause_at=clause_at, construction_span=construction)

    source = observed(0, ClauseContent.DIRECT_OPERAND)
    if not _has_the_semantic_type(source, kind):
        return None
    if not others:
        return ResourceRevision(source) if act.lemma_ == "erase" and complete() else None
    target, = others
    if act.lemma_ == "overwrite":
        # The content carrier addresses the quotation even when the parser
        # attaches it directly to the action instead of to the carrier.
        carriers = [word for edge in act.children if edge.dep_ == "prep" and edge.lemma_ == "with"
                    for word in edge.children if word.dep_ == "pobj" and word.lemma_ == "word"]
        if written[1][0] != "quoted words" or len(carriers) != 1:
            return None
        carrier, = carriers
        if (target.head not in (carrier, act) or carrier.i + 1 >= target.i
                or any(not (word.dep_ == "det" and word.head == target or word.is_punct)
                       for word in doc[carrier.i + 1:target.i])):
            return None
        covered.update((carrier.i, carrier.head.i))
        nominal_heads.add(carrier.i)
        payload = observed(1, ClauseContent.QUOTATION)
        return ResourceRevision(source, replacement=payload) if complete() else None

    locator = target.head
    if target.dep_ != "pobj" or locator.dep_ != "prep" or locator.head not in (act, patient):
        return None
    if act.lemma_ == "rename" and locator.lemma_ == "to":
        retains = False
        destination_mode = "exact"
    elif act.lemma_ == "duplicate" and locator.lemma_ == "as":
        retains = True
        destination_mode = "exact"
    elif act.lemma_ == "back" and locator.lemma_ == "into":
        particle = [word for word in act.children if word.dep_ == "prt" and word.lemma_ == "up"]
        if len(particle) != 1:
            return None
        covered.add(particle[0].i)
        retains = True
        destination_mode = "directory"
    elif transfers is not None and act.lemma_ in transfers and locator.lemma_ in {"to", "into", "as"}:
        retains = transfers[act.lemma_]
        destination_mode = None
    else:
        return None
    covered.add(locator.i)
    destination = observed(1, PrepositionalOperand(locator.lemma_), (_back(written, locator.idx - ahead), written[1][3]))
    if destination.value == source.value or not _has_the_semantic_type(destination, kind) or not complete():
        return None
    return ResourceRevision(source, destination, retains_source=retains, destination_mode=destination_mode)



def addressed_text_request(
    said: str, kind: ArgumentType, *, predicate: str, preposition: str, content_field: Any = None,
) -> tuple[Held, Held | None] | None:
    """Read an exact destination and distinguish supplied text from a description."""
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if root.lemma_ != predicate or requested_predicates(document) != {root.i}:
        return None
    observations = held_in(said)
    if len(written) == 2 and content_field is not None:
        roles = {label for role in _argument_metadata(content_field) if isinstance(role, ArgumentRole)
                 for label in (role.label, role.designation) if label}
        named = _literal_content_at_destination(said, kind, preposition, document, root, ahead, written, begins,
                                                observations, roles)
        if named is not None:
            return named
    destinations = [
        item for item in observations if item.clause_content == PrepositionalOperand(preposition)
        and _has_the_semantic_type(item, kind) and item.construction_span is not None
    ]
    if not destinations and len(written) == 1:
        # When the locator is attached to a content modifier, recognize
        # the stated file but leave the wording open. This recovery never
        # admits an effect.
        addresses = [item for item in observations if _has_the_semantic_type(item, kind) and item.at is not None]
        locators = [word for word in document if word.idx - ahead in begins and word.dep_ == "pobj"
                    and word.head.dep_ == "prep" and word.head.lemma_ == preposition
                    and root in word.ancestors and word.right_edge.i == word.i]
        if len(addresses) == len(locators) == 1:
            target, = addresses
            locator, = locators
            destinations = [replace(target, construction_span=(_back(written, locator.head.idx - ahead), target.at[1]))]
    if len(destinations) != 1:
        return None
    destination, = destinations
    objects = [word for word in root.children if word.dep_ in {"dobj", "obj"}]
    if len(objects) != 1:
        return None
    object_terms = tuple(objects[0].subtree)
    if any(word.pos_ in {"VERB", "AUX"} for word in object_terms):
        return None

    def at(word: Any) -> int:
        return _back(written, word.idx - ahead)

    begin, end = destination.construction_span
    if any(word.i != root.i and word not in object_terms
           and not (word.is_punct or word.is_space or begin <= at(word) < end
                    or (word.head == root and word.dep_ in {"aux", "nsubj", "intj"}))
           for word in document if word.idx >= ahead):
        return None
    quotes = [
        item for item in observations if item.sort == "quoted words"
        and item.clause_content is ClauseContent.DIRECT_OPERAND
    ]
    target = replace(destination, clause_content=ClauseContent.DIRECT_OPERAND)
    if not quotes and len(written) == 1:
        return target, None
    if len(quotes) != 1 or len(written) != 2:
        return None
    payload, = quotes
    if any(not (word.dep_ == "det" and word.head == objects[0] or word == objects[0]) for word in object_terms):
        return None
    return target, replace(payload, clause_content=ClauseContent.QUOTATION)


def _literal_content_at_destination(
    said: str, kind: ArgumentType, preposition: str, document: Any, root: Any, ahead: int,
    written: Sequence[tuple[str, str, int, int]], begins: Mapping[int, int], observations: Sequence[Held],
    roles: Collection[str],
) -> tuple[Held, Held] | None:
    """Recognize a schema-named content noun followed by its quoted value."""
    if written[0][0] != "quoted words" or the_verbs_asked_of_her(document.text) != [root.lemma_]:
        return None
    literals = {begins[word.idx - ahead]: word for word in document if word.idx - ahead in begins}
    if literals.keys() != {0, 1}:
        return None
    quoted, address = literals[0], literals[1]
    labels = [word for word in root.children if word.dep_ in {"dobj", "obj", "dative"}
              and word.pos_ == "NOUN" and word.lemma_ in roles and word.i < quoted.i]
    if len(labels) != 1:
        return None
    label, = labels
    attachment = quoted.head == root and quoted.dep_ in {"dobj", "obj"} or quoted.head == label and quoted.dep_ == "appos"
    locator = address.head
    if (not attachment or address.dep_ != "pobj" or locator.dep_ != "prep" or locator.lemma_ != preposition
            or locator.head not in (root, quoted) or not label.i < quoted.i < locator.i < address.i):
        return None
    covered = {root.i, label.i, quoted.i, locator.i, address.i}
    covered.update(word.i for noun in (label, quoted, address) for word in noun.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    covered.update(word.i for word in root.children if word.dep_ in {"aux", "nsubj", "intj"})
    if any(word.i not in covered and not (word.is_space or word.is_punct) for word in document if word.idx >= ahead):
        return None
    if not all(word.i in covered for word in document[label.i + 1:quoted.i]):
        return None
    payloads = [item for item in observations if item.at == written[0][2:] and item.value == written[0][1]
                and item.sort == "quoted words" and not (item.reference or item.outside or item.asks)]
    targets = [item for item in observations if item.at == written[1][2:] and item.value == written[1][1]
               and _has_the_semantic_type(item, kind) and not (item.reference or item.outside or item.asks)]
    if not payloads or not targets or len({item.source for item in (*payloads, *targets)}) != 1:
        return None
    target = replace(targets[0], clause_content=ClauseContent.DIRECT_OPERAND,
                     construction_span=(_back(written, locator.idx - ahead), written[1][3]))
    return target, replace(payloads[0], clause_content=ClauseContent.QUOTATION)

def source_of_requested_revision(
    said: str, kind: ArgumentType, *, predicate: str, revision_kind: str, source_relation: str,
) -> Held | None:
    """Keep a revision's source while leaving its destination and content unresolved."""
    written = _written_in(said)
    if len(written) != 1:
        return None
    plain, positions = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if (root.lemma_ != predicate or requested_predicates(document) != {root.i}
            or the_verbs_asked_of_her(document.text) != [predicate]):
        return None
    nouns = [word for word in root.children if word.dep_ in {"obj", "dobj"} and word.lemma_ == revision_kind]
    if len(nouns) != 1:
        return None
    revision, = nouns
    sources = [(edge, token) for edge in revision.children if edge.dep_ == "prep" and edge.lemma_ == source_relation
               for token in edge.children if token.dep_ == "pobj" and token.idx - ahead in positions]
    if len(sources) != 1:
        return None
    (edge, source), = sources
    covered = {root.i, revision.i, edge.i, source.i}
    covered.update(word.i for noun in (revision, source) for word in noun.children
                   if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    covered.update(word.i for word in revision.children if word.dep_ == "amod" and word.lemma_ == "new"
                   and not tuple(word.children))
    covered.update(word.i for word in root.children if word.dep_ in {"aux", "nsubj", "intj"})
    for recipient in root.children:
        if recipient.dep_ not in {"dative", "prep"} or recipient.lemma_ != "for":
            continue
        people = tuple(recipient.children)
        if (len(people) == 1 and people[0].dep_ == "pobj" and people[0].pos_ == "PRON"
                and "1" in people[0].morph.get("Person") and "Sing" in people[0].morph.get("Number")
                and not tuple(people[0].children)):
            covered.update((recipient.i, people[0].i))
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in document if word.idx >= ahead):
        return None
    (sort, value, begin, end), = written
    held = Held(value, sort, "source of the requested revision", "what was said", (begin, end),
                utterance_digest=hashlib.sha256(said.encode()).hexdigest())
    return held if _has_the_semantic_type(held, kind) else None


def literal_end_placement(
    said: str, kind: ArgumentType, *, declared_append: str, record_unit: str | None = None,
) -> tuple[Held, Held] | None:
    """Read a literal payload placed at the end of an exact ordered resource."""
    written = _written_in(said)
    if len(written) != 2:
        return None
    plain, offsets = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None
    entries = [word for word in doc if word.idx - ahead in offsets]
    if len(entries) != 2:
        return None
    operands = [word for word in entries if word.dep_ in {"dobj", "obj"} and word.head.dep_ == "ROOT"]
    if len(operands) != 1:
        return None
    payload, = operands
    if written[offsets[payload.idx - ahead]][0] != "quoted words":
        return None
    resource, = [word for word in entries if word != payload]
    predicate = payload.head
    belonging, endpoint = resource.head, resource.head.head
    placement = endpoint.head
    if requested_predicates(doc) != frozenset({predicate.i}) or resource.dep_ != "pobj" or belonging.dep_ != "prep":
        return None
    explicit_end = (placement.head == predicate and belonging.lemma_ == "of"
                    and endpoint.dep_ == "pobj" and endpoint.lemma_ == "end" and placement.dep_ == "prep")
    direct_append = predicate.lemma_ == declared_append and belonging.head == predicate and belonging.lemma_ == "to"
    if not (explicit_end or direct_append):
        return None
    # A directional complement also denotes placement when its governor
    # declares that effect. The preposition alone conveys no write authority.
    objects = [word for word in predicate.children if word.dep_ in {"dobj", "obj"} and word != payload]
    carrier = None
    if objects:
        if (len(objects) != 1 or objects[0].lemma_ != record_unit
                or objects[0].i + 1 != payload.left_edge.i and objects[0].i + 1 != payload.i
                or any(word.dep_ != "det" or "Art" not in word.morph.get("PronType") for word in objects[0].children)):
            return None
        carrier, = objects
    anchored_placement = placement.lemma_ == "onto"
    declared_direction = placement.lemma_ in {"to", "at"} and (predicate.lemma_ == declared_append or carrier is not None)
    if not (direct_append or anchored_placement or declared_direction):
        return None
    terms = {word.i for word in (predicate, payload, belonging, resource)}
    if explicit_end:
        terms.update((endpoint.i, placement.i))
    terms.update(
        word.i for word in predicate.children
        if word.dep_ == "nsubj" and "2" in word.morph.get("Person")
        or word.dep_ == "aux" and word.tag_ == "MD"
    )
    nominal_heads = {payload.i, resource.i}
    if explicit_end:
        nominal_heads.add(endpoint.i)
    if carrier is not None:
        nominal_heads.add(carrier.i)
        terms.add(carrier.i)
    if any(word.i not in terms and not (word.is_space or word.is_punct or (
        word.dep_ == "det" and word.head.i in nominal_heads and "Art" in word.morph.get("PronType")
    )) for word in doc if word.idx >= ahead):
        return None
    digest = hashlib.sha256(said.encode()).hexdigest()
    content, target = (
        Held(value, sort, "literal end placement", "what was said", (start, end), utterance_digest=digest,
             clause_content=role)
        for (sort, value, start, end), role in zip(
            (written[offsets[word.idx - ahead]] for word in (payload, resource)),
            (ClauseContent.QUOTATION, ClauseContent.DIRECT_OPERAND), strict=True,
        )
    )
    return (content, target) if _has_the_semantic_type(target, kind) else None


def _direct_identity_operand(
    said: str, observations: Sequence[Held], digest: str, *,
    kind: ArgumentType | None, references: ReferenceFrame | None, finds_out: bool,
) -> tuple[Held, ...]:
    written = _written_in(said)
    direct = _direct_operand(said, written)
    if direct is not None:
        begin, end, observed = direct
        return tuple(
            item for item in observations
            if item.at == (begin, end) and item.utterance_digest == digest and item.source
            and isinstance(item.value, str) and item.value == observed
            and not (item.outside or item.asks or item.reference or item.address_only or item.computation is not None)
        )
    if kind is None or references is None:
        return ()
    # A catalogued nominal can be tagged as the sentence's finite verb.
    # Read the same clause with that exact observed name masked, just as
    # we read a literal path or quote. No unobserved span becomes a name.
    document = parse(said)
    if document is None:
        return ()
    sentences = tuple(document.sents)
    if len(sentences) != 1 or requested_predicates(document):
        return ()
    root = sentences[0].root
    if root.pos_ != "VERB" or any(child.dep_ in {"aux", "auxpass", "neg"} for child in root.children):
        return ()
    begin, end = root.idx, root.idx + len(root.text)
    if any(begin < stop and start < end for _, _, start, stop in written):
        return ()
    identity = references.resolve_named(kind, root.text, finds_out=finds_out)
    if identity is None:
        return ()
    projected = sorted([*written, ("known identity", root.text, begin, end)], key=lambda item: item[2])
    if _direct_operand(said, projected) != (begin, end, root.text):
        return ()
    sources = {
        item.source for item in observations
        if item.utterance_digest == digest and item.source and not item.outside
    }
    return tuple(Held(root.text, "words", "the direct operand", source, (begin, end),
                      utterance_digest=digest) for source in sorted(sources))


def _command_operand(said: str, offset: int, observations: Sequence[Held], digest: str) -> tuple[Held, ...]:
    """Read the declared subcommand in grammatical position and retain source spans."""
    clause = said[offset:]
    literals = _written_in(clause)
    nominal = re.match(r"\S+\s+(\S+)", clause)
    if nominal is None:
        return ()
    start, stop = nominal.span(1)
    name = clause[start:stop]
    quoted = next((value for sort, value, lo, hi in literals if sort == "quoted words" and lo == start
                   and (hi >= stop or not clause[hi:stop].strip(".?!,"))), None)
    if quoted is not None:
        name = quoted
        stop = next(hi for sort, _, lo, hi in literals if sort == "quoted words" and lo == start)
    else:
        name = trim_sentence_punctuation(name)
        stop = start + len(name)
    if any(start < hi and lo < stop and (lo, hi) != (start, stop) for _, _, lo, hi in literals):
        return ()
    projected = sorted([*(row for row in literals if row[2:] != (start, stop)),
                        ("command operand", name, start, stop)], key=lambda row: row[2])
    if _direct_operand(clause, projected) != (start, stop, name):
        return ()
    doc, ahead = _read_as_asked(_in_plain_words(clause, projected)[0])
    if doc is None:
        return ()
    root = next(doc.sents).root
    covered = _caller_beneficiary_terms(root)
    courtesy_commas = {word.i - 1 for word in root.children if word.dep_ == "intj" and word.i > root.i
                       and doc[word.i - 1].text == ","}
    if any(
        word.idx >= ahead and _back(projected, word.idx - ahead) >= stop
        and not (word.i in covered or word.i in courtesy_commas or word.is_space
                 or word.text in {".", "!", "?"} or word.dep_ == "intj") for word in doc
    ):
        return ()
    span = start + offset, stop + offset
    sources = {item.source for item in observations if item.source and not item.outside
               and item.utterance_digest == digest}
    if not sources:
        # The literal came straight from `said`, which is also the source of
        # ordinary operation names. A parser that returned no other items did
        # not erase the original request.
        sources.add("what was said")
    return tuple(Held(name, "words", "the command operand", source, span,
                      utterance_digest=digest) for source in sorted(sources))


def _caller_beneficiary_terms(root: Any, operand: Any | None = None) -> set[int]:
    """Observe an explicit first-person beneficiary without changing an operand."""
    beneficiaries = [
        (edge, person) for governor in (root, operand) if governor is not None
        for edge in governor.children if edge.dep_ in {"prep", "dative"} and edge.lemma_ == "for"
        for person in edge.children if person.dep_ == "pobj" and person.pos_ == "PRON"
        and "1" in person.morph.get("Person") and "Sing" in person.morph.get("Number")
        and tuple(edge.children) == (person,) and not tuple(person.children)
    ]
    return {word.i for word in beneficiaries[0]} if len(beneficiaries) == 1 else set()



def _read_projected_resource(said: str, operation: str, role: ArgumentRole, info: Any) -> Held | None:
    """Recheck a resource expression after its instrument was independently bound."""
    for grammar in (PARSER, LARGE, UNIVERSAL):
        operand, _ = _declared_resource_operand(said, operation, role, info, grammar=grammar)
        if operand is not None:
            return operand
    return None


def _instrumented_command(
    said: str, command: CommandOperand, role: ArgumentRole, kind: ArgumentType, info: Any,
    *, grammar: str = PARSER,
) -> tuple[Held | None, bool]:
    """Read an operation whose instrument is the command's declared executable."""
    if len(command.introducer) != 2:
        return None, False
    executable, operation = command.introducer[0], command.introducer[-1]
    written = _written_in(said)
    quoted = len(written) == 1 and written[0][0] == "quoted words"
    plain, positions = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain, grammar=grammar)
    if document is None or len(tuple(document.sents)) != 1:
        return None, False
    root = next(document.sents).root
    # What is asked can hang from a verb of its own: in "I need you to install it", "need" is the root.
    requested = requested_predicates(document)
    asked = document[next(iter(requested))] if len(requested) == 1 else root
    if asked.pos_ != "VERB" or asked.lemma_ not in {operation, "use"}:
        if grammar != PARSER or not any(
            word.text.casefold() == executable and word.dep_ in {"dobj", "obj", "pobj"} for word in document
        ):
            return None, False
        for alternative in (LARGE, UNIVERSAL):
            operand, recognized = _instrumented_command(said, command, role, kind, info, grammar=alternative)
            if operand is not None or recognized:
                return operand, recognized
        return None, False
    if len(requested) != 1 or requested != directed_predicates(document):
        return None, False
    position, = requested
    directed = document[position]

    def named_instrument(token: Any) -> bool:
        return token.text.casefold() == executable and not tuple(token.children)

    if directed == root and root.lemma_ == operation and not any(kind != "quoted words" for kind, *_ in written):
        objects = tuple(word for word in root.children if word.dep_ in {"dobj", "obj"})
        adjuncts = [
            using for using in root.sent if using.lemma_ == "use" and using.tag_ == "VBG"
            and using.dep_ in {"advcl", "acl"} and tuple(using.subtree) == (using, using.right_edge)
            and using.right_edge.dep_ in {"obj", "dobj"} and named_instrument(using.right_edge)
            and (using.head == root or using.head in objects or using.head.idx - ahead in positions)
            and all(_back(written, using.idx - ahead) >= end for _, _, _, end in written)
            and all(word.is_space or word.is_punct or word.dep_ == "intj" and word.head == root
                    for word in document[using.right_edge.i + 1:])
        ]
        if len(adjuncts) == 1:
            using, = adjuncts
            start = _back(written, using.idx - ahead)
            projected = said[:start].rstrip()
            operation_start = _back(written, root.idx - ahead)
            readings = _command_operand(projected, operation_start, (), hashlib.sha256(said.encode()).hexdigest())
            operand = readings[0] if len(readings) == 1 and _has_the_semantic_type(readings[0], kind) else None
            if operand is None:
                operand = _read_projected_resource(projected, operation, role, info)
            if operand is not None:
                return replace(operand, utterance_digest=hashlib.sha256(said.encode()).hexdigest()), True

    covered = set()
    if directed != root:
        if (directed.head != root or "Pres" not in root.morph.get("Tense")
                or any(child.dep_ in {"aux", "auxpass", "neg"} for child in root.children)):
            return None, False
        covered.add(root.i)
        covered.update(child.i for child in root.children if child.dep_ in {"nsubj", "intj"}
                       or (child.dep_ in {"dobj", "obj"} and "2" in child.morph.get("Person")))
        root = directed
    covered.update((root.i, *(child.i for child in root.children if child.dep_ in {"aux", "nsubj", "intj"})))
    attached_instrument = None
    if root.lemma_ == operation:
        objects = [child for child in root.children if child.dep_ in {"dobj", "obj"}]
        object_locators = [prep for obj in objects for prep in obj.children
                           if obj.i + 1 == prep.i
                           and (obj.left_edge == obj or obj.idx - ahead in positions
                                and all(word.dep_ == "det" and word.head == obj for word in document[obj.left_edge.i:obj.i]))
                           and obj.right_edge == prep.right_edge]
        relations = [
            (prep, instrument) for prep in (*root.children, *object_locators)
            if prep.dep_ == "prep" and prep.lemma_ == "with"
            for instrument in prep.children if instrument.dep_ == "pobj" and named_instrument(instrument)
        ]
        if len(relations) != 1:
            return None, False
        (prep, instrument), = relations
        covered.update((prep.i, instrument.i))
        attached_instrument = prep.head if prep in object_locators else None
        action = root
        beneficiaries = _caller_beneficiary_terms(root)
        if quoted and all(
            part.i in beneficiaries or part.is_punct or part.is_space or (part.dep_ == "intj" and part.head == root)
            for part in document[instrument.i + 1:]
        ):
            boundary = _back(written, prep.idx - ahead)
            projected = said[:boundary].rstrip()
            operand = _read_projected_resource(projected, operation, role, info)
            if operand is not None:
                return replace(operand, utterance_digest=hashlib.sha256(said.encode()).hexdigest()), True
    elif root.lemma_ == "use":
        instruments = [word for word in root.children if word.dep_ in {"dobj", "obj"} and named_instrument(word)]
        actions = [child for child in root.children if child.dep_ == "xcomp" and child.lemma_ == operation]
        if len(instruments) != 1 or len(actions) != 1:
            return None, False
        action, = actions
        markers = [child for child in action.children if child.tag_ == "TO" and child.dep_ in {"aux", "mark"}]
        if len(markers) != 1 or any(word.dep_ == "neg" for word in action.children):
            return None, False
        covered.update((instruments[0].i, action.i, markers[0].i))
        if all(word.i in covered or word.is_space or word.is_punct or word in action.subtree
               for word in document if word.idx >= ahead):
            start = _back(written, action.idx - ahead)
            projected = said[start:]
            readings = _command_operand(projected, 0, (), hashlib.sha256(said.encode()).hexdigest())
            operand = readings[0] if len(readings) == 1 and _has_the_semantic_type(readings[0], kind) else None
            if operand is None and quoted:
                operand = _read_projected_resource(projected, operation, role, info)
            if operand is not None and operand.at is not None:
                left, right = operand.at
                return replace(operand, at=(left + start, right + start),
                               utterance_digest=hashlib.sha256(said.encode()).hexdigest()), True
    else:
        return None, False
    operands = [child for child in action.children if child.dep_ in {"dobj", "obj"}]
    if len(operands) > 1:
        return None, False
    if operands:
        covered.update(child.i for child in operands[0].subtree)
    covered.update(_caller_beneficiary_terms(action))
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in document if word.idx >= ahead):
        return None, False
    if not operands:
        return None, True
    operand, = operands
    if operand.lemma_ == role.label or operand.pos_ == "PRON":
        return None, True
    begin = _back(written, operand.left_edge.idx - ahead)
    last = operand if attached_instrument == operand else operand.right_edge
    end = _back(written, last.idx + len(last.text) - ahead)
    literal = next((value for sort, value, lo, hi in written if (lo, hi) == (begin, end)
                    and sort == "quoted words"), None)
    value = literal if literal is not None else said[begin:end]
    reading = Held(value, "words", "the command operand", "what was said", (begin, end),
                   utterance_digest=hashlib.sha256(said.encode()).hexdigest())
    if not _has_the_semantic_type(reading, kind):
        return None, True
    return reading, True


def _wrapped_command(said: str, command: CommandOperand, role: ArgumentRole) -> Held | None:
    """Bind a command operand only through its declared subcommand grammar."""
    written = _written_in(said)
    if not written:
        tokens = tuple(re.finditer(r"\S+", said))
        spans = [(tokens[index].start(), tokens[index + len(form)].end()) for form in command.executable_forms
                 for index in range(1, len(tokens) - len(form))
                 if tuple(token[0].casefold() for token in tokens[index:index + len(form)]) == form]
        if len(spans) != 1:
            return None
        begin, end = spans[0]
        end = begin + len(trim_sentence_punctuation(said[begin:end]))
        if any(mark in said[begin:end] for mark in ("'", '"', "`", "\n", "\r")):
            return None
        projected = said[:begin] + "`" + said[begin:end] + "`" + said[end:]
        operand = _wrapped_command(projected, command, role)
        if operand is None or operand.at is None:
            return None
        start, stop = operand.at
        return replace(operand, at=(start - 1, stop - 1),
                       utterance_digest=hashlib.sha256(said.encode()).hexdigest())
    if len(written) != 1 or written[0][0] != "quoted words":
        return None
    _, literal, begin, end = written[0]
    tokens = tuple(re.finditer(r"\S+", literal))
    form = next((prefix for prefix in command.executable_forms
                 if tuple(term[0].casefold() for term in tokens[:len(prefix)]) == prefix), None)
    if form is None:
        return None
    switches = tokens[:len(form)]
    plain, positions = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    sentences = tuple(doc.sents) if doc is not None else ()
    if len(sentences) != 1:
        return None
    root = sentences[0].root
    if (root.lemma_ not in {"run", "use"} or requested_predicates(doc) != {root.i}
            or the_verbs_asked_of_her(doc.text) != [root.lemma_]):
        return None
    objects = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.idx - ahead in positions]
    if len(objects) != 1:
        return None
    quoted, = objects
    covered = {root.i, quoted.i, *(word.i for word in quoted.children if word.dep_ == "det")}
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    covered.update(_caller_beneficiary_terms(root) | _caller_beneficiary_terms(quoted))
    purposes = [word for word in (*root.children, *quoted.children)
                if (word.dep_ == "xcomp" and word.head == root or word.dep_ == "relcl" and word.head == quoted)
                and word.lemma_ == command.introducer[-1]]
    if len(purposes) == 1:
        (purpose,) = purposes
        particles = [word for word in purpose.children if word.tag_ == "TO" and word.i + 1 == purpose.i]
        resources = [word for word in purpose.children if word.dep_ in {"dobj", "obj"}
                     and word.lemma_ in {role.label, role.designation}]
        if len(particles) != 1 or len(resources) != 1:
            return None
        (resource,) = resources
        covered.update((purpose.i, particles[0].i, resource.i))
        covered.update(word.i for word in resource.children if word.dep_ == "det" and "Def" in word.morph.get("Definite"))
    if any(word.i not in covered and not (word.is_space or word.is_punct) for word in doc if word.idx >= ahead):
        return None
    digest = hashlib.sha256(said.encode()).hexdigest()
    candidates = _command_operand(literal, switches[-1].start(), (), digest)
    if len(candidates) != 1 or candidates[0].at is None or len(said[begin:end]) != len(literal) + 2:
        return None
    (operand,) = candidates
    left, right = operand.at
    return replace(operand, at=(left + begin + 1, right + begin + 1))


def _prenominal_resource_name(
    said: str, noun: Any, written: Sequence[tuple[str, str, int, int]], ahead: int, kind: ArgumentType | None,
    *, qualified: Collection[int] = (),
) -> tuple[Held, set[int]] | None:
    """Read a complete literal name in the identifying constituent of a typed resource."""
    modifiers = [
        word for word in noun.subtree if word.i < noun.i and word.i not in qualified
        and word.dep_ in {"compound", "amod", "nmod"}
        and all(parent.dep_ in {"compound", "amod", "nmod"}
                for parent in word.ancestors if noun in parent.ancestors)
    ]
    if not modifiers or kind is None:
        return None
    first, last = min(word.i for word in modifiers), max(word.i for word in modifiers)
    phrase = tuple(noun.doc[first:last + 1])
    owned = {word.i for modifier in modifiers for word in modifier.subtree}
    if {word.i for word in phrase} != owned or owned & set(qualified) or any(
        word.pos_ not in {"NOUN", "PROPN", "ADJ", "NUM", "PUNCT"} for word in phrase
    ):
        return None
    begin = _back(written, phrase[0].idx - ahead)
    if any(word.i not in qualified for word in noun.doc[last + 1:noun.i]):
        return None
    end = _back(written, phrase[-1].idx + len(phrase[-1].text) - ahead)
    value = said[begin:end].rstrip()
    observation = Held(value, "words", "declared resource name", "what was said", (begin, begin + len(value)),
                       utterance_digest=hashlib.sha256(said.encode()).hexdigest())
    return (observation, owned) if _has_the_semantic_type(observation, kind) else None


def _directed_command(said: str, command: CommandOperand) -> Held | None:
    """Read a declared executable and its subcommand inside an addressed request."""
    tokens = tuple(re.finditer(r"\S+", said))
    forms = [tokens[start:start + len(form)] for form in command.executable_forms
             for start in range(1, len(tokens) - len(form))
             if tuple(token[0].casefold() for token in tokens[start:start + len(form)]) == form]
    digest = hashlib.sha256(said.encode()).hexdigest()
    for form in forms:
        begin, position = form[0].start(), form[-1].start()
        operands = _command_operand(said, position, (), digest)
        if len(operands) != 1 or operands[0].at is None:
            continue
        operand, = operands
        start, stop = operand.at
        written = _written_in(said)
        if any(start < hi and lo < stop and (lo, hi) != operand.at for _, _, lo, hi in written):
            continue
        spans = sorted([*(row for row in written if row[2:] != operand.at),
                        ("command operand", operand.value, start, stop)], key=lambda row: row[2])
        # Parse the addressee and polarity around the established subcommand.
        # The exact manager prefix and its literal have already been proved.
        projected = said[:begin] + " " * (position - begin) + said[position:]
        document, ahead = _read_as_asked(_in_plain_words(projected, spans)[0])
        sentences = tuple(document.sents) if document is not None else ()
        if len(sentences) != 1:
            continue
        root = sentences[0].root
        if (requested_predicates(document) != {root.i} or directed_predicates(document) != {root.i}
                or _back(spans, root.idx - ahead) != position):
            continue
        if any(word.idx >= ahead and not (word.is_space or word.is_punct or word.head == root and (
            word.dep_ in {"aux", "intj"} or word.dep_ == "nsubj" and "2" in word.morph.get("Person")
        )) for word in document[:root.i]):
            continue
        return operand
    return None


def _resource_in_named_environment(
    said: str, root: Any, written: Sequence[tuple[str, str, int, int]], ahead: int,
    labels: Collection[str], environments: Collection[str], kind: ArgumentType | None,
) -> Held | None:
    """Assign one literal span to a resource named by an exact type and environment."""
    if not environments or kind is None:
        return None
    members = [word for word in root.sent if word.i > root.i and not word.is_space]
    while members and members[-1].is_punct and members[-1].text in {".", "!", "?"}:
        members.pop()
    if members and members[0].dep_ == "det" and "Art" in members[0].morph.get("PronType"):
        members.pop(0)
    if len(members) < 3:
        return None
    candidates = []
    for position in (0, len(members) - 2):
        environment, label = members[position:position + 2]
        if environment.text.casefold() not in environments or label.lemma_ not in labels:
            continue
        if environment.idx + len(environment.text) >= label.idx or environment.i + 1 != label.i:
            continue
        terms = members[:position] if position else members[2:]
        begin = _back(written, terms[0].idx - ahead)
        end = _back(written, terms[-1].idx + len(terms[-1].text) - ahead)
        if any(begin < stop and first < end for _, _, first, stop in written):
            continue
        operand = Held(said[begin:end], "words", "declared resource name", "what was said", (begin, end),
                       utterance_digest=hashlib.sha256(said.encode()).hexdigest())
        if _has_the_semantic_type(operand, kind):
            candidates.append(operand)
    return candidates[0] if len(candidates) == 1 else None


def _declared_resource_operand(
    said: str, operation: str, role: ArgumentRole, info: Any, *, grammar: str = PARSER,
    verify_description: Callable[[ArgumentType, str, tuple[str, ...]], bool] | None = None,
) -> tuple[Held | None, bool]:
    """Read a named typed resource, or retain the requested resource as open."""
    from core.language.concepts import object_class_of

    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain, grammar=grammar)
    if doc is None or len(tuple(doc.sents)) != 1:
        return None, False
    root = next(doc.sents).root
    if (root.lemma_ != operation or requested_predicates(doc) != {root.i}
            or directed_predicates(doc) != {root.i}):
        return None, False
    labels = (object_class_of(role.label) or {role.label}) | {role.designation}
    kind = _semantic_type(info)
    environments = {rule.environment[1] for rule in _argument_metadata(info)
                    if isinstance(rule, CommandOutcome) and rule.environment}
    if all(word.idx < ahead or word.is_space or word.is_punct or word.head == root
           and word.dep_ in {"aux", "nsubj", "intj"} for word in doc[:root.i]):
        literal = _resource_in_named_environment(said, root, written, ahead, labels, environments, kind)
        if literal is not None:
            return literal, True
    objects = [word for word in root.children if word.dep_ in {"dobj", "obj"}]
    nouns = [word for word in objects if word.lemma_ in labels]
    if len(nouns) > 1:
        return None, True
    if not nouns:
        # A typed classifier can modify the name instead of heading the
        # object phrase. They must still be adjacent and cover the clause.
        classified = [(head, word) for head in objects for word in head.children
                      if word.dep_ in {"compound", "amod"} and word.i + 1 == head.i and word.lemma_ in labels]
        if len(classified) != 1:
            # The parser can make the typed classifier an apposition on
            # the name. This establishes a resource request. A second
            # grammar must still account for the complete clause and name.
            appositive = any(word.dep_ == "appos" and word.lemma_ in labels
                             for head in objects for word in head.children)
            if appositive and grammar == PARSER:
                for alternative in (LARGE, UNIVERSAL):
                    operand, _ = _declared_resource_operand(
                        said, operation, role, info, grammar=alternative, verify_description=verify_description,
                    )
                    if operand is not None:
                        return operand, True
            return None, bool(classified) or appositive
        head, noun = classified[0]
    else:
        noun, = nouns
        adjacent = [word for word in objects if word.i == noun.i + 1 and word.pos_ in {"NOUN", "PROPN"}]
        head = adjacent[0] if len(adjacent) == 1 else noun
    covered = {root.i, noun.i}
    covered.update(_caller_beneficiary_terms(root, head))
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    covered.update(word.i for word in (*noun.children, *head.children) if word.dep_ == "det"
                   or (word.dep_ in {"amod", "compound"} and word.lemma_.casefold() in environments))
    qualifiers = () if head == noun else tuple(dict.fromkeys(
        word for word in (*noun.children, *head.children) if word.i not in covered and word.i < noun.i
    ))
    if qualifiers and (kind is None or verify_description is None or any(
        word.dep_ not in {"compound", "amod", "nmod"} or not word.text.isidentifier()
        or tuple(word.children) for word in qualifiers
    )):
        return None, True
    covered.update(word.i for word in qualifiers)
    # Either an adjacent appositive or an adjacent identifying modifier
    # ties the literal to the role noun. Every other word still needs coverage.
    names = []
    for word in root.sent:
        index = begins.get(word.idx - ahead)
        if index is None or written[index][0] != "quoted words":
            continue
        follows_role = (word.i > noun.i and word.head in {root, noun}
                        and word.dep_ in {"appos", "dobj", "obj", "oprd"}
                        and all(child.dep_ == "det" and child.head == word for child in doc[noun.i + 1:word.i]))
        identifies_role = word.i + 1 == noun.i and word.head == noun and word.dep_ in {"compound", "amod"}
        if follows_role or identifies_role:
            names.append((word, written[index]))
    if len(names) == 1:
        word, (_, value, begin, end) = names[0]
        covered.update((word.i, *(part.i for part in word.children if part.dep_ == "det")))
        observation = Held(value, "words", "declared resource name", "what was said", (begin, end),
                           utterance_digest=hashlib.sha256(said.encode()).hexdigest())
    elif not names and (reading := _prenominal_resource_name(
        said, noun, written, ahead, kind, qualified=covered,
    )) and not covered & reading[1]:
        observation, name_terms = reading
        covered.update(name_terms)
    elif not names:
        # A typed class followed by one atomic name is a complete nominal
        # even when the parser leaves its unfamiliar name unattached.
        remaining = [word for word in root.sent if word.idx >= ahead and word.i not in covered
                     and not (word.is_punct or word.is_space)]
        if len(remaining) != 1:
            return None, True
        word, = remaining
        if word.i != noun.i + 1 or (word != head and word.head not in {root, noun}) or any(
            child.i not in covered for child in word.children
        ):
            return None, True
        begin = _back(written, word.idx - ahead)
        end = begin + len(word.text)
        if any(begin < stop and start < end for _, _, start, stop in written):
            return None, True
        observation = Held(said[begin:end], "words", "declared resource name", "what was said", (begin, end),
                           utterance_digest=hashlib.sha256(said.encode()).hexdigest())
        if not _has_the_semantic_type(observation, _semantic_type(info)):
            return None, True
        covered.add(word.i)
    else:
        return None, True
    if any(part.i not in covered and not (part.is_space or part.is_punct) for part in doc if part.idx >= ahead):
        return None, True
    if qualifiers and not verify_description(kind, observation.value, tuple(word.text for word in qualifiers)):
        return None, True
    return observation, True


def bind_named_command(
    form: Any, said: str, resolve: Callable[[ArgumentType, str], str | None],
    *, on_pending: Callable[[PendingArguments], None] | None = None,
    verify_description: Callable[[ArgumentType, str, tuple[str, ...]], bool] | None = None,
) -> tuple[dict[str, Any] | None, str, str]:
    """Bind an exact declared command with its current scoped resource identity."""
    declarations = [
        (name, info, declaration) for name, info in form.model_fields.items()
        for declaration in _argument_metadata(info) if isinstance(declaration, CommandOperand)
    ]
    if len(declarations) != 1:
        return None, "", ""
    name, info, command = declarations[0]
    kind = _semantic_type(info)
    roles = [role for role in _argument_metadata(info) if isinstance(role, ArgumentRole) and role.requires_identity]
    if kind is None or len(roles) != 1:
        return None, "", ""
    result = _named_command_outcome(said, info, roles[0])
    if result is None:
        result = _wrapped_command(said, command, roles[0])
    if result is None:
        result = _directed_command(said, command)
    instrumented = False
    if result is None:
        result, instrumented = _instrumented_command(said, command, roles[0], kind, info)
    tokens = tuple(re.finditer(r"\S+", said))
    prefix = tokens[:len(command.introducer)]
    if tuple(token[0].casefold() for token in prefix) != command.introducer and len(tokens) > len(prefix):
        # A prefixed interjection belongs to no operand. Verify its
        # grammatical role before reading the remaining command syntax.
        offset = tokens[1].start()
        context = parse(said[:offset] + "do this")
        if context is not None and all(
            word.is_space or word.is_punct or word.dep_ == "intj" for word in context if word.idx < offset
        ):
            prefix = tokens[1:1 + len(command.introducer)]
    operation = command.introducer[-1]
    explicit = tuple(token[0].casefold() for token in prefix) == command.introducer
    described_operand = False
    if result is None and not instrumented and not explicit:
        result, described_operand = _declared_resource_operand(
            said, operation, roles[0], info, verify_description=verify_description)
        if result is None and sum(sort == "quoted words" for sort, *_ in _written_in(said)) == 1:
            # A second grammar can recover the attachment of the protected
            # literal. The full request and current typed identity still bind.
            for grammar in (LARGE, UNIVERSAL):
                result, recognized = _declared_resource_operand(
                    said, operation, roles[0], info, grammar=grammar, verify_description=verify_description)
                described_operand |= recognized
                if result is not None:
                    break
    if result is not None or instrumented or described_operand:
        at = None
    elif explicit:
        at = prefix[-1].start()
    elif tokens and tokens[0][0].casefold() == operation:
        at = tokens[0].start()
    else:
        from core.language.concepts import object_class_of

        written = _written_in(said)
        plain, _ = _in_plain_words(said, written)
        document, ahead = _read_as_asked(plain)
        if document is None or len(tuple(document.sents)) != 1:
            return None, "", ""
        root = next(document.sents).root
        if (root.lemma_ != operation or requested_predicates(document) != {root.i}
                or the_verbs_asked_of_her(plain) != [operation]):
            return None, "", ""
        if any(not (word.is_punct or word.is_space or (
                   word.head == root and word.dep_ in {"aux", "nsubj", "intj"}))
               for word in document[:root.i] if word.idx >= ahead):
            return None, "", ""
        at = _back(written, root.idx - ahead)
        role, = roles
        nouns = object_class_of(role.label) or frozenset({role.label})
        described_operand = any(word.dep_ in {"obj", "dobj"} and word.lemma_.casefold() in nouns
                                for word in root.children)
    digest = hashlib.sha256(said.encode()).hexdigest()
    evidence = (result,) if result is not None else tuple(held_in(said))
    operands = (result,) if result is not None else (() if at is None else _command_operand(said, at, evidence, digest))
    if len(operands) != 1 or not _has_the_semantic_type(operands[0], kind):
        if explicit or described_operand or instrumented:
            question = f"Which {roles[0].label} should Aura use? Give its exact name."
            if on_pending is not None:
                on_pending(PendingArguments(operation, {}, frozenset({name}), question))
            return None, operation, question
        return None, "", ""
    operand, = operands
    if not explicit and any(item.reference and item.at == operand.at for item in evidence):
        return None, operation, "Which named input does the request refer to?"
    identity = resolve(kind, operand.value)
    if identity is None:
        question = "The named input could not be verified in the active resource inventory."
        if on_pending is not None:
            on_pending(PendingArguments(operation, {}, frozenset({name}), question))
        return None, operation, question
    valid, value = _could_be(replace(operand, value=identity), info, kind)
    if not valid:
        return None, operation, "The verified input does not fit the command’s argument contract."
    return {name: value}, operation, ""

def _named_command_outcome(said: str, info: Any, role: ArgumentRole) -> Held | None:
    """Find a named resource whose stated postcondition matches a command."""
    from core.language.concepts import object_class_of
    from core.language.word_forms import same_lexeme_inflected

    outcomes = [option for option in _argument_metadata(info) if isinstance(option, CommandOutcome)]
    if not outcomes:
        return None
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    asked = requested_predicates(document) == {root.i} and the_verbs_asked_of_her(plain) == [root.lemma_.casefold()]
    roles = (object_class_of(role.label) or {role.label}) | {role.designation}
    objects = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
    subjects = [word for word in root.children if word.dep_ == "nsubj"]
    owner_requirement = (len(subjects) == 1 and subjects[0].pos_ == "PRON"
                           and "1" in subjects[0].morph.get("Person") and "Sing" in subjects[0].morph.get("Number")
                           and "Pres" in root.morph.get("Tense")
                           and not any(word.dep_ in {"neg", "aux"} for word in root.children))
    matches = []
    for outcome in outcomes:
        if asked and root.lemma_ == outcome.predicate and len(objects) == 1:
            placements = [(root, objects[0])]
        elif root.lemma_ == outcome.carrier and (asked or outcome.owner_requirement and owner_requirement):
            placements = [(predicate, resource) for resource in objects if resource.lemma_ in roles
                          for predicate in resource.children if predicate.dep_ == "acl" and predicate.tag_ == "VBN"]
            placements.extend((predicate, resource) for predicate in root.children
                              if predicate.dep_ == "ccomp" and predicate.tag_ == "VBN"
                              for resource in predicate.children
                              if resource.dep_ in {"nsubj", "nsubjpass"} and resource.lemma_ in roles)
        else:
            continue
        for predicate, resource in placements:
            if not same_lexeme_inflected(predicate.text, outcome.predicate):
                continue
            particles = [word for word in predicate.children if word.dep_ == "prt"]
            if tuple(word.lemma_ for word in particles) == ((outcome.particle,) if outcome.particle else ()):
                matches.append((outcome, predicate, resource, particles))
    if len(matches) != 1:
        return None
    (outcome, predicate, resource, particles), = matches
    covered = {root.i, resource.i, predicate.i, *(word.i for word in particles)}
    covered.update(word.i for word in resource.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    covered.update(word.i for word in root.children if word.dep_ in {"aux", "nsubj", "intj"})
    environment = None
    if outcome.environment:
        relation, kind = outcome.environment
        owners = [
            word for prep in dict.fromkeys((*resource.children, *root.children, *predicate.children))
            if prep.dep_ == "prep" and prep.lemma_ == relation
            for word in prep.children if word.dep_ == "pobj" and word.lemma_.casefold() == kind
        ]
        if len(owners) == 1:
            environment = owners[0]
            covered.update((environment.i, environment.head.i))
    observed = [item for item in held_in(said) if item.at is not None and not (item.outside or item.asks or item.reference)]
    if resource.lemma_ in roles:
        reading = _prenominal_resource_name(said, resource, written, ahead, _semantic_type(info))
        if reading is not None:
            observation, name_terms = reading
            covered.update(name_terms)
            names = [observation]
        else:
            names = [item for item in observed if item.role_label == role.label]
    else:
        # The named environment gives a bare object its resource type. The
        # command still has to resolve the complete name in that inventory.
        if environment is None or resource.pos_ not in {"NOUN", "PROPN"}:
            return None
        index = positions.get(resource.idx - ahead)
        span = written[index][2:] if index is not None else (
            _back(written, resource.idx - ahead), _back(written, resource.idx + len(resource.text) - ahead),
        )
        names = [item for item in observed if item.at == span]
    distinct = {(item.at, item.value) for item in names}
    if len(distinct) != 1:
        return None
    name = names[0]
    left, right = name.at
    covered.update(word.i for word in resource.subtree if left <= _back(written, word.idx - ahead) < right)
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in document if word.idx >= ahead):
        return None
    return name


def _addressed_arguments(
    said: str, has: Sequence[Held], fields: Mapping[str, Any], hers: Collection[str],
    references: ReferenceFrame | None, *, finds_out: bool,
) -> tuple[dict[str, tuple[Any, Held]], dict[str, str], list[Held]]:
    """Bind grammatical addresses declared by a schema before ranking unnamed roles."""
    by_label: dict[str, list[str]] = {}
    by_designation: dict[str, list[str]] = {}
    requires_identity: set[str] = set()
    direct_roles: list[str] = []
    for name, info in fields.items():
        roles = [entry for entry in _argument_metadata(info) if isinstance(entry, ArgumentRole)]
        if len(roles) == 1:
            role, = roles
            by_label.setdefault(role.label, []).append(name)
            if role.designation:
                by_designation.setdefault(role.designation, []).append(name)
            if role.requires_identity:
                requires_identity.add(name)
            if role.direct_operand and name not in hers:
                direct_roles.append(name)
    if not by_label or not said:
        return {}, {}, []
    digest = hashlib.sha256(said.encode("utf-8")).hexdigest()
    mentions: dict[str, list[Held]] = {}
    for one in has:
        if (one.outside or one.utterance_digest != digest or one.at is None
                or one.reference or one.asks):
            continue
        roles = set(by_label.get(one.role_label, ())) | set(by_designation.get(one.role_designation, ()))
        if one.measure is not None:
            roles.update(by_designation.get(one.role_label, ()))
        for name in roles:
            mentions.setdefault(name, []).append(one)

    bound: dict[str, tuple[Any, Held]] = {}
    unresolved: dict[str, str] = {}
    direct_field = fields[direct_roles[0]] if len(direct_roles) == 1 else None
    direct_kind = _semantic_type(direct_field) if direct_field is not None else None
    metadata = _argument_metadata(direct_field) if direct_field is not None else ()
    command = next((item for item in metadata if isinstance(item, CommandOperand)), None)
    tokens = tuple(re.finditer(r"\S+", said)) if command is not None else ()
    prefix = tokens[:len(command.introducer)] if command is not None else ()
    if command is not None and tuple(token[0] for token in prefix) == command.introducer:
        field, = direct_roles
        direct = _command_operand(said, prefix[-1].start(), has, digest)
        mentions.pop(field, None)
        if not direct:
            unresolved[field] = "the command needs one operand and no undeclared arguments"
    else:
        direct = _direct_identity_operand(
            said, has, digest, kind=direct_kind, references=references, finds_out=finds_out,
        ) if direct_roles else ()
    if direct:
        if len(direct_roles) == 1 and len({item.source for item in direct}) == 1:
            mentions.setdefault(direct_roles[0], [direct[0]])
        else:
            unresolved.update(dict.fromkeys(direct_roles, "the direct operand does not have one observed role and source"))
    for name, observations in mentions.items():
        if name in unresolved:
            continue
        if any(_share(one, rival) for one in observations for other, candidates in mentions.items()
               if other != name for rival in candidates):
            unresolved[name] = "the same words address more than one argument"
            continue
        info = fields[name]
        kind = _semantic_type(info)
        readings: list[tuple[Any, Held]] = []
        bad_quantity = missing_identity = False
        for one in observations:
            if name in requires_identity:
                identity = (references.resolve_named(kind, one.value, finds_out=finds_out)
                            if references and kind is not None and isinstance(one.value, str) else None)
                if identity is None:
                    missing_identity = True
                    continue
                one = replace(one, antecedent=identity, outside=identity.outside)
            compatible, value = _could_be(one, info, kind)
            if compatible and (name not in hers or one.sort == "quoted words"):
                readings.append((value, one))
            elif one.measure is not None and any(isinstance(entry, QuantityInput) for entry in _argument_metadata(info)):
                bad_quantity = True
        if missing_identity:
            unresolved[name] = "the named argument needs one observed identity of the declared type"
        elif len(readings) != len(observations):
            unresolved[name] = ("the observed quantity does not fit the input's unit or limits" if bad_quantity
                                else "a value explicitly addressed to this input does not fit its contract")
        elif any(not _same_value(readings[0][0], value) for value, _one in readings[1:]):
            unresolved[name] = "different values explicitly address this input"
        else:
            bound[name] = readings[0]
    return bound, unresolved, [*direct, *(one for observations in mentions.values() for one in observations)]


def _addressed_clause_content(
    relation: ClauseContent | PrepositionalOperand, said: str, has: Sequence[Held],
    fields: Mapping[str, Any], hers: Collection[str],
    addressed: Mapping[str, tuple[Any, Held]],
) -> tuple[dict[str, tuple[Any, Held]], dict[str, str], list[Held]]:
    """Bind a literal under the relation declared by its destination field."""
    targets = {name for name, info in fields.items() if relation in _argument_metadata(info)
               and (name not in hers or relation is ClauseContent.QUOTATION)}
    if not targets or not said:
        return {}, {}, []
    digest = hashlib.sha256(said.encode()).hexdigest()
    quoted = relation is ClauseContent.QUOTATION
    direct = relation is ClauseContent.DIRECT_OPERAND or isinstance(relation, PrepositionalOperand)
    written_relation = PrepositionalOperand(relation.preposition) if isinstance(relation, PrepositionalOperand) else relation
    literals = {
        (start, end): value for sort, value, start, end in _written_in(said) if direct or sort == "quoted words"
    } if quoted or direct else {}
    observations = [one for one in has if one.clause_content == written_relation and not one.outside
                    and not one.asks and not one.reference and one.computation is None and one.at is not None
                    and one.utterance_digest == digest and one.value == (
                        literals.get(one.at) if quoted or direct else said[slice(*one.at)]
                    )]
    if direct:
        types = {_semantic_type(fields[name]) for name in targets} - {None}
        observations = [one for one in observations if any(_has_the_semantic_type(one, kind) for kind in types)]
    if isinstance(relation, PrepositionalOperand) and relation.anchor is not None:
        origin = addressed.get(relation.anchor)
        if origin is None or origin[1].clause_content is not ClauseContent.DIRECT_OPERAND:
            return {}, {}, []
        observations = [one for one in observations if one.clause_at == origin[1].clause_at
                        and one.source == origin[1].source]
    if not observations:
        return {}, {}, []
    if direct and len(targets) > 1:
        # Distinct types may use the same grammatical relation. A mailbox
        # operand and quoted text can coexist without competing for a role.
        choices: dict[str, list[tuple[Any, Held]]] = {}
        gaps: dict[str, str] = {}
        for item in observations:
            accepted = {}
            for name in targets:
                kind = _semantic_type(fields[name])
                fits, value = _could_be(item, fields[name], kind) if kind is not None else (False, None)
                if fits:
                    accepted[name] = value
            if len(accepted) != 1:
                for name in accepted:
                    gaps[name] = f"the {relation.value} fits several input contracts"
                continue
            (name, value), = accepted.items()
            choices.setdefault(name, []).append((value, item))
        placed = {}
        for name, alternatives in choices.items():
            if len({(item.at, item.source) for _, item in alternatives}) != 1:
                gaps[name] = f"several values address this {relation.value}"
            elif name not in gaps:
                placed[name] = alternatives[0]
        return placed, gaps, observations
    if len(targets) != 1 or len({(one.at, one.source) for one in observations}) != 1:
        return {}, dict.fromkeys(targets, f"the request does not establish one {relation.value} for this input"), observations
    name, = targets
    first = observations[0]
    compatible, value = _could_be(first, fields[name], _semantic_type(fields[name]))
    if not compatible:
        return {}, {name: f"the {relation.value} does not fit the input contract"}, observations
    return {name: (value, first)}, {}, observations


def _without_addressed_adjunct(
    said: str, observations: list[Held], fields: Mapping[str, Any], addressed: Mapping[str, tuple[Any, Held]],
) -> list[Held]:
    """Recover argument roles across an already bound, independent scalar."""
    adjuncts = [source for name, (_, source) in addressed.items() if source.sort == "number"
                and source.computation is None and source.measure is None
                and any(isinstance(rule, ArgumentRole) and rule.adjunct for rule in _argument_metadata(fields[name]))]
    if len(adjuncts) != 1:
        return observations
    scalar, = adjuncts
    if not said or scalar.at is None:
        return observations
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    parsed, ahead = _read_as_asked(plain)
    if parsed is None:
        return observations
    numerals = [token for token in parsed if token.idx - ahead in begins
                and tuple(written[begins[token.idx - ahead]][2:]) == scalar.at]
    if len(numerals) != 1:
        return observations
    numeral, = numerals
    label = numeral.head
    operator = label.head
    predicates = requested_predicates(parsed)
    if (len(predicates) != 1 or numeral.dep_ != "nummod" or label.dep_ != "pobj"
            or label.pos_ != "NOUN" or operator.dep_ != "prep" or operator.pos_ != "ADP"
            or operator.head.i not in predicates or not operator.i < label.i < numeral.i
            or any(word not in (operator, label, numeral) and word.dep_ not in _OF_ONE_THING
                   for word in parsed[operator.i:numeral.i + 1])
            or any(word.head.i not in range(operator.i, numeral.i + 1)
                   for word in parsed[operator.i + 1:numeral.i + 1])):
        return observations
    begin = _back(written, operator.idx - ahead)
    end = scalar.at[1]
    # Keep source coordinates exact. Only observations wholly on one side
    # of the removed adjunct can be preserved as the original literal.
    while end < len(said) and said[end].isspace():
        end += 1
    shortened = said[:begin] + said[end:]
    shorter_written = _written_in(shortened)
    simpler, raised = _read_as_asked(_in_plain_words(shortened, shorter_written)[0])
    if simpler is None:
        return observations
    removed = end - begin

    def original_offset(at: int) -> int:
        return at if at < begin else at + removed

    def anchors(doc: Any, prefix: int, literals: Sequence[tuple[str, str, int, int]], *, restore: bool) -> set[tuple[int, str]]:
        return {((original_offset(at) if restore else at), doc[index].lemma_) for index in requested_predicates(doc)
                if (at := _back(literals, doc[index].idx - prefix)) >= 0}

    if anchors(parsed, ahead, written, restore=False) != anchors(simpler, raised, shorter_written, restore=True):
        return observations
    readings: dict[tuple[tuple[int, int], Any], set[tuple[str, str]]] = {}
    for item in _held_in(shortened, scalar.source, written=shorter_written):
        if item.at is None or item.sort != "words" or item.address_only or item.asks:
            continue
        start, stop = item.at
        if start < begin < stop:
            continue
        span = (start, stop) if stop <= begin else (original_offset(start), original_offset(stop))
        if item.value == said[slice(*span)]:
            readings.setdefault((span, item.value), set()).add((item.part, item.plainly))
    out = []
    reframed = set()
    for item in observations:
        alternatives = (
            readings.get((item.at, item.value), ()) if item.sort == "words" and type(item.value) is str and not item.address_only
            and not item.asks and not item.outside and item.source == scalar.source
            and item.utterance_digest == scalar.utterance_digest else ()
        )
        if len(alternatives) == 1:
            (part, plainly), = alternatives
            key = item.at, item.value, part, plainly
            if key in reframed:
                continue
            reframed.add(key)
            item = replace(item, part=part, plainly=plainly)
        out.append(item)
    return out


def _recover_operand_beside_interval(
    said: str, addressed: Mapping[str, tuple[Any, Held]], fields: Mapping[str, Any],
) -> tuple[dict[str, tuple[Any, Held]], dict[str, str], list[Held]]:
    """Read a literal whose attachment changes beside a proved interval."""
    if not any(info.is_required() and name not in addressed
               and ClauseContent.DIRECT_OPERAND in _argument_metadata(info) for name, info in fields.items()):
        return {}, {}, []
    intervals = {
        (source.source, source.construction_span)
        for name, (_, source) in addressed.items()
        if name in fields and source.construction_span is not None
        and any(isinstance(entry, IntervalEndpoint) for entry in _argument_metadata(fields[name]))
    }
    if len(intervals) != 1:
        return {}, {}, []
    (origin, (start, end)), = intervals
    written = _written_in(said)
    plain, offsets = _in_plain_words(said, written)
    parsed, ahead = _read_as_asked(plain)
    if parsed is not None and len(tuple(parsed.sents)) == 1:
        predicates = requested_predicates(parsed)
        # The of-complement can attach to the interval's noun or its last
        # bound. Both readings refer to the ordered resource, as long as the
        # complete interval and its complement belong to the same request.
        if len(predicates) == 1:
            owned = []
            fronted_operands = []
            digest = hashlib.sha256(said.encode()).hexdigest()
            selectors = {
                relation.preposition for name, info in fields.items() if name not in addressed
                and ClauseContent.DIRECT_OPERAND in _argument_metadata(info)
                for relation in _argument_metadata(info) if isinstance(relation, IntervalSource)
            }
            predicate = parsed[next(iter(predicates))]
            for operand in parsed:
                index = offsets.get(operand.idx - ahead)
                locator = operand.head
                if (index is None or operand.dep_ != "pobj" or locator.dep_ != "prep"
                        or _requested_governor(operand, predicates) is None):
                    continue
                begin = _back(written, locator.idx - ahead)
                anchor = _back(written, locator.head.idx - ahead)
                right_edge = locator.right_edge
                complement = (locator.lemma_ == "of" and begin >= end and not said[end:begin].strip()
                              and start <= anchor < end)
                fronted = (locator.lemma_ in selectors and locator.head == predicate
                           and locator.left_edge.i == predicate.sent.start and right_edge.i + 2 == predicate.i
                           and parsed[right_edge.i + 1].text == "," and directed_predicates(parsed) == predicates
                           and set(locator.subtree) == {locator, *operand.subtree})
                if not (complement or fronted):
                    continue
                if any(word.dep_ != "det" or "Art" not in word.morph.get("PronType") for word in operand.children):
                    continue
                sort, value, left, right = written[index]
                observed = Held(value, sort, "resource named by a bounded interval", origin, (left, right),
                                  utterance_digest=digest, clause_content=ClauseContent.DIRECT_OPERAND,
                                  construction_span=(begin, right))
                if fronted:
                    fronted_operands.append((locator.lemma_, observed))
                else:
                    owned.append(observed)
            if len(fronted_operands) == 1 and not owned:
                relation, literal = fronted_operands[0]
                receiving = {name: info for name, info in fields.items()
                             if IntervalSource(relation) in _argument_metadata(info)}
                return _addressed_clause_content(ClauseContent.DIRECT_OPERAND, said, [literal], receiving, (), addressed)
            if owned:
                projected, gaps, spans = _addressed_clause_content(ClauseContent.DIRECT_OPERAND, said, owned, fields, (), addressed)
                if projected or gaps:
                    return projected, gaps, spans

    masked = said[:start] + " " * (end - start) + said[end:]
    remaining = _written_in(masked)

    def anchors(text: str, literals: Sequence[tuple[str, str, int, int]]) -> set[tuple[int, str]]:
        doc, ahead = _read_as_asked(_in_plain_words(text, literals)[0])
        if doc is None:
            return set()
        return {(_back(literals, doc[index].idx - ahead), doc[index].lemma_)
                for index in requested_predicates(doc) if doc[index].idx >= ahead}

    before = anchors(said, written)
    if len(before) != 1 or anchors(masked, remaining) != before:
        return {}, {}, []
    digest = hashlib.sha256(said.encode()).hexdigest()
    literal_spans = {(left, right) for _, _, left, right in written if right <= start or end <= left}
    observations = [
        replace(item, utterance_digest=digest)
        for item in _held_in(masked, origin, written=remaining)
        if item.clause_content is ClauseContent.DIRECT_OPERAND and item.at in literal_spans
    ]
    return _addressed_clause_content(ClauseContent.DIRECT_OPERAND, said, observations, fields, (), addressed)


def _requested_governor(token: Any, predicates: Collection[int]) -> int | None:
    """Identify which requested clause owns these words, stopping at a nested clause or denial."""
    for parent in (token, *token.ancestors):
        if any(child.dep_ == "neg" for child in parent.children):
            return None
        if parent.i in predicates:
            return parent.i
        if parent.pos_ in ("VERB", "AUX"):
            return None
    return None


def _merge_addressed_observations(
    addressed: dict[str, tuple[Any, Held]], gaps: dict[str, str], projected: dict[str, tuple[Any, Held]],
    groups: dict[str, frozenset[str]], *, group: Collection[str], reason: str,
    unresolved: Mapping[str, str] | None = None,
) -> bool:
    """Keep an atomic projection only if it agrees with existing owned evidence."""
    names = set(group)
    other_owners = {
        name for name, (_, previous) in addressed.items() if name not in names
        and any(previous.utterance_digest == source.utterance_digest and _share(previous, source)
                for _, source in projected.values())
    }
    conflict = (bool(other_owners) or bool(names & gaps.keys()) or bool(unresolved)
                or any(name in addressed and not _same_value(value, addressed[name][0])
                       for name, (value, _) in projected.items()))
    if conflict:
        involved = names | other_owners
        for name in involved | set().union(*(groups.get(name, ()) for name in involved)):
            addressed.pop(name, None)
            if name not in gaps:
                gaps[name] = (unresolved or {}).get(name, reason)
        return False
    for name, assignment in projected.items():
        # Equivalent evidence can confirm an existing assignment without
        # taking its source span away from the binding's receipt.
        addressed.setdefault(name, assignment)
    linked = frozenset(names.union(*(groups.get(name, ()) for name in names)))
    groups.update(dict.fromkeys(linked, linked))
    return True


def _addressed_intervals(
    said: str, has: Sequence[Held], fields: Mapping[str, Any], hers: Collection[str],
    addressed: dict[str, tuple[Any, Held]], address_gaps: dict[str, str],
    groups: dict[str, frozenset[str]],
) -> tuple[list[Held], set[str]]:
    """Project each authorized written interval as a unit and reserve its literal evidence."""
    units: dict[str, dict[str, str]] = {}
    for name, info in fields.items():
        for item in _argument_metadata(info):
            if isinstance(item, IntervalEndpoint) and name not in hers:
                sides = units.setdefault(item.unit, {})
                sides[item.side] = name if item.side not in sides else ""
    units = {unit: sides for unit, sides in units.items() if sides.get("lower") and sides.get("upper")}
    if not units:
        return [], set()

    # Use the same grammar and offset map as the binder's other observations.
    # Raw paths and quoted material otherwise change the parse of the request.
    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    parsed, ahead = _read_as_asked(plain)
    if parsed is None:
        return [], set()
    digest = hashlib.sha256(said.encode()).hexdigest()
    numerals = {item.at: item for item in has if item.sort == "number" and not item.outside
                and not item.asks and not item.reference and item.measure is None and item.utterance_digest == digest
                and item.at is not None and re.fullmatch(r"-?\d+", str(item.value))
                and said[slice(*item.at)] == item.value}

    def raw_span(token: Any) -> tuple[int, int]:
        return _back(written, token.idx - ahead), _back(written, token.idx + len(token.text) - ahead)

    predicates = requested_predicates(parsed)
    intervals: dict[str, list[tuple[Held, Held | None]]] = {}
    reserved: list[Held] = []

    def record(unit: str, lower: Held, upper: Held | None) -> None:
        def identity(endpoint: Held | None) -> tuple[Any, ...] | None:
            return (endpoint.source, endpoint.at, endpoint.value) if endpoint is not None else None

        readings = intervals.setdefault(unit, [])
        for index, (first, last) in enumerate(readings):
            if (identity(first), identity(last)) == (identity(lower), identity(upper)):
                if first.construction_span is None and lower.construction_span is not None:
                    readings[index] = lower, upper
                return
        readings.append((lower, upper))

    witnessed: dict[IntervalEndpoint, list[Held]] = {}
    for item in has:
        if (item.interval_endpoint is not None and item.interval_endpoint.unit in units
                and item.utterance_digest == digest and item.at is not None
                and not (item.outside or item.asks or item.reference) and item.computation is None):
            witnessed.setdefault(item.interval_endpoint, []).append(item)
            reserved.append(item)
    for unit in units:
        starts = witnessed.get(IntervalEndpoint(unit, "lower"), ())
        ends = witnessed.get(IntervalEndpoint(unit, "upper"), ())
        if not starts and not ends:
            continue
        if len(starts) != 1 or len(ends) != 1:
            address_gaps.update(dict.fromkeys(units[unit].values(), "the observed interval has competing or missing ends"))
            continue
        first, last = starts[0], ends[0]
        if first.source != last.source or first.at[1] > last.at[0]:
            address_gaps.update(dict.fromkeys(units[unit].values(), "the observed interval ends do not share a source"))
            continue
        record(unit, first, last)
    source_names = {item.source for item in has if item.utterance_digest == digest and not item.outside}
    if len(source_names) == 1:
        source, = source_names
        for axis in parsed:
            if axis.pos_ != "NOUN" or axis.idx < ahead:
                continue
            governed = _requested_governor(axis, predicates)
            if governed is None:
                continue
            _, finish = raw_span(axis)
            compact = re.match(r"\s+([0-9]{1,12})[-‐‑–]([0-9]{1,12})(?![\w.-])", said[finish:])
            if compact is None:
                continue
            stop = finish + compact.end()
            raw_bounds = [(finish + compact.start(i), finish + compact.end(i)) for i in (1, 2)]
            phrase = []
            for word in parsed[axis.i + 1:]:
                left, right = raw_span(word)
                if left >= stop:
                    break
                if right > stop or _requested_governor(word, predicates) != governed:
                    phrase = []
                    break
                phrase.append(word)
            if not phrase or raw_span(phrase[-1])[1] != stop:
                continue
            for unit in units:
                label = unit.split()
                start = axis.i + 1 - len(label)
                if start < 0 or tuple(word.lemma_.casefold() for word in parsed[start:axis.i + 1]) != tuple(label):
                    continue
                construction = raw_span(parsed[start])[0], stop
                lower, upper = (
                    Held(value, "number", f"{unit} interval endpoint", source, span,
                         utterance_digest=digest, construction_span=construction)
                    for value, span in zip(compact.groups(), raw_bounds, strict=True)
                )
                record(unit, lower, upper)
                reserved.extend(item for span, item in numerals.items()
                                if construction[0] <= span[0] and span[1] <= stop)
    for token in parsed:
        if token.i == 0 or token.i + 1 == len(parsed) or token.idx < ahead or not token.like_num:
            continue
        first = numerals.get(raw_span(token))
        if first is None:
            continue
        preceding = parsed[token.i - 1]
        for unit in units:
            label = unit.split()
            begin = token.i - len(label)
            words = parsed[begin:token.i] if begin >= 0 else ()
            if tuple(word.lemma_.casefold() for word in words) != tuple(label) or preceding.pos_ != "NOUN":
                continue
            operator = parsed[token.i + 1]
            from_bound = begin > 0 and parsed[begin - 1].lower_ == "from"
            start = begin - int(from_bound)
            last = None
            finish = operator
            if operator.lower_ in ("through", "to") and operator.i + 1 < len(parsed):
                second = operator.i + 1
                repeated = parsed[second:second + len(label)]
                if tuple(part.lemma_.casefold() for part in repeated) == tuple(label):
                    second += len(label)
                if second >= len(parsed):
                    continue
                finish = parsed[second]
                last = numerals.get(raw_span(finish))
                if last is None:
                    continue
            elif not from_bound or operator.lower_ != "onward":
                continue
            if any(word.sent != token.sent for word in (parsed[start], finish)):
                continue
            reserved.append(first)
            if last is not None:
                reserved.append(last)
            governor = _requested_governor(preceding, predicates)
            if governor is None or any(_requested_governor(word, predicates) != governor
                                       for word in parsed[start:finish.i + 1]):
                continue
            if last is not None and last.source != first.source:
                continue
            construction = (raw_span(parsed[start])[0], raw_span(finish)[1])
            record(unit,
                replace(first, construction_span=construction),
                replace(last, construction_span=construction) if last is not None else None,
            )

    # A schema may name alternative units for the same field, and nested
    # unit labels can both read the same words. Neither grants two uses of
    # the same observation or a winner chosen by field declaration order.
    units_by_field: dict[str, set[str]] = {}
    units_by_evidence: dict[tuple[str, tuple[int, int] | None], set[str]] = {}
    for unit, readings in intervals.items():
        for name in units[unit].values():
            units_by_field.setdefault(name, set()).add(unit)
        for first, last in readings:
            for item in (first, last):
                if item is not None:
                    units_by_evidence.setdefault((item.source, item.at), set()).add(unit)
    overlapping = {
        unit for shared in (*units_by_field.values(), *units_by_evidence.values())
        if len(shared) > 1 for unit in shared
    }

    unspoken: set[str] = set()
    explicit = addressed.copy()
    for unit, readings in intervals.items():
        lower, upper = units[unit]["lower"], units[unit]["upper"]
        members = {lower, upper}
        competing = {
            name for name, (_, source) in explicit.items()
            if name not in members
            and any(item is not None and source.utterance_digest == item.utterance_digest and _share(source, item)
                    for pair in readings for item in pair)
        }
        if len(readings) != 1 or unit in overlapping or lower == upper:
            error = "multiple written intervals address the same bounds or share evidence"
        else:
            (first, last), = readings
            low_ok, low = _could_be(first, fields[lower])
            high_ok, high = _could_be(last, fields[upper]) if last is not None else (True, None)
            projected = {lower: (low, first)}
            if last is not None:
                projected[upper] = high, last
            if not low_ok or not high_ok or (last is not None and low > high):
                error = "the written interval does not fit the ordered bound contract"
            elif (members & address_gaps.keys() or competing or (last is None and upper in explicit)
                  or any(name in explicit and not _same_value(value, explicit[name][0])
                         for name, (value, _) in projected.items())):
                error = "the written interval conflicts with another explicit argument"
            else:
                kept = _merge_addressed_observations(
                    addressed, address_gaps, projected, groups, group=members,
                    reason="the written interval conflicts with another explicit argument",
                )
                if kept and last is None:
                    unspoken.add(upper)
                continue
        for name in members | competing:
            for linked in groups.get(name, (name,)):
                addressed.pop(linked, None)
                address_gaps.setdefault(linked, error)

    return reserved, unspoken


# Product notation is a literal tuple only for a schema that declares it,
# and only as a separate annotation. Text like "a 2 by 4 shelf" stays text.
_PRODUCT_NOTATION = re.compile(
    r"(?P<left>^|[,:\(])\s*(?P<tuple>[0-9]+(?:[ \t]*(?:[x×]|\bby\b)[ \t]*[0-9]+)+)"
    r"(?=[ \t]*(?P<right>[.,](?![0-9])|[);!?]|$))",
    re.IGNORECASE,
)
_COMPONENT_LITERAL = re.compile(r"[0-9]+")
_COMPONENT_PRODUCT = re.compile(r"[0-9]+(?:[ \t]*(?:[x×]|\bby\b)[ \t]*[0-9]+)+", re.IGNORECASE)


def _addressed_products(said: str, groups: Collection[str]) -> Iterator[tuple[str, int, int, int]]:
    """Read a product in a declared option noun attached to the requested verb."""
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None or len(tuple(doc.sents)) != 1:
        return
    root = next(doc.sents).root
    if requested_predicates(doc) != {root.i}:
        return
    for prep in root.children:
        if prep.dep_ != "prep":
            continue
        for noun in prep.children:
            if noun.dep_ != "pobj":
                continue
            names = [group for group in groups if group.casefold() in {noun.lemma_.casefold(), noun.text.casefold()}]
            if len(names) != 1:
                continue
            numbers = [written[begins[token.idx - ahead]] for token in noun.subtree
                       if token.idx - ahead in begins and written[begins[token.idx - ahead]][0] == "number"]
            if len(numbers) < 2 or numbers[0][2] <= _back(written, noun.idx - ahead):
                continue
            begin, end = numbers[0][2], numbers[-1][3]
            if _COMPONENT_PRODUCT.fullmatch(said[begin:end]) is None:
                continue
            covered = {prep.i, noun.i, *(token.i for token in doc if (
                begin <= _back(written, token.idx - ahead) < end
            ))}
            covered.update(word.i for word in noun.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
            if covered == {token.i for token in prep.subtree if not token.is_punct}:
                yield names[0], begin, end, _back(written, prep.idx - ahead)


def _written_sequences(said: str, has: Sequence[Held], fields: Mapping[str, Any]) -> list[Held]:
    """Read written tuples against the schema and the current utterance's literal spans."""
    groups: dict[str, list[SequenceComponent]] = {}
    for info in fields.values():
        for declaration in _argument_metadata(info):
            if isinstance(declaration, SequenceComponent):
                groups.setdefault(declaration.group, []).append(declaration)
    product_groups = {group: len(declarations) for group, declarations in groups.items()
                      if len(declarations) > 1 and all(one.written_as == "product" for one in declarations)}
    if not product_groups or not said:
        return []
    digest = hashlib.sha256(said.encode("utf-8")).hexdigest()
    sources = {item.source for item in has if not item.outside and item.utterance_digest == digest
               and item.at is not None and item.computation is None}
    if len(sources) != 1:
        return []
    source, = sources
    protected = [(start, end) for sort, _, start, end in _written_in(said) if sort != "number"]
    tuples = []
    candidates = []
    for notation in _PRODUCT_NOTATION.finditer(said):
        begin, end = notation.span("tuple")
        if (notation["left"] == "(") != (notation["right"] == ")"):
            continue
        candidates.append((None, begin, end, begin))
    candidates.extend(_addressed_products(said, product_groups))
    for group_name, begin, end, address_start in dict.fromkeys(candidates):
        if any(begin < high and low < end for low, high in protected):
            continue
        numbers = list(_COMPONENT_LITERAL.finditer(said[begin:end]))
        matching = [group for group, size in product_groups.items()
                    if size == len(numbers) and (group_name is None or group_name == group)]
        if len(matching) != 1 or any(len(number[0]) > 4096 for number in numbers):
            continue
        spans = tuple((begin + number.start(), begin + number.end()) for number in numbers)
        group, = matching
        tuples.append(Held(tuple(int(number[0]) for number in numbers), "product notation", group,
                           source, (begin, end), utterance_digest=digest,
                           result_group=group, component_spans=spans, construction_span=(address_start, end)))
    return tuples


def _bind_sequence_components(
    grouped: Sequence[Held], fields: Mapping[str, Any], addressed: dict[str, tuple[Any, Held]],
    address_gaps: dict[str, str], hers: Collection[str],
    groups: dict[str, frozenset[str]], unspoken: Collection[str],
) -> None:
    """Project a source-bound sequence through the schema as one unit."""
    by_group: dict[str, list[tuple[int, str]]] = {}
    for name, info in fields.items():
        declarations = [entry for entry in _argument_metadata(info) if isinstance(entry, SequenceComponent)]
        if len(declarations) > 1:
            raise ValueError("a field cannot be an output of more than one sequence")
        if declarations:
            component, = declarations
            by_group.setdefault(component.group, []).append((component.index, name))
    by_observation: dict[str, list[Held]] = {}
    for one in grouped:
        assert one.result_group is not None
        by_observation.setdefault(one.result_group, []).append(one)
    for group, observations in by_observation.items():
        members = sorted(by_group.get(group, ()))
        if not members or [index for index, _ in members] != list(range(len(members))):
            raise ValueError("the computed sequence has no matching ordered fields")
        if any(name in hers for _, name in members):
            raise ValueError("a computed sequence cannot supply fields reserved for her own words")
        first = observations[0]
        values = first.value
        if type(values) is not tuple or (first.computation is None and len(first.component_spans) != len(values)):
            raise ValueError("the sequence has no source observation")
        error = ""
        if any(not _same_value(values, one.value) for one in observations[1:]):
            error = "observations of the same sequence disagree"
        elif len(values) != len(members):
            error = "the computed sequence has the wrong number of components"
        else:
            projected = {}
            for (index, name), value in zip(members, values, strict=True):
                at = first.component_spans[index] if first.component_spans else first.at
                component = replace(first, value=value, sort="number", component_index=index, at=at)
                info = fields[name]
                compatible, taken = _could_be(component, info, _semantic_type(info))
                if not compatible:
                    error = "a computed component does not fit the input's type or limits"
                    break
                projected[name] = taken, component
            if not error:
                names = {name for _, name in members}
                reason = "the projected sequence conflicts with other addressed evidence"
                _merge_addressed_observations(
                    addressed, address_gaps, projected, groups, group=names, reason=reason,
                    unresolved=dict.fromkeys(names & set(unspoken), reason),
                )
        if error:
            for _, name in members:
                for linked in groups.get(name, (name,)):
                    addressed.pop(linked, None)
                    address_gaps.setdefault(linked, error)


# ── 3. which goes where ───────────────────────────────────────────────────────

Near = Callable[[str, Mapping[str, str]], Mapping[str, float]]
Order = Callable[["Held", "Held", str, str], "bool | None"]


def _by_her_encoder(part: str, inputs: Mapping[str, str]) -> Mapping[str, float]:
    from core.cognition.what_fits import how_each_fits

    return how_each_fits(part, inputs)


def _either_way(said: str) -> Order:
    """Which of two goes where, by her reader of what follows from what was said (which_goes_where.which_way_round); by
    what her encoder learned from other subjects only where that reader is not there."""
    def order(one: Held, other: Held, one_is_for: str, other_is_for: str) -> bool | None:
        from core.cognition.which_goes_where import (
            how_it_reads_by_entailment,
            which_goes_where,
            which_way_round,
        )

        if said.strip() and how_it_reads_by_entailment() is not None:
            return which_way_round(said, one, other, one_is_for, other_is_for)
        return which_goes_where(one, other, one_is_for, other_is_for)
    return order


_ASSIGNMENT_BUDGET_S = 5.0
_Assignment = tuple[float, dict[int, int]]
_Edge = tuple[int, int]
_ExcludedPair = tuple[_Edge, _Edge]


def _placed(worth: np.ndarray, apart: Collection[tuple[int, int]] = (), *,
            deadline: float, require_one_of: Collection[_Edge] = (), excluded_pairs: Collection[_ExcludedPair] = (),
            require_rows: frozenset[int] = frozenset()) -> _Assignment:
    """Maximize the joint score subject to exclusive roles and evidence spans."""
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import coo_matrix

    if time.monotonic() >= deadline:
        raise ArgumentOptimizationIncompleteError("argument_assignment_budget_exhausted")
    things, inputs = worth.shape
    # Leaving a candidate unused and leaving its corresponding slot open
    # are equivalent zero-value choices. Put dummy alternatives on the
    # smaller side so a long request does not need a square span matrix.
    if things <= inputs:
        whole = np.hstack([worth, np.zeros((things, things))])
        rows, columns = linear_sum_assignment(whole, maximize=True)
        placed = {int(row): int(column) for row, column in zip(rows, columns, strict=True)
                  if column < inputs and worth[row, column] > 0}
    else:
        whole = np.hstack([worth.T, np.zeros((inputs, inputs))])
        columns, rows = linear_sum_assignment(whole, maximize=True)
        placed = dict(sorted((int(row), int(column)) for row, column in zip(rows, columns, strict=True)
                             if row < things and worth[row, column] > 0))
    clashes = any(one in placed and other in placed for one, other in apart)
    clashes = clashes or any(placed.get(one) == left and placed.get(other) == right
                             for (one, left), (other, right) in excluded_pairs)
    if (not clashes and require_rows.issubset(placed)
            and (not require_one_of or any(placed.get(row) == column for row, column in require_one_of))):
        return float(sum(worth[at, to] for at, to in placed.items())), placed

    edge_rows, edge_columns = np.nonzero(np.isfinite(worth) & (worth > 0))
    edges = list(zip(edge_rows, edge_columns, strict=True))
    keep = {edge: index for index, edge in enumerate(edges)}
    by_thing: list[list[int]] = [[] for _ in range(things)]
    by_input: list[list[int]] = [[] for _ in range(inputs)]
    for edge, (row, column) in enumerate(edges):
        by_thing[row].append(edge)
        by_input[column].append(edge)
    groups = [group for group in (*by_thing, *by_input) if len(group) > 1]
    groups.extend([*by_thing[a], *by_thing[b]] for a, b in apart if by_thing[a] and by_thing[b])
    groups.extend([keep[left], keep[right]] for left, right in sorted(excluded_pairs) if left in keep and right in keep)
    lows, highs = np.zeros(len(groups)), np.ones(len(groups))
    for row in sorted(require_rows):
        if not by_thing[row]:
            return -np.inf, {}
        groups.append(by_thing[row])
        lows, highs = np.append(lows, 1), np.append(highs, 1)
    if require_one_of:
        required = [keep[edge] for edge in require_one_of if edge in keep]
        if not required:
            return -np.inf, {}
        groups.append(required)
        lows, highs = np.append(lows, 1), np.append(highs, np.inf)
    constraint_rows = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    constraint_columns = [edge for group in groups for edge in group]
    matrix = coo_matrix((np.ones(len(constraint_columns)), (constraint_rows, constraint_columns)),
                        shape=(len(groups), len(keep))).tocsc()
    point = solve_factored_binary_assignment(-worth[edge_rows, edge_columns], matrix, lows, highs, deadline=deadline)
    if point is None:
        return -np.inf, {}
    selected = np.flatnonzero(point)
    chosen = dict(zip(edge_rows[selected].tolist(), edge_columns[selected].tolist(), strict=True))
    return float(sum(worth[at, to] for at, to in chosen.items())), chosen


def _same_value(one: Any, other: Any) -> bool:
    if one is other:
        return True
    if type(one) is not type(other):
        return False
    try:
        return bool(one == other)
    except (TypeError, ValueError):
        return False


def _extends_text_span(said: str, full: Held, part: Held) -> bool:
    """Whether an opaque text field keeps the shorter reading verbatim."""
    if (
        full.sort != "words" or part.sort != "words"
        or full.part != part.part or full.source != part.source
        or full.utterance_digest != part.utterance_digest
        or full.at is None or part.at is None or full.at == part.at
    ):
        return False
    start, end = full.at
    left, right = part.at
    return (
        0 <= start <= left < right <= end <= len(said)
        and said[start:end] == full.value
        and said[left:right] == part.value
    )


def _otherwise(
    worth: np.ndarray,
    apart: Collection[tuple[int, int]],
    row: int,
    column: int,
    same: Collection[int],
    solve: Callable[..., _Assignment],
    exclusive: Mapping[_Edge, set[_Edge]],
) -> float:
    """Reoptimize with a competing value, span, or relational placement.

    Each alternative can displace the chosen binding even when it takes a
    different role and a disjoint span. Equivalent bindings for the chosen
    role cannot witness that the evidence supports leaving it open.
    """
    occupied = {row}
    for first, last in apart:
        if first == row:
            occupied.add(last)
        elif last == row:
            occupied.add(first)

    without = worth.copy()
    without[list(same), column] = _NEVER
    opposing = exclusive.get((row, column), ())
    alternatives = [(thing, to) for thing, to in zip(*np.nonzero(without > 0), strict=True)
                    if to == column or thing in occupied or (thing, to) in opposing]
    return solve(without, require_one_of=alternatives)[0] if alternatives else -np.inf


def _placed_with(worth: np.ndarray, row: int, column: int, solve: Callable[..., _Assignment]) -> float:
    """Score the strongest complete assignment containing a particular binding."""
    return solve(worth, require_one_of=((row, column),))[0]


def _the_right_way_round(worth: np.ndarray, apart: Collection[tuple[int, int]], has: Sequence[Held], purposes: Sequence[str],
                         order: Order, could: Collection[_Edge], solve: Callable[..., _Assignment],
                         excluded_pairs: set[_ExcludedPair]) -> None:
    """Rule out the joint placements that contradict the measured relation.

    An order observation addresses two values in two roles. Where only one
    of those placements is used, the same observation has no conclusion.
    """
    asked, could, apart = set(), frozenset(could), frozenset(apart)
    active = [int(row) for row in np.flatnonzero(np.any(worth > 0, axis=1))]
    for one, other in ((one, other) for pos, one in enumerate(active) for other in active[pos + 1:]):
        if (has[one].reference or has[other].reference or has[one].sort != has[other].sort
                or has[one].sort == "words" or (one, other) in apart):
            continue
        for to, there in ((a, b) for a in range(worth.shape[1]) for b in range(a + 1, worth.shape[1])):
            if not {(one, to), (one, there), (other, to), (other, there)} <= could:
                continue
            direct = worth[one, to] > 0 and worth[other, there] > 0
            crossed = worth[one, there] > 0 and worth[other, to] > 0
            if not (direct or crossed):
                continue
            asked.add((one, other, to, there))
            right = order(has[one], has[other], purposes[to], purposes[there])
            if right is None:
                continue
            ones, others = (to, there) if right else (there, to)
            excluded_pairs.add(((one, others), (other, ones)))
    while True:
        placed = sorted(solve(worth)[1].items())
        turned = False
        for (one, to), (other, there) in ((a, b) for n, a in enumerate(placed) for b in placed[n + 1:]):
            this = (one, other, *sorted((to, there)))
            if (has[one].reference or has[other].reference or this in asked
                    or worth[one, there] <= 0 or worth[other, to] <= 0):
                continue
            asked.add(this)
            right = order(has[one], has[other], purposes[to], purposes[there])
            if right is not None:
                excluded_pairs.add(((one, there), (other, to)) if right else ((one, to), (other, there)))
                turned = not right
            if turned:
                break
        if not turned:
            return


def placed_exactly(worth: np.ndarray) -> dict[int, int]:
    """Which row takes which column, each at most once, for the most worth in all. Nothing is placed for no worth."""
    return _placed(worth, deadline=time.monotonic() + _ASSIGNMENT_BUDGET_S)[1]


_NEVER = -1e6
#: How much each word of what was said counts for, so little that it only settles between two readings of one thing.
_A_WORD = 1e-4


def _read_computations(said: str, has: Iterable[Held], custody: ArgumentComputations) -> list[Held]:
    """Read the same utterance grammar around the result and retain its written span."""
    from core.cognition.semantic_argument_options import (
        converge_computed_arguments,
        evaluate_argument_expression,
        evaluate_mathematical_argument,
        evaluate_written_argument,
    )
    from core.cognition.the_floor_she_stands_on import OutOfFuel, Stuck

    written = _written_in(said)
    candidates = {}
    groups = dict.fromkeys(custody.arithmetic_spans)
    for span in custody.arithmetic_spans:
        candidates.setdefault(span, []).append(evaluate_written_argument(
            said, source_id=custody.source, character_span=span, scope=custody.scope, tick=custody.tick,
        ))
    for span in custody.mathematical_spans:
        groups.setdefault(span, None)
        candidates.setdefault(span, []).append(evaluate_mathematical_argument(
            said, source_id=custody.source, character_span=span, scope=custody.scope, tick=custody.tick,
        ))
    for expression in custody.expressions:
        group = expression.result_group
        if group is not None and (type(group) is not str or not group.strip()):
            raise ValueError("the expression has an invalid sequence address")
        if groups.setdefault(expression.character_span, group) != group:
            raise ValueError("the expression's readings address different sequence groups")
        try:
            result = evaluate_argument_expression(
                said, source_id=custody.source, character_span=expression.character_span,
                source_token_ids=expression.source_token_ids, offset_mapping=expression.offset_mapping,
                program=expression.program, scope=custody.scope, tick=custody.tick,
            )
        except (OutOfFuel, Stuck) as exc:
            raise ValueError("the expression has no checked result within its execution budget") from exc
        candidates.setdefault(result.character_span, []).append(result)
    computed = {span: converge_computed_arguments(options) for span, options in candidates.items()}
    previous_end = 0
    for (begin, end), result in sorted(computed.items()):
        scalar = type(result.value) is int and result.referent.type_name == "integer"
        sequence = (type(result.value) is tuple and result.referent.type_name == "integer_sequence"
                    and all(type(item) is int for item in result.value))
        if not scalar and not sequence:
            raise ValueError("the expression did not produce a supported integer value")
        if scalar and groups[begin, end] is not None:
            raise ValueError("an addressed sequence requires a computed sequence value")
        if (begin < previous_end or any(
            begin < high and low < end and (kind != "number" or not begin <= low < high <= end)
            for kind, _, low, high in written
        )):
            raise ValueError("a computed expression overlaps another argument or literal")
        previous_end = end

    def overlaps_computation(start: int, end: int) -> bool:
        return any(start < right and left < end for left, right in computed)

    literals = [value for value in written if not overlaps_computation(value[2], value[3])]
    literals.extend(("number", str(result.value), start, end) if type(result.value) is int
                    else ("integer sequence", said[start:end], start, end)
                    for (start, end), result in computed.items())
    observed = []
    for candidate in _held_in(said, custody.source, written=sorted(literals, key=lambda item: item[2])):
        if candidate.at is not None and overlaps_computation(*candidate.at):
            start, end = candidate.at
            matching = [result for (left, right), result in computed.items()
                        if start == left and right <= end]
            if candidate.sort in ("number", "integer sequence") and len(matching) == 1:
                result, = matching
                value = result.value if candidate.sort == "integer sequence" else candidate.value
                observed.append(replace(candidate, value=value, computation=result,
                                        result_group=groups[result.character_span]))
        else:
            observed.append(candidate)
    if {item.computation.character_span for item in observed if item.computation is not None} != set(computed):
        raise ValueError("the expression's place in the request could not be observed")
    digest = hashlib.sha256(said.encode("utf-8")).hexdigest()
    retained = [item for item in has if item.source != custody.source
                and item.utterance_digest != digest and item.computation is None
                and item.result_group is None and item.component_index is None]
    return [*(replace(candidate, utterance_digest=digest) for candidate in observed), *retained]



def _quantity_genitive(number: Any, unit: Any) -> tuple[Any, Any] | None:
    """A named quantity can follow its role noun as an of-complement."""
    if number.i < 2:
        return None
    operator, noun = number.doc[number.i - 1], number.doc[number.i - 2]
    if operator.lemma_ != "of" or noun.pos_ != "NOUN":
        return None
    if (number.head == operator and unit.head == noun and operator.head == noun
            and _partitive_measure(number) is not None):
        return noun, operator
    if number.head != unit:
        return None
    if ((operator.dep_ == "prep" and operator.head == noun and unit.head == operator and unit.dep_ == "pobj")
            or (operator.dep_ == "quantmod" and operator.head == number and noun.dep_ == "pobj"
                and noun.head.dep_ == "prep" and unit.head in (noun.head.head, noun))
            or (operator.dep_ == noun.dep_ == "quantmod" and operator.head == noun.head == number
                and unit.dep_ == "pobj" and unit.head.dep_ == "prep")):
        return noun, operator
    return None

def _covered_quantity_clause(
    source: Held, info: Any, root: Any, written: Sequence[tuple[str, str, int, int]],
    ahead: int, bound: Mapping[str, Held],
) -> tuple[int, int] | None:
    """Cover a measured adjunct only through its declared grammatical relation."""
    if source.measure is None or source.at is None:
        return None
    metadata = _argument_metadata(info)
    labels = {label for rule in metadata if isinstance(rule, ArgumentRole)
              for label in (rule.label, rule.designation) if label}
    if source.role_label not in labels:
        return None
    number = next((token for token in root.subtree if token.idx >= ahead
                   and _back(written, token.idx - ahead) == source.at[0]), None)
    if number is None or number.text != source.value:
        return None
    partitive = _partitive_measure(number)
    unit, joiner = partitive[1:] if partitive is not None else _adjacent_measure_unit(number)
    if unit is None:
        return None
    noun = unit.head if number.head.i == unit.i else number.head
    genitive = _quantity_genitive(number, unit)
    if genitive is not None:
        noun, of = genitive
    addressed = unit if genitive is not None and noun.head == number else noun
    prep = addressed.head
    if addressed.dep_ != "pobj" or prep.dep_ != "prep":
        return None
    relations = [rule for rule in metadata
                 if isinstance(rule, PrepositionalOperand) and rule.preposition == prep.lemma_]
    if len(relations) != 1:
        return None
    anchor_name = relations[0].anchor
    if anchor_name is not None:
        anchor = bound.get(anchor_name)
        if (anchor is None or anchor.clause_content is not ClauseContent.DIRECT_OPERAND
                or anchor.clause_at != _back(written, root.idx - ahead) or anchor.source != source.source):
            return None
    if prep.head != root:
        # The exact direct operand can own the adjunct in the dependency
        # tree. Its contract still has to declare the relation and anchor.
        owner = prep.head
        if (anchor_name is None or anchor.at is None or owner.head != root
                or owner.dep_ not in {"dobj", "obj"}
                or not anchor.at[0] <= _back(written, owner.idx - ahead) < anchor.at[1]):
            return None
    role = _role_words(noun, unit_at=unit.i)
    if " ".join(part.lemma_.casefold() for part in role) != source.role_label:
        return None
    tokens = set(prep.subtree)
    allowed = {prep.i, number.i, unit.i, *(part.i for part in role),
               *(child.i for child in addressed.children
                 if child.dep_ == "det" and "Art" in child.morph.get("PronType"))}
    if joiner is not None:
        allowed.add(joiner.i)
    if genitive is not None:
        tokens.update(unit.subtree)
        allowed.add(of.i)
    span = sorted(tokens, key=lambda word: word.i)
    if {part.i for part in span} != allowed or span[-1].i - span[0].i + 1 != len(span):
        return None
    if _back(written, unit.idx + len(unit.text) - ahead) != source.at[1]:
        return None
    return _back(written, span[0].idx - ahead), _back(written, span[-1].idx + len(span[-1].text) - ahead)


def _independent_operation_denial(
    form: Any, said: str, operations: Collection[str], *, selector: str,
) -> tuple[str, str, int] | None:
    """Project one action whose declared effect excludes all explicit prohibitions."""
    excludes = getattr(form, "excludes_operation_effect", None)
    if not callable(excludes):
        return None
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(_operation_grammar(plain, operations))
    if doc is None:
        return None
    from core.language.contrastive_apposition import contrastive_apposition, mask_apposition

    declared = {name.casefold(): name for name in operations}
    sentences = tuple(doc.sents)
    if len(sentences) == 1:
        sentence, = sentences
        root = sentence.root
        roles = {rule.label for rule in _argument_metadata(form.model_fields[selector])
                 if isinstance(rule, ArgumentRole)}
        for anchor in root.children:
            if (anchor.dep_ not in {"obj", "dobj"}
                    or anchor.lemma_ not in roles and anchor.text.casefold() not in declared):
                continue
            apposition = contrastive_apposition(anchor)
            if apposition is None and anchor.i + 4 < sentence.end:
                # A declared operator can be read as a separate verb and its
                # negation placed on the carrier. Recover only the entire
                # delimited alternate, then prove the remaining command anew.
                opening, negation, alternative, closing = doc[anchor.i + 1:anchor.i + 5]
                if (opening.text == closing.text == "," and negation.dep_ == "neg"
                        and alternative.head == root and alternative.dep_ in {"dep", "xcomp"}
                        and negation.head in {root, alternative}
                        and all(word in {alternative, negation} or word.is_punct for word in alternative.subtree)):
                    apposition = opening, closing, (alternative,)
            if apposition is None:
                continue
            opening, closing, alternative = apposition
            denied = declared.get(alternative[0].text.casefold()) if len(alternative) == 1 else None
            if denied is None:
                continue
            projected = mask_apposition(said, opening, closing, lambda index: _back(written, index - ahead))
            if nominal := _nominal_operation(form, selector, operations, projected):
                start, end, _ = nominal
                positive = declared.get(said[start:end].casefold())
                if positive is not None and excludes(positive, denied):
                    return projected, positive, 0

    acts = requested_predicates(doc)
    if len(acts) != 1:
        return None
    root = doc[next(iter(acts))]
    first = root.sent
    others = tuple(sentence for sentence in doc.sents if sentence.root != root)
    positive = declared.get(root.lemma_.casefold())
    if root != first.root or the_verbs_asked_of_her(doc.text) != [root.lemma_.casefold()]:
        return None

    def denies_an_excluded_effect(denied: Any) -> bool:
        negative = declared.get(denied.lemma_.casefold())
        return (
            negative is not None and excludes(positive, negative)
            and any(word.dep_ == "neg" for word in denied.children)
            and not any(word.dep_ in {"advcl", "acl", "relcl", "cc", "conj", "xcomp", "ccomp", "mark", "nsubjpass"}
                        for word in denied.subtree if word != denied)
        )

    if others:
        if positive is None:
            return None
        for sentence in others:
            denied = sentence.root
            imperative = denied.tag_ == "VB" and not any(
                word.dep_ == "nsubj" or (word.dep_ == "aux" and word.tag_ != "VB")
                for word in denied.children
            )
            if not imperative:
                return None
            carrier = getattr(form, "operation_exclusion_carrier", None)
            if denied.lemma_ == carrier:
                objects = [word for word in denied.children if word.dep_ in {"obj", "dobj"} and word.pos_ == "NOUN"]
                if len(objects) != 1:
                    return None
                noun, = objects
                articles = [word for word in noun.children if word.dep_ == "det"
                            and "Ind" in word.morph.get("Definite")]
                negative = declared.get(noun.lemma_)
                if (negative is None or not excludes(positive, negative) or len(articles) != 1
                        or tuple(noun.subtree) != (articles[0], noun)
                        or not any(word.dep_ == "neg" for word in denied.children)
                        or any(word not in {denied, noun, articles[0]} and not word.is_punct
                               and not (word.head == denied and word.dep_ in {"aux", "neg"}) for word in sentence)):
                    return None
            elif not denies_an_excluded_effect(denied):
                return None
        start = _back(written, first.start_char - ahead)
        end = _back(written, first.end_char - ahead)
        return said[start:end], positive, start

    # An operator can also be the direct object and its denied counterpart
    # parsed as a verbal complement, e.g. an uppercase operation acronym.
    for operator in root.children:
        positive_name = declared.get(operator.text.casefold())
        if (operator.dep_ not in {"obj", "dobj"} or not operator.text.isupper()
                or positive_name is None or operator.i + 4 >= first.end):
            continue
        opening, negation, alternative, closing = doc[operator.i + 1:operator.i + 5]
        denied_name = declared.get(alternative.text.casefold())
        if (opening.text != "," or closing.text != "," or negation.dep_ != "neg"
                or denied_name is None or not excludes(positive_name, denied_name)
                or alternative.dep_ != "xcomp" or alternative.head != root or negation.head != alternative
                or any(word not in (alternative, negation) and not word.is_punct for word in alternative.subtree)):
            continue
        projected = mask_apposition(said, opening, closing, lambda index: _back(written, index - ahead))
        if _nominal_operation(form, selector, operations, projected) is not None:
            return projected, positive_name, 0

    def affirmative_excluding(separator: Any, denied: str) -> tuple[str, str, int] | None:
        affirmative = said[:_back(written, separator.idx - ahead)].rstrip(" ,")
        operation = positive
        if operation is None:
            plain_prefix, _ = _in_plain_words(affirmative, _written_in(affirmative))
            prefix, _ = _read_as_asked(plain_prefix)
            carrier = _operation_carrier(form, selector, operations, prefix, affirmative)
            if carrier is not None:
                operation = carrier[3]
        return (affirmative, operation, 0) if operation is not None and excludes(operation, denied) else None

    # A trailing negative apposition can exclude an operation by its noun.
    # Require the whole apposition and a declaration that the effects cannot coincide.
    for noun in first:
        denied = declared.get(noun.lemma_.casefold())
        if denied is None or noun.pos_ != "NOUN" or noun.dep_ != "appos":
            continue
        articles = [word for word in noun.children if word.dep_ == "det" and "Ind" in word.morph.get("Definite")]
        if len(articles) != 1 or tuple(noun.subtree) != (articles[0], noun):
            continue
        article, = articles
        if article.i < first.start + 2:
            continue
        separator, negation = doc[article.i - 2:article.i]
        if (separator.text != "," or negation.dep_ != "neg" or negation.head != noun.head
                or any(not word.is_punct and not word.is_space for word in doc[noun.i + 1:])):
            continue
        if reading := affirmative_excluding(separator, denied):
            return reading

    for denied in root.children:
        if positive is None or denied.dep_ not in {"dep", "conj", "xcomp"} or denied.pos_ != "VERB":
            continue
        terms = tuple(word for word in denied.subtree if not (word.is_punct or word.is_space))
        if len(terms) != 3 or terms[1] != denied or not denies_an_excluded_effect(denied):
            continue
        denial, _, reference = terms
        if (denial.dep_ != "neg" or reference.dep_ not in {"obj", "dobj"} or reference.head != denied
                or reference.pos_ != "PRON" or "Neut" not in reference.morph.get("Gender")
                or "Sing" not in reference.morph.get("Number") or denial.i <= first.start
                or doc[denial.i - 1].text != ","
                or any(word.i not in {part.i for part in terms} and not (word.is_punct or word.is_space)
                       for word in doc[denial.i:])):
            continue
        if reading := affirmative_excluding(doc[denial.i - 1], declared[denied.lemma_]):
            return reading

    # The contrast can attach to the act or to its opaque direct locator.
    # Only a complete trailing substitution of declared operators can be projected.
    locators = {word for word in first if word.dep_ in {"obj", "dobj", "pobj"}
                and (index := positions.get(word.idx - ahead)) is not None and written[index][0] != "number"}
    for relation in first:
        if relation.lemma_ != "of":
            continue
        if relation.dep_ == "prep" and relation.head == root:
            members = tuple(relation.subtree)
        elif relation.dep_ == "cc" and relation.head in locators and relation.i + 1 < first.end:
            alternative = doc[relation.i + 1]
            by_operand = alternative.head == relation.head and alternative.dep_ == "conj" and not tuple(alternative.children)
            misattached = (alternative.head == root and alternative.dep_ in {"ccomp", "obj", "dobj"}
                           and alternative.pos_ == "PROPN"
                           and all(word.i < relation.i for word in alternative.children))
            if not (by_operand or misattached):
                continue
            members = (*relation.subtree, alternative)
        else:
            continue
        if len(members) != 3 or any(not (word.is_punct or word.is_space) for word in doc[members[-1].i + 1:]):
            continue
        contrast, edge, alternative = members
        if (edge != relation or contrast.lemma_ != "instead" or contrast.dep_ != "advmod"
                or alternative.i - contrast.i != 2):
            continue
        if relation.dep_ == "prep" and (alternative.dep_ != "pobj" or alternative.head != edge):
            continue
        denied = declared.get(alternative.text.casefold())
        if denied is not None and (reading := affirmative_excluding(contrast, denied)):
            return reading

    if positive is None:
        return None
    siblings = [word for word in root.children if word.dep_ == "conj" and word.pos_ == "VERB"]
    if len(siblings) != 1:
        return None
    denied, = siblings
    if not denies_an_excluded_effect(denied):
        return None
    joiners = [word for word in root.children if word.dep_ == "cc"
               and "Cmp" in word.morph.get("ConjType") and root.i < word.i < denied.left_edge.i]
    if len(joiners) != 1:
        return None
    joiner, = joiners
    denied_words = {part.i for part in denied.subtree}
    if any(word.i not in denied_words and not (word.is_space or word.is_punct) for word in doc[joiner.i + 1:]):
        return None
    end = _back(written, joiner.idx - ahead)
    return said[:end].rstrip(" ,"), positive, 0


def _compose_operation_properties(
    form: Any, said: str, *, selector: str, eligible: Collection[str],
    operations: Mapping[str, OptionArguments], fields: Collection[str],
) -> Inputs | None:
    """Apply only independently proved settings to one already bound effect."""
    from core.cognition.artifact_property_clauses import property_clause_spans, read_property_clause

    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(_operation_grammar(plain, operations))
    if doc is None:
        return None
    # This reader proves the entire second clause against the first
    # operation's typed settings, even if its head parsed as a nominal.
    clauses = property_clause_spans(said, doc, ahead, written, reparse_setting=True)
    if not clauses:
        return None

    (_, end), *settings = clauses
    if not 0 < end < len(said):
        return None
    anchor_text = said[:end]
    anchor, _ = bind_exact_operation_request(form, anchor_text, eligible=eligible, action_selector=selector)
    if anchor is None:
        return None
    selected = anchor.given.get(selector, form.model_fields[selector].default)
    if selected not in operations or selected.casefold() not in eligible:
        return None
    available = (set(fields) & operations[selected].optional) - anchor.given.keys()
    if not available:
        return None

    digest = hashlib.sha256(said.encode()).hexdigest()
    additions = {}
    for start, end in settings:
        clause = said[start:end]
        first = start + len(clause) - len(clause.lstrip())
        readings = read_property_clause(form, said[first:end].rstrip(), allowed_fields=available, same_artifact=True)
        if readings is None or readings.keys() & additions.keys():
            return None
        for name, evidence in readings.items():
            if evidence.at is None:
                return None
            low, high = evidence.at
            additions[name] = replace(evidence, at=(first + low, first + high),
                                      construction_span=(first, end), utterance_digest=digest)

    return replace(anchor, given=anchor.given | {name: part.value for name, part in additions.items()},
                   came_from={name: replace(part, utterance_digest=digest) for name, part in anchor.came_from.items()}
                   | additions)


def _operation_selectors(fields: Mapping[str, Any]) -> set[str]:
    return {rule.selector for info in fields.values() for rule in info.metadata if isinstance(rule, OperationField)}


def bind_exact_operation_request(
    form: Any, said: str, *, eligible: Collection[str], admit_declared_default: bool = False,
    action_selector: str | None = None,
    on_pending: Callable[[PendingArguments], None] | None = None,
) -> tuple[Inputs | None, str]:
    """Bind a complete single-clause request using only structural observations.

    The caller supplies the operations its execution contract admits. Every
    content token must be covered by the requested operation or by a bound
    observation. An unresolved adjunct or an unbound second operand therefore
    cannot quietly turn into a broader default call.
    """
    selectors = _operation_selectors(form.model_fields)
    if action_selector is not None:
        selectors.add(action_selector)
    if len(selectors) != 1:
        return None, ""
    selector, = selectors
    field = form.model_fields.get(selector)
    if field is None or get_origin(field.annotation) is not Literal:
        return None, ""
    operations = operation_argument_contracts(form, selector)
    if "{" in said or "[" in said:
        from core.cognition.structured_operation_arguments import bind_written_payload

        structured = bind_written_payload(form, said, selector=selector, operations=operations, eligible=eligible)
        if structured is not None:
            return structured
    from core.cognition.operation_observations import read_addressed_operation_instrument, read_nominal_operation_budget

    budgeted = read_nominal_operation_budget(form, said, selector=selector, operations=operations, eligible=eligible)
    if budgeted is not None:
        return budgeted, ""
    instrumented = read_addressed_operation_instrument(form, said, selector=selector, operations=operations, eligible=eligible)
    if instrumented is not None:
        return instrumented, ""
    denial = _independent_operation_denial(form, said, operations, selector=selector)
    if denial is not None:
        clause, positive, offset = denial
        if positive.casefold() not in eligible:
            return None, ""
        result, detail = bind_exact_operation_request(
            form, clause, eligible={positive.casefold()}, action_selector=selector, on_pending=on_pending,
        )
        if result is None:
            return None, detail
        digest = hashlib.sha256(said.encode()).hexdigest()

        def shifted(span: tuple[int, int] | None) -> tuple[int, int] | None:
            return (span[0] + offset, span[1] + offset) if span is not None else None

        return replace(result, came_from={
            name: replace(
                evidence, utterance_digest=digest, at=shifted(evidence.at),
                clause_at=evidence.clause_at + offset if evidence.clause_at is not None else None,
                construction_span=shifted(evidence.construction_span),
                component_spans=tuple((start + offset, end + offset) for start, end in evidence.component_spans),
            )
            for name, evidence in result.came_from.items()
        }), ""
    separate_fields = getattr(form, "operation_property_fields", frozenset())
    if separate_fields:
        combined = _compose_operation_properties(
            form, said, selector=selector, eligible=eligible, operations=operations, fields=separate_fields,
        )
        if combined is not None:
            return combined, ""
    effect_reader = getattr(form, "observed_argument_effect", None)
    if callable(effect_reader) and (reading := effect_reader(said)) is not None:
        forecast, observed_operands = reading
        checked_spans = {(operand.source, operand.at) for operand in observed_operands if operand.at is not None}
        evidence = (*(item for item in held_in(said) if (item.source, item.at) not in checked_spans), *observed_operands)
        verified = what_each_input_is(form, evidence, said=said, near=lambda *_: {},
                                      order=lambda *_: None, operation_effects=forecast, action_selector=selector)
        if verified.ready:
            return (verified, "") if verified.given.get(selector) in eligible else (None, "")
    if "," in said and getattr(form, "operation_protocol", None):
        fronted = _fronted_nominal_operation(form, selector, operations, said, eligible)
        if fronted is not None:
            return fronted, ""
    original = said
    projection = _nominal_operation(form, selector, operations, said)
    if projection is not None:
        operator_at, operator_end, operand_at = projection
        said = original[operator_at:operator_end] + " " + original[operand_at:]
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    plain = _operation_grammar(plain, operations)
    parsed, ahead = _read_as_asked(plain)
    if parsed is None:
        return None, ""
    sentences = tuple(parsed.sents)
    if not sentences:
        return None, ""
    root = sentences[0].root
    requested = root.lemma_.casefold()
    default_predicate = getattr(form, "direct_default_predicate", None)
    explicit_default = requested == default_predicate and root.i in requested_predicates(parsed)
    if len(sentences) != 1:
        return None, "The request has unresolved operation clauses" if explicit_default else ""
    if projection is None and "," in said and (requested in eligible or requested == default_predicate):
        fronted_operand = _fronted_operation_operand(form, said, root, written, ahead, eligible, selector)
        if fronted_operand is not None:
            return fronted_operand, ""
    options = [option for option in operations
               if option.casefold() == requested and requested in eligible]
    using_default = False
    if not options and (admit_declared_default or explicit_default):
        info = form.model_fields[selector]
        default = info.default
        if (isinstance(default, str) and default in operations and default.casefold() in eligible
                and not _operation_mentions(original, info, operations).has_name):
            options = [default]
            using_default = True
    if (not options and on_pending is not None and projection is None and not written
            and requested_predicates(parsed) == directed_predicates(parsed) == {root.i}):
        pending = _declared_effect_with_missing_object(form, selector, operations, root, ahead, held_in(said))
        if pending is not None and pending.operation.casefold() in eligible:
            on_pending(pending)
            return None, pending.question
    if (len(options) != 1
            or requested_predicates(parsed) != frozenset({root.i})
            or directed_predicates(parsed) != {root.i}):
        return None, "The request has unresolved operation clauses" if explicit_default else ""

    observations = held_in(said)
    inputs = what_each_input_is(
        form, observations, said=said, near=lambda _part, _fields: {},
        order=lambda _one, _other, _first, _second: None, action_selector=selector,
    )
    if selector in inputs.came_from and not using_default:
        begin = _back(written, root.idx - ahead)
        end = _back(written, root.idx + len(root.text) - ahead)
        operation = replace(inputs.came_from[selector], at=(begin, end),
                            utterance_digest=hashlib.sha256(said.encode()).hexdigest())
        inputs = replace(inputs, came_from=inputs.came_from | {selector: operation})
    if not inputs.ready:
        missing = frozenset(inputs.open)
        detail = ("Open inputs include " + ", ".join(sorted(missing))
                  if missing else "Input assignment did not complete")
        if on_pending is not None and inputs.assignment_complete and missing and inputs.given.get(selector) == options[0]:
            pending = _operation_with_unresolved_operand(
                form, options[0], inputs, root, ahead, begins, written, observations,
            )
            if pending is None and missing <= operations[options[0]].required:
                pending = _unspoken_operation_arguments(form, selector, options[0], inputs, root, ahead, written)
            if pending is not None:
                on_pending(pending)
        return None, detail
    if inputs.given.keys() != inputs.came_from.keys():
        return None, "An input lacks a current literal observation"
    if inputs.given.get(selector, form.model_fields[selector].default if using_default else None) != options[0]:
        return None, "The given inputs do not support the requested operation"

    spans = []
    for name, source in inputs.came_from.items():
        if name == selector:
            continue
        if (source.at is None or source.outside or source.asks or source.reference
                or source.antecedent is not None):
            return None, "An input lacks a current literal observation"
        quantity_clause = _covered_quantity_clause(source, form.model_fields[name], root, written, ahead, inputs.came_from)
        spans.append(source.construction_span or quantity_clause or source.at)
    for token in parsed:
        if token.i == root.i or token.is_space or token.is_punct or token.idx < ahead:
            continue
        if token.head.i == root.i and token.dep_ in ("nsubj", "aux", "intj"):
            continue
        begin = _back(written, token.idx - ahead)
        end = _back(written, token.idx + len(token.text) - ahead)
        if not any(left <= begin and end <= right and begin < right for left, right in spans):
            return None, "Part of the request is outside the bound input contract"
    if projection is not None:
        digest = hashlib.sha256(original.encode()).hexdigest()
        offset = operand_at - (operator_end - operator_at + 1)
        sources = {}
        for name, source in inputs.came_from.items():
            if name == selector:
                sources[name] = replace(source, at=(operator_at, operator_end), utterance_digest=digest,
                                        construction_span=(0, operand_at))
                continue
            assert source.at is not None
            span = source.construction_span
            sources[name] = replace(
                source, at=(source.at[0] + offset, source.at[1] + offset), utterance_digest=digest,
                clause_at=operator_at if source.clause_at is not None else None,
                construction_span=(span[0] + offset, span[1] + offset) if span else None,
            )
        inputs = replace(inputs, came_from=sources)
    return inputs, ""



def _fronted_operation_operand(
    form: Any, said: str, root: Any, written: Sequence[tuple[str, str, int, int]], ahead: int,
    eligible: Collection[str], selector: str,
) -> Inputs | None:
    """Read a fronted argument by proving its ordinary attachment to one act."""
    if root.i < 2 or root.doc[root.i - 1].text != ",":
        return None
    relations = {
        entry.preposition for info in form.model_fields.values() for entry in _argument_metadata(info)
        if isinstance(entry, PrepositionalOperand)
    }
    front = [prep for prep in root.children if prep.dep_ == "prep" and prep.lemma_ in relations
             and prep.left_edge.i == root.sent.start and prep.right_edge.i == root.i - 2]
    if len(front) != 1:
        return None
    adjunct, = front
    prefix_begin = _back(written, adjunct.left_edge.idx - ahead)
    if said[:prefix_begin].strip():
        return None
    prefix_end = _back(written, root.doc[root.i - 1].idx - ahead)
    operation_begin = _back(written, root.idx - ahead)
    operation_text = said[operation_begin:].rstrip(" .!?\t\r\n")
    operand_text = said[prefix_begin:prefix_end].rstrip()
    operand_begin = len(operation_text) + 1
    result, _ = bind_exact_operation_request(
        form, operation_text + " " + operand_text, eligible=eligible, action_selector=selector,
    )
    if result is None:
        return None

    def original_span(span: tuple[int, int] | None) -> tuple[int, int] | None:
        if span is None:
            return None
        begin, end = span
        if end <= len(operation_text):
            return begin + operation_begin, end + operation_begin
        if begin >= operand_begin:
            return begin - operand_begin + prefix_begin, end - operand_begin + prefix_begin
        return None

    digest = hashlib.sha256(said.encode()).hexdigest()
    observations = {}
    for name, observation in result.came_from.items():
        position = original_span(observation.at)
        construction = original_span(observation.construction_span)
        clause_at = observation.clause_at
        clause = original_span((clause_at, clause_at + 1)) if clause_at is not None else None
        components = tuple(original_span(span) for span in observation.component_spans)
        if (position is None or (observation.construction_span is not None and construction is None)
                or (clause_at is not None and clause is None) or any(span is None for span in components)):
            return None
        observations[name] = replace(
            observation, at=position, construction_span=construction, clause_at=clause[0] if clause else None,
            component_spans=tuple(span for span in components if span is not None), utterance_digest=digest,
        )
    return replace(result, came_from=observations)


def _declared_effect_with_missing_object(
    form: Any, selector: str, operations: Mapping[str, Any], root: Any, ahead: int, observations: Sequence[Held],
) -> PendingArguments | None:
    """Use a declared effect's argument structure to ask for its missing object."""
    from core.language.concepts import object_class_of

    info = form.model_fields[selector]
    extra = info.json_schema_extra
    descriptions = extra.get("enumDescriptions") if isinstance(extra, dict) else None
    choices = get_args(info.annotation)
    kinds = getattr(form, "operation_operand_kinds", {})
    if not isinstance(descriptions, (list, tuple)) or len(descriptions) != len(choices) or not kinds:
        return None
    requested = [token for token in root.children if token.dep_ in {"obj", "dobj"} and token.pos_ == "NOUN"]
    if len(requested) != 1:
        return None

    proved = []
    for operation, description in zip(choices, descriptions, strict=True):
        if not isinstance(description, str) or operation not in operations or len(operations[operation].required) != 1:
            continue
        (name,) = operations[operation].required
        kind = kinds.get(name)
        if not kind:
            continue
        declaration = parse(description)
        if declaration is None or len(tuple(declaration.sents)) != 1:
            continue
        effect = next(declaration.sents).root
        if effect.pos_ != "VERB" or effect.lemma_ != root.lemma_:
            continue
        objects = [token for token in effect.children if token.dep_ in {"obj", "dobj"}]
        if len(objects) != 1:
            continue
        obj, = objects
        patients = (obj, *obj.conjuncts)
        nouns = object_class_of(kind) or {kind}
        stated_patients = {patient.lemma_ for patient in patients}
        if not stated_patients <= nouns:
            continue
        covered = {effect, *patients}
        covered.update(token for patient in patients for token in patient.children
                       if token.dep_ == "det" or (token.dep_ == "cc" and token.lemma_ == "or"))
        if not all(token in covered or token.is_punct or token.is_space for token in declaration):
            continue
        pending = _operation_with_unresolved_operand(
            form, operation, Inputs(given={selector: operation}, open={name: ""}),
            root, ahead, {}, (), observations, declared_patients=stated_patients,
        )
        if pending is not None:
            proved.append(pending)
    return proved[0] if len(proved) == 1 else None


def _operation_with_unresolved_operand(
    form: Any, operation: str, inputs: Inputs, root: Any, ahead: int, begins: dict[int, int],
    written: Sequence[tuple[str, str, int, int]], observations: Sequence[Held], *,
    declared_patients: set[str] | None = None,
) -> PendingArguments | None:
    """Retain literal options when the direct object still needs a referent."""
    fields = form.model_fields
    direct = [name for name in inputs.open if ClauseContent.DIRECT_OPERAND in _argument_metadata(fields[name])]
    if len(direct) != 1:
        return None
    field, = direct
    references = {item.at for item in observations if item.reference}
    from core.language.concepts import object_class_of

    category = getattr(form, "operation_operand_kinds", {}).get(field)
    class_members = (object_class_of(category) or {category}) if category else set()
    labels = set(declared_patients if declared_patients is not None else class_members)
    admits_kind = category and (declared_patients is None or category in declared_patients)
    if admits_kind and (source_kinds := getattr(form, "unresolved_operand_source_kinds", None)) is not None:
        labels.update(source_kinds(field))
    objects = []
    for word in root.children:
        if word.dep_ not in {"dobj", "obj"}:
            continue
        beneficiary = _caller_beneficiary_terms(root, word)
        span = (_back(written, word.idx - ahead), _back(written, word.idx + len(word.text) - ahead))
        if word.pos_ == "PRON" and span in references:
            objects.append(({word.i, *beneficiary}, ""))
            continue
        terms = tuple(child for child in word.subtree if child.i not in beneficiary)
        if any(child != word and (child.dep_ not in {"det", "amod", "compound", "poss"} or child.idx - ahead in begins)
               for child in terms):
            continue
        covered = {*(part.i for part in word.subtree), *beneficiary}
        if word.lemma_ in labels:
            objects.append((covered, ""))
        elif (admits_kind and word.lemma_ not in class_members and word.pos_ == "NOUN" and terms[-1] == word
              and word.i - terms[0].i + 1 == len(terms)
              and any((term.dep_ == "det" and "Dem" in term.morph.get("PronType"))
                      or (term.dep_ == "poss" and "Yes" in term.morph.get("Poss")) for term in terms)):
            # The reference is definite, but its kind and identity remain
            # unobserved. Keep a conditional question for the typed slot.
            description = word.doc.text[terms[0].idx:word.idx + len(word.text)]
            objects.append((covered, description))
    if len(objects) != 1 or any(word.dep_ == "neg" for word in root.children):
        return None
    (object_terms, description), = objects
    covered = {root.i, *object_terms, *(word.i for word in root.children if word.dep_ in {"aux", "nsubj", "intj"})}
    arguments = dict(inputs.given)
    for prep in root.children:
        if prep.dep_ != "prep":
            continue
        options = [name for name in inputs.open if any(
            isinstance(rule, PrepositionalOperand) and rule.anchor == field and rule.preposition == prep.lemma_
            for rule in _argument_metadata(fields[name])
        )]
        operands = [(word, begins[word.idx - ahead]) for word in prep.children
                    if word.dep_ == "pobj" and word.idx - ahead in begins]
        if len(options) != 1 or len(operands) != 1:
            continue
        name, = options
        (word, index), = operands
        members = {token.i for token in prep.subtree if not token.is_punct}
        articles = {token.i for token in word.children
                    if token.dep_ == "det" and "Art" in token.morph.get("PronType")}
        if members != {prep.i, word.i, *articles} or name in arguments:
            continue
        _, value, start, end = written[index]
        info = fields[name]
        candidates = [typed for item in observations if item.at == (start, end) and item.value == value
                      for valid, typed in [_could_be(item, info, _semantic_type(info))] if valid]
        if candidates and all(candidate == candidates[0] for candidate in candidates):
            arguments[name] = candidates[0]
            covered.update(members)
    missing = frozenset(inputs.open) - arguments.keys()
    if missing != {field} or any(word.i not in covered and not (word.is_space or word.is_punct)
                                 for word in root.sent if word.idx >= ahead):
        return None
    label = field.replace("_", " ")
    question = (f"If ‘{description}’ refers to a {category}, what is its {label}?"
                if description else f"What should Aura use for {label}?")
    return PendingArguments(operation, arguments, missing, question)


def _unspoken_operation_arguments(
    form: Any, selector: str, operation: str, inputs: Inputs, root: Any, ahead: int,
    written: Sequence[tuple[str, str, int, int]],
) -> PendingArguments | None:
    """Retain a complete act whose remaining required values were left unstated."""
    spans = []
    for name, value in inputs.came_from.items():
        if name == selector:
            continue
        if (value.at is None or value.outside or value.asks or value.reference or value.antecedent is not None):
            return None
        quantity = _covered_quantity_clause(value, form.model_fields[name], root, written, ahead, inputs.came_from)
        spans.append(value.construction_span or quantity or value.at)
    beneficiaries = _caller_beneficiary_terms(root)
    for word in root.sent:
        if (word.idx < ahead or word.i == root.i or word.is_punct or word.is_space
                or word.i in beneficiaries
                or (word.head == root and word.dep_ in {"aux", "nsubj", "intj"})):
            continue
        begin = _back(written, word.idx - ahead)
        end = _back(written, word.idx + len(word.text) - ahead)
        if not any(left <= begin and end <= right for left, right in spans):
            return None
    missing = frozenset(inputs.open)
    names = ", ".join(field.replace("_", " ") for field in sorted(missing))
    return PendingArguments(operation, inputs.given, missing, f"What should Aura use for {names}?")


def bind_exact_literal_action(
    form: Any, said: str, *, on_pending: Callable[[PendingArguments], None] | None = None,
    on_artifact_medium: Callable[[str, str, dict[str, Any]], None] | None = None,
    _read_fronted: bool = True, _instrument: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str, str]:
    """Resolve literal content and attached options by their declared grammatical address."""
    declarations = [
        (name, action) for name, field in form.model_fields.items() for action in _argument_metadata(field)
        if isinstance(action, LiteralAction)
    ]
    if not declarations:
        return None, "", ""
    written = _written_in(said)
    description_fields = {
        field: descriptor for field, info in form.model_fields.items() for descriptor in _argument_metadata(info)
        if isinstance(descriptor, ArtifactSubject)
    }
    has_quote = any(sort == "quoted words" for sort, *_ in written)
    question = getattr(form, "literal_content_question", "")
    if not has_quote and not description_fields and not question:
        return None, "", ""
    plain, begins = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    if doc is None:
        return None, "", ""
    sentences = tuple(doc.sents)
    root = sentences[0].root
    if (has_quote and len(sentences) == 1 and doc[-1].text == "." and doc[-1].is_punct
            and not any(word.dep_ in {"obj", "dobj"} and word.idx - ahead in begins for word in root.children)):
        # Sentence punctuation can change the parser's attachment of an
        # opaque quotation. The clause and the caller's literals stay intact.
        end = _back(written, doc[-1].idx - ahead)
        if said[end:].strip() == "." and not any(first <= end < last for _, _, first, last in written):
            return bind_exact_literal_action(
                form, said[:end].rstrip(), on_pending=on_pending, _read_fronted=_read_fronted, _instrument=_instrument,
            )
    if _instrument is None and getattr(form, "literal_property_clauses", False):
        from core.cognition.artifact_property_clauses import compose_artifact_request

        composed = compose_artifact_request(
            form, said, doc, ahead, written,
            lambda clause, collect: bind_exact_literal_action(form, clause, on_pending=collect),
            on_pending,
            read_with_settings=lambda clause, values: bind_exact_literal_action(form, clause, _instrument=values),
        )
        if composed is not None:
            return composed
    if len(sentences) != 1:
        return None, "", ""
    if _instrument is None and _read_fronted:
        from core.cognition.artifact_property_clauses import fronted_literal_instrument

        if fronted := fronted_literal_instrument(form, said, root, ahead, written):
            clause, options = fronted
            return bind_exact_literal_action(
                form, clause, on_pending=on_pending, _read_fronted=False, _instrument=options,
            )
    if requested_predicates(doc) != {root.i} or the_verbs_asked_of_her(plain) != [root.lemma_.casefold()]:
        if _read_fronted and (reordered := _fronted_literal_option(form, said, written, root, ahead)):
            return bind_exact_literal_action(form, reordered, on_pending=on_pending, _read_fronted=False)
        if on_pending is not None:
            from core.cognition.located_arguments import read_coordinated_option

            pending = read_coordinated_option(form, said, doc, ahead, begins, written)
            if pending is not None:
                on_pending(pending)
                return None, pending.operation, pending.question
        return None, "", ""
    if _instrument is None and root.lemma_ == "use":
        from core.cognition.artifact_property_clauses import literal_instrument

        instrument = literal_instrument(form, said, root, ahead, written)
        if instrument is not None:
            clause, options = instrument
            return bind_exact_literal_action(
                form, clause, on_pending=on_pending, _read_fronted=False, _instrument=options,
            )
    assignments = [(name, action) for name, action in declarations
                   if action.property_assignment and action.predicate == root.lemma_]
    if len(assignments) == 1 and _instrument is None:
        from core.cognition.artifact_property_clauses import read_artifact_property_assignment

        name, action = assignments[0]
        supplied = read_artifact_property_assignment(
            form, root, (name, *action.required_inputs), action.object_kind, ahead, written, begins,
        )
        if supplied is not None:
            if action.fixed_input is not None:
                field, value = action.fixed_input
                if field in supplied and supplied[field] != value:
                    return None, "", ""
                supplied[field] = value
            return supplied, action.predicate, ""
    declarations = [(name, action) for name, action in declarations if not action.property_assignment]
    particles = [word for word in root.children if word.dep_ == "prt"]
    matches = [
        (name, action, tuple(word for word in root.children
                            if word.dep_ in {"prt", "advmod"} and word.lemma_ == action.particle))
        for name, action in declarations if action.predicate == root.lemma_.casefold()
    ]
    matches = [(name, action, forms) for name, action, forms in matches
               if (action.particle and len(forms) == 1 and all(particle in forms for particle in particles))
               or (not action.particle and not particles)]
    opaque_operands = tuple(word for word in root.children if word.dep_ in {"dobj", "obj"}
                            and (index := begins.get(word.idx - ahead)) is not None and written[index][0] == "quoted words")
    qualified = [(name, action, (*forms, *manner)) for name, action, forms in matches
                 if action.manner and (manner := _literal_action_manner(root, action.manner, opaque_operands))]
    matches = qualified or [match for match in matches if not match[1].manner]
    recipients = {}
    if any(action.recipient is not None for _, action, _ in matches):
        from core.cognition.literal_artifact_arguments import artifact_recipient

        recipients = {action: reading for _, action, _ in matches if action.recipient is not None
                      and (reading := artifact_recipient(form, root, action, written, begins, ahead)) is not None}
        matches = [match for match in matches if match[1].recipient is None or match[1] in recipients]
    if len(matches) > 1 and any(action.object_kind for _, action, _ in matches):
        from core.language.concepts import object_class_of

        objects = {word.lemma_ for word in root.children if word.dep_ in {"dobj", "obj"}}
        complementary = set()
        if not objects and any(name in description_fields for name, _, _ in matches):
            from core.cognition.literal_artifact_arguments import caller_artifact_complement

            if complement := caller_artifact_complement(root):
                complementary.add(complement[0].lemma_)
        named = [match for match in matches if match[1].object_kind and
                 (objects | (complementary if match[0] in description_fields else set())).intersection(
                     object_class_of(match[1].object_kind) or {match[1].object_kind}
                 )]
        matches = named or [match for match in matches if not match[1].object_kind]
    if len(matches) != 1:
        return None, "", ""
    (content, action, forms), = matches
    operation = " ".join(filter(None, (action.predicate, action.particle)))
    external_options = _instrument or {}
    if external_options and (action.object_kind or content in description_fields or any(
        not any(isinstance(rule, PrepositionalOperand) and rule.anchor == content
                for rule in _argument_metadata(form.model_fields[name])) for name in external_options
    )):
        return None, "", ""
    if content in description_fields:
        from core.cognition.literal_artifact_arguments import read_artifact_description

        return read_artifact_description(
            form, said, doc, ahead, written, root, content, action, description_fields[content],
            on_pending=on_pending, on_artifact_medium=on_artifact_medium,
        )
    if action.object_kind:
        from core.cognition.literal_artifact_arguments import read_literal_artifact

        return read_literal_artifact(
            form, said, doc, ahead, written, begins, root, content, action,
            action_markers={word.i for word in forms}, recipient=recipients.get(action), on_pending=on_pending,
        )
    if action.recipient is not None and action in recipients:
        from core.cognition.literal_artifact_arguments import read_literal_artifact

        envelope = read_literal_artifact(
            form, said, doc, ahead, written, begins, root, content, action, recipient=recipients[action],
            action_markers={word.i for word in forms},
        )
        if envelope[0] is not None:
            return envelope
    observations = held_in(said)
    inputs = what_each_input_is(form, observations, said=said, near=lambda *_: {}, order=lambda *_: None)
    if external_options.keys() & inputs.given.keys():
        return None, operation, "More than one expression supplies the same option."
    given = inputs.given | external_options
    named_options: dict[str, Any] = {}
    named_terms: set[int] = set()
    if len(opaque_operands) == 1 or not opaque_operands and content not in inputs.given:
        from core.cognition.artifact_property_clauses import attached_instruments

        operand = opaque_operands[0] if opaque_operands else root

        def token_span(word: Any) -> tuple[int, int]:
            return (_back(written, word.idx - ahead), _back(written, word.idx + len(word.text) - ahead))

        instrument = attached_instruments(form, said, root, operand, content, token_span, after=operand.i)
        if instrument is not None:
            named_options, named_terms, named_spans = instrument
            if external_options.keys() & named_options.keys():
                return None, operation, "More than one expression supplies the same option."
            for name in inputs.given.keys() & named_options.keys():
                prior = inputs.came_from.get(name)
                if given[name] != named_options[name] or prior is None or prior.at is None or not any(
                    start <= prior.at[0] < prior.at[1] <= end for start, end in named_spans
                ):
                    return None, operation, "More than one expression supplies the same option."
            given.update(named_options)
    fixed = {}
    pending_operation = action.pending_operation or operation
    if action.fixed_input is not None:
        name, value = action.fixed_input
        if name not in form.model_fields or (name in given and given[name] != value):
            return None, operation, "The request has a conflicting action selector."
        fixed[name] = value
        pending_operation = value
    missing = frozenset(action.required_inputs) - given.keys()
    other_gaps = inputs.open.keys() - missing - external_options.keys() - named_options.keys()
    if missing and not other_gaps and inputs.assignment_complete:
        if action.option_fields and not given.keys() & set(action.option_fields):
            return None, "", ""
        if any(word.dep_ == "advcl" and any(term.dep_ == "mark" and term.tag_ == "IN" for term in word.children)
               for word in root.subtree):
            return None, operation, "The request still has a condition outside the delivery contract."
        question = f"The request still needs {', '.join(name.replace('_', ' ') for name in sorted(missing))}."
        if on_pending is not None:
            on_pending(PendingArguments(pending_operation, given | fixed, frozenset(missing), question))
        return None, operation, question
    covered = {root.i, *named_terms, *(word.i for word in forms)}
    for child in root.children:
        if child.dep_ in {"nsubj", "aux", "intj"}:
            covered.add(child.i)
        if (action.to_caller and child.dep_ in {"dobj", "obj", "iobj", "dative"} and child.pos_ == "PRON"
                and "1" in child.morph.get("Person") and "Sing" in child.morph.get("Number")):
            covered.add(child.i)
        if action.to_caller and child.dep_ == "prep" and child.lemma_ == "to":
            recipients = tuple(child.children)
            if (len(recipients) == 1 and recipients[0].dep_ == "pobj" and recipients[0].pos_ == "PRON"
                    and "1" in recipients[0].morph.get("Person") and "Sing" in recipients[0].morph.get("Number")
                    and not any(recipients[0].children)):
                covered.update((child.i, recipients[0].i))
    if not inputs.ready or content not in inputs.given:
        if action.option_fields and not given.keys() & set(action.option_fields):
            return None, "", ""
        placeholders = [word for word in root.children if word.dep_ in {"dobj", "obj"}
                        and "Ind" in word.morph.get("PronType") and not any(word.children)]
        if (question and on_pending is not None and inputs.assignment_complete and inputs.open.keys() == {content}
                and all(word.i in covered or word in placeholders or word.is_space or word.is_punct
                        for word in root.sent if word.idx >= ahead)):
            on_pending(PendingArguments(pending_operation, given | fixed, frozenset({content}), question))
        return None, operation, question or "What exact words should Aura use?"
    source = inputs.came_from.get(content)
    admitted_roles = {ClauseContent.DIRECT_OPERAND, ClauseContent.QUOTATION}
    admitted_roles.update(role for role in _argument_metadata(form.model_fields[content])
                          if isinstance(role, PrepositionalOperand))
    if source is None or source.at is None or source.clause_content not in admitted_roles:
        return None, operation, "The words to deliver are not a literal operand of this request."
    rates = {}
    if getattr(form, "literal_count_rates", None):
        from core.cognition.artifact_property_clauses import declared_count_rates

        for field, (reading, rate_terms) in declared_count_rates(form, doc, root, source, written, ahead).items():
            prior = inputs.came_from.get(field)
            if prior is not None and (prior.at != reading.at or inputs.given[field] != reading.value):
                return None, operation, "More than one expression supplies the same rate."
            rates[field] = reading.value
            covered.update(rate_terms)
    if action.option_fields and not (given.keys() | rates.keys()) & set(action.option_fields):
        return None, "", ""
    spans = [source.construction_span if isinstance(source.clause_content, PrepositionalOperand)
             and source.construction_span else source.at]
    for field, part in inputs.came_from.items():
        if field == content or field in rates or field in named_options:
            continue
        if action.fixed_input == (field, inputs.given[field]) and part.at is None:
            continue
        info = form.model_fields[field]
        quantity = _covered_quantity_clause(part, info, root, written, ahead, inputs.came_from)
        if quantity is not None:
            spans.append(quantity)
            continue
        tokens = _literal_option_tokens(doc, ahead, written, root, source, part, info)
        if not tokens:
            return None, operation, "An option lacks a closed attachment to the requested content."
        covered.update(tokens)
    labels = {role.label for role in _argument_metadata(form.model_fields[content]) if isinstance(role, ArgumentRole)}
    content_terms = [word for word in doc if source.at[0] <= _back(written, word.idx - ahead) < source.at[1]]
    if labels and content_terms and content_terms[0].i > root.i + 1:
        label = doc[content_terms[0].i - 1]
        if label.dep_ == "conj" and label.head.i in covered and _role_label(label) in labels:
            covered.update(part.i for part in _role_words(label))
            covered.update(word.i for word in label.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
            covered.update(word.i for word in label.head.children if word.dep_ == "cc" and word.i < label.i)
    constraints = [
        (field, info, relation) for field, info in form.model_fields.items() for relation in _argument_metadata(info)
        if isinstance(relation, RelativeQuantity)
    ]
    for word in root.children:
        if word.dep_ != "advmod":
            continue
        relative = [(field, info, rule) for field, info, rule in constraints if rule.modifier == word.lemma_]
        if len(relative) != 1:
            continue
        (field, info, rule), = relative
        value, baseline = given.get(field, rates.get(field)), info.default
        if type(value) not in {int, float} or type(baseline) not in {int, float}:
            return None, operation, f"The modifier needs an explicit {field.replace('_', ' ')}."
        if not (value < baseline if rule.direction == "below" else value > baseline):
            return None, operation, f"The explicit {field.replace('_', ' ')} conflicts with the requested modifier."
        covered.add(word.i)
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           and not any(left <= _back(written, word.idx - ahead) < right for left, right in spans)
           for word in doc if word.idx >= ahead):
        return None, operation, "The request includes words outside the literal delivery contract."
    if (external_options.keys() | named_options.keys()) & rates.keys():
        return None, operation, "More than one expression supplies the same option."
    if any(name in rates and rates[name] != value for name, value in fixed.items()):
        return None, operation, "The request has a conflicting action selector."
    return given | rates | fixed, operation, ""


def _literal_action_manner(
    root: Any, terms: tuple[str, ...], opaque_operands: Sequence[Any] = (),
) -> tuple[Any, ...]:
    """Read a closed modifier of the action or of its opaque quoted operand."""
    matches = []
    for owner in (root, *opaque_operands):
        for word in owner.children:
            if word.dep_ != "advmod":
                continue
            # A separate argument can attach to a manner word. It still
            # has to bind through the action's own adjunct contract below.
            modifiers = [word]
            for modifier in modifiers:
                modifiers.extend(item for item in modifier.children if item.dep_ == "advmod")
            phrase = tuple(sorted(modifiers, key=lambda item: item.i))
            if (tuple(item.lemma_.casefold() for item in phrase) == terms
                    and all(item.dep_ == "advmod" for item in phrase)
                    and tuple(root.doc[phrase[0].i:phrase[-1].i + 1]) == phrase):
                matches.append(phrase)
    return matches[0] if len(matches) == 1 else ()


def _fronted_literal_option(
    form: Any, said: str, written: Sequence[tuple[str, str, int, int]], root: Any, ahead: int,
) -> str:
    """Reparse a fronted declared adjunct without changing its operands."""
    leading = [word for word in root.sent if word.idx >= ahead and word.i < root.i and not word.is_space]
    if len(leading) < 2 or leading[-1].text != "," or any(word.pos_ in {"VERB", "AUX"} for word in leading):
        return ""
    rules = tuple(rule for info in form.model_fields.values() for rule in _argument_metadata(info))
    prepositional = (leading[0].dep_ == "prep" and leading[0].head == root
                     and any(isinstance(rule, PrepositionalOperand) and rule.preposition == leading[0].lemma_
                             for rule in rules))
    manner = any(isinstance(rule, LiteralAction) and rule.predicate == root.lemma_.casefold() and rule.manner
                 and _literal_action_manner(root, rule.manner) == tuple(leading[:-1]) for rule in rules)
    if not prepositional and not manner:
        return ""
    cut = _back(written, leading[-1].idx - ahead)
    start = _back(written, root.idx - ahead)
    if said[cut:start].strip() != ",":
        return ""
    last = list(root.sent)[-1]
    end = _back(written, last.idx - ahead) if last.is_punct else len(said)
    prefix = said[:cut].strip()
    clause = said[start:end].strip()
    if not clause:
        return ""
    if manner:
        clause = clause[0].upper() + clause[1:]
    return f"{clause} {prefix[0].lower()}{prefix[1:]}{said[end:]}"


def _literal_option_tokens(
    doc: Any, ahead: int, written: Sequence[tuple[str, str, int, int]],
    root: Any, content: Held, value: Held, info: Any,
) -> set[int]:
    if value.at is None or content.at is None or value.outside or value.reference or value.antecedent is not None:
        return set()
    metadata = _argument_metadata(info)
    if value.clause_content is ClauseContent.DIRECT_OPERAND and value.clause_at == content.clause_at:
        return {word.i for word in doc if value.at[0] <= _back(written, word.idx - ahead) < value.at[1]}
    if isinstance(value.clause_content, PrepositionalOperand) and value.construction_span is not None:
        if not any(isinstance(rule, PrepositionalOperand) and rule.preposition == value.clause_content.preposition
                   for rule in metadata):
            return set()
        if value.utterance_digest != content.utterance_digest or value.clause_at != content.clause_at:
            return set()
        begin, end = value.construction_span
        terms = {word.i for word in doc if begin <= _back(written, word.idx - ahead) < end}
        labels = {role.label for role in metadata if isinstance(role, ArgumentRole)}
        designations = [
            (edge, noun) for word in (root, *(doc[index] for index in sorted(terms))) for edge in word.children
            if edge.dep_ == "prep" and edge.lemma_ == "as" and edge.i == max(terms, default=-2) + 1
            for noun in edge.children if noun.dep_ == "pobj" and _role_label(noun) in labels
        ]
        if len(designations) == 1:
            (edge, noun), = designations
            named = {edge.i, *(word.i for word in _role_words(noun)),
                     *(word.i for word in noun.children if word.dep_ == "det" and "Def" in word.morph.get("Definite"))}
            if named == {word.i for word in edge.subtree if not word.is_punct}:
                terms.update(named)
        return terms
    labels = {role.label for role in metadata if isinstance(role, ArgumentRole)}
    locators = {role.preposition for role in metadata if isinstance(role, PrepositionalOperand)}
    if value.role_label not in labels:
        return set()

    def at(word: Any) -> int:
        return _back(written, word.idx - ahead)

    if not locators:
        carriers = [word for word in root.children if word.dep_ in {"dobj", "obj"}
                    and word.pos_ == "NOUN" and _role_label(word) == value.role_label]
        if len(carriers) != 1:
            return set()
        noun, = carriers
        anchors = [word for word in noun.children if word.dep_ == "appos" and value.at[0] <= at(word) < value.at[1]]
        if len(anchors) != 1:
            return set()
        anchor, = anchors
        return {noun.i, anchor.i, *(word.i for word in _role_words(noun)),
                *(word.i for head in (noun, anchor) for word in head.children
                  if word.dep_ == "det" and "Art" in word.morph.get("PronType"))}

    for head in root.sent:
        prep = head.head
        if (head.dep_ != "pobj" or prep.dep_ != "prep" or prep.lemma_ not in locators
                or (prep.head != root and not content.at[0] <= at(prep.head) < content.at[1])):
            continue
        address = _nominal_name_address(head)
        if address is None:
            continue
        noun, name = address
        if _role_label(noun) != value.role_label or any(not value.at[0] <= at(word) < value.at[1] for word in name):
            continue
        terms = {prep.i, noun.i, *[word.i for word in name]}
        terms.update(word.i for owner in (noun, head) for word in owner.children
                     if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
        if terms == {word.i for word in prep.subtree if not word.is_punct}:
            return terms

    holders = [
        (noun, noun.head) for noun in doc if noun.dep_ == "pobj" and noun.lemma_.casefold() == value.role_label
        and noun.head.dep_ == "prep" and noun.head.lemma_ in locators
        and (noun.head.head == root or content.at[0] <= at(noun.head.head) < content.at[1])
    ]
    if len(holders) != 1:
        return set()
    (noun, prep), = holders
    parts = {word.i for word in noun.subtree if value.at[0] <= at(word) < value.at[1]}
    if not parts:
        return set()
    decorations = {word.i for word in noun.children if word.dep_ == "det" and "Art" in word.morph.get("PronType")}
    decorations.update(word.i for word in noun.subtree if word.dep_ == "case" and word.head.i in parts)
    covered = {prep.i, noun.i, *parts, *decorations}
    return covered if covered == {word.i for word in prep.subtree if not word.is_punct} else set()

def _operation_carrier(
    form: Any, selector: str, operations: Collection[str], document: Any, said: str,
    *, protocol_operator_offset: int | None = None,
) -> tuple[Any, Any, Any, str] | None:
    """Read the unique affirmative operation named by a capability's role noun."""
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if requested_predicates(document) != {root.i} or the_verbs_asked_of_her(document.text) != [root.lemma_]:
        return None
    carriers = getattr(form, "operation_carriers", frozenset({"do", "make", "perform"}))
    selector_info = form.model_fields[selector]
    roles = {rule.label for rule in _argument_metadata(selector_info) if isinstance(rule, ArgumentRole)}
    # A qualified operation can be the direct object itself. The caller has
    # located the declared protocol and its exact following operator in the
    # original text. The parse must still put that operator under this verb.
    nominal_operator = next((
        word for word in root.children if word.idx == protocol_operator_offset and (
            word.dep_ in {"obj", "dobj"}
            or word.dep_ == "xcomp" and all(child.dep_ in {"prep", "punct"} for child in word.children)
        )
    ), None)
    if root.lemma_ not in carriers and (nominal_operator is None or root.lemma_ not in roles):
        return None
    mention = _operation_mentions(said, selector_info, operations, document=document,
                                  nominal_operator=nominal_operator)
    if mention.conflicted or mention.choice is None:
        return None
    if nominal_operator is not None:
        return root, nominal_operator, nominal_operator, mention.choice
    nouns = [word for word in root.children if word.dep_ in {"obj", "dobj"} and word.lemma_ in roles]
    if len(nouns) != 1:
        return None
    noun, = nouns
    modifiers = [word for word in noun.children if word.dep_ in {"compound", "amod"}
                 and word.text.casefold() == mention.choice.casefold()]
    if len(modifiers) != 1:
        return None
    operator, = modifiers
    return root, noun, operator, mention.choice


def _fronted_nominal_operation(
    form: Any, selector: str, operations: Mapping[str, OptionArguments], said: str, eligible: Collection[str],
) -> Inputs | None:
    """Bind a literal locator before the action while keeping its original span."""
    written = _written_in(said)
    plain, positions = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    reading = _operation_carrier(form, selector, operations, document, said)
    if reading is None:
        return None
    root, noun, operator, operation = reading
    if operation.casefold() not in eligible:
        return None
    candidates = []
    for locator in root.children:
        boundary = locator.right_edge.i + 1
        if (locator.dep_ != "prep" or locator.left_edge.i != root.sent.start or boundary + 1 != root.i
                or document[boundary].text != ","):
            continue
        found = [(word, written[index]) for word in locator.children if word.dep_ == "pobj"
                 and (index := positions.get(word.idx - ahead)) is not None]
        if len(found) != 1:
            continue
        operand, (sort, literal, begin, end) = found[0]
        if any(word not in {locator, operand} and (word.dep_ != "det" or word.head != operand)
               for word in locator.subtree):
            continue
        for field, info in form.model_fields.items():
            metadata = _argument_metadata(info)
            if (ClauseContent.DIRECT_OPERAND not in metadata
                    or not any(isinstance(rule, PrepositionalOperand) and rule.anchor is None
                               and rule.preposition == locator.lemma_ for rule in metadata)):
                continue
            held = Held(literal, sort, "fronted operation operand", "what was said", (begin, end))
            valid, value = _could_be(held, info, _semantic_type(info))
            if valid:
                candidates.append((field, replace(held, value=value), locator))
    if len(candidates) != 1:
        return None
    field, operand, locator = candidates[0]
    if operations[operation].required - {field}:
        return None
    covered = {root.i, noun.i, operator.i, *(word.i for word in locator.subtree)}
    covered.update(word.i for word in noun.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in root.sent):
        return None
    digest = hashlib.sha256(said.encode()).hexdigest()
    span = (_back(written, operator.idx - ahead), _back(written, operator.idx + len(operator.text) - ahead))
    return Inputs({selector: operation, field: operand.value}, {
        selector: Held(operation, "operation", "requested operation", operand.source, span, utterance_digest=digest),
        field: replace(operand, utterance_digest=digest),
    })


def _nominal_operation(
    form: Any, selector: str, operations: Collection[str], said: str,
) -> tuple[int, int, int] | None:
    """Recognize an operation's declared event noun and literal complement."""
    written = _written_in(said)
    plain, begins = _in_plain_words(said, written)
    protocol = getattr(form, "operation_protocol", "")
    protocol_operator_at = None
    if protocol:
        operators = "|".join(re.escape(operation) for operation in operations if operation.isupper())
        if operators:
            expression = rf"(?<!\w){re.escape(protocol)}(?=[^\S\r\n]+(?P<operator>{operators})(?!\w))"
            matches = tuple(re.finditer(expression, plain))
            if len(matches) == 1:
                match, = matches
                protocol_operator_at = match.start("operator")
                # Remove only the namespace for parsing. Preserve all offsets.
                plain = plain[:match.start()] + " " * len(protocol) + plain[match.end():]
    doc, ahead = _read_as_asked(plain)
    if protocol and protocol_operator_at is None:
        # A form's event name can also be a verb that takes its literal
        # operation as the object. Preserve the source spelling and require
        # the alternate parse to put that operator in the declared role.
        head = re.match(r"([A-Za-z]+)[ 	]+([A-Z]+)(?!\w)", plain)
        roles = {rule.label for rule in _argument_metadata(form.model_fields[selector])
                 if isinstance(rule, ArgumentRole)}
        if head is not None and head[1].casefold() in roles and head[2] in operations:
            start, stop = head.span(2)
            phrase = plain[:start].lower() + plain[start:stop].lower() + plain[stop:]
            doc = parse(_ASKED_AS + phrase)
            ahead = len(_ASKED_AS)
            protocol_operator_at = start
    if protocol and protocol_operator_at is None and doc is not None:
        direct = [
            word for sentence in doc.sents for word in sentence.root.children
            if word.dep_ in {"obj", "dobj"} and word.text.isupper() and word.text in operations
        ]
        if len(direct) == 1:
            protocol_operator_at = direct[0].idx - ahead
    reading = _operation_carrier(
        form, selector, operations, doc, said,
        protocol_operator_offset=None if protocol_operator_at is None else protocol_operator_at + ahead,
    )
    if reading is None:
        return None
    root, noun, operator, _ = reading
    if protocol_operator_at is not None and operator.idx - ahead != protocol_operator_at:
        return None
    bindings = [(kind, rule.preposition)
                for info in form.model_fields.values()
                if ClauseContent.DIRECT_OPERAND in _argument_metadata(info)
                and (kind := _semantic_type(info)) is not None
                for rule in _argument_metadata(info) if isinstance(rule, PrepositionalOperand)
                and rule.anchor is None]
    candidates = []
    for prep in (*noun.children, *root.children):
        if prep.dep_ != "prep":
            continue
        for complement in prep.children:
            index = begins.get(complement.idx - ahead)
            if complement.dep_ != "pobj" or index is None:
                continue
            sort, value, begin, _ = written[index]
            if any(prep.lemma_ == relation and _has_the_semantic_type(Held(value, sort, sort, "what was said"), kind)
                   for kind, relation in bindings):
                candidates.append((prep, begin))
    if len(candidates) != 1:
        return None
    prep, begin = candidates[0]
    allowed = {root.i, noun.i, operator.i, prep.i}
    if any(not (word.i in allowed or word.is_space or word.is_punct
                or (word.head.i == root.i and word.dep_ in {"nsubj", "aux", "intj"})
                or (word.head.i == noun.i and word.dep_ == "det" and "Art" in word.morph.get("PronType")))
           for word in doc if word.idx >= ahead and _back(written, word.idx - ahead) < begin):
        return None
    return _back(written, operator.idx - ahead), _back(written, operator.idx + len(operator.text) - ahead), begin


def unresolved_named_endpoint_request(
    form: Any, said: str, *, eligible: Collection[str],
) -> PendingArguments | None:
    """Keep the named operation when its direct endpoint is unspecified."""
    selectors = {rule.selector for info in form.model_fields.values() for rule in _argument_metadata(info)
                 if isinstance(rule, OperationField)}
    endpoints = [(name, info, rule) for name, info in form.model_fields.items() for rule in _argument_metadata(info)
                 if isinstance(rule, UnresolvedEndpoint)]
    if len(selectors) != 1 or not endpoints or _written_in(said):
        return None
    selector, = selectors
    operations = operation_argument_contracts(form, selector)
    document, ahead = _read_as_asked(said)
    if document is not None:
        sentences = tuple(document.sents)
        if len(sentences) > 1 and requested_predicates(document) == {sentences[0].root.i}:
            return unresolved_named_endpoint_request(form, said[:sentences[0].end_char - ahead], eligible=eligible)
    reading = _operation_carrier(form, selector, operations, document, said)
    if reading is None:
        if document is None or len(tuple(document.sents)) != 1:
            return None
        root = next(document.sents).root
        nominals = {atom.label for atom in _argument_metadata(form.model_fields[selector])
                    if isinstance(atom, ArgumentRole)}
        methods = {name.casefold(): name for name in operations if name.casefold() in eligible}
        instrument = _endpoint_instrument(form, root, nominals, methods, {rule.resource for _, _, rule in endpoints})
        if instrument is None:
            return None
        operation = methods[instrument[1]]
        candidates = {name for name, _, _ in endpoints if name in operations[operation].required}
        if len(candidates) != 1:
            return None
        (field,) = candidates
        return PendingArguments(operation.casefold(), {selector: operation}, frozenset({field}),
                                f"Which {field.upper()} should Aura use for the {operation} request?")
    root, noun, operator, operation = reading
    if operation.casefold() not in eligible:
        return None
    candidates = {name for name, _, _ in endpoints if name in operations[operation].required}
    if len(candidates) != 1:
        return None
    field, = candidates
    locators = {rule.preposition for rule in _argument_metadata(form.model_fields[field])
                if isinstance(rule, PrepositionalOperand)}
    covered = {root.i, noun.i, operator.i}
    covered.update(child.i for child in root.children if child.dep_ in {"nsubj", "aux", "intj"})
    covered.update(child.i for child in noun.children if child.dep_ == "det" and "Art" in child.morph.get("PronType"))
    relations = [
        (prep, entity) for prep in (*root.children, *noun.children) if prep.dep_ == "prep" and prep.lemma_ in locators
        for entity in prep.children if entity.dep_ == "pobj" and entity.pos_ in {"NOUN", "PROPN"}
        and all(word.pos_ not in {"VERB", "AUX"} and word.dep_ not in {"conj", "cc", "neg"}
                for word in entity.subtree)
    ]
    if len(relations) > 1:
        return None
    if relations:
        prep, entity = relations[0]
        covered.update((prep.i, *(word.i for word in entity.subtree)))
    purpose = ""
    if not relations and any(isinstance(rule, OperationObservation) and rule.operation == operation
                             for rule in _argument_metadata(form.model_fields[field])):
        # The named operation remains open when its stated purpose describes
        # what to check but gives no address to use.
        purposes = [
            (act, marker, target) for head in (root, noun) for act in head.children
            if act.dep_ in {"acl", "advcl"} and act.tag_ == "VB"
            for marker in act.children if marker.tag_ == "TO" and marker.i + 1 == act.i
            for target in act.children if target.dep_ in {"dobj", "obj"} and target.pos_ in {"NOUN", "PROPN"}
            and all(word == target or (word.dep_ in {"det", "amod", "compound"} and (
                word.pos_ not in {"VERB", "AUX"}
                or (word.dep_ != "det" and word.i < word.head.i and word.tag_ in {"VBG", "VBN"})
            )) for word in target.subtree)
        ]
        if len(purposes) == 1:
            act, marker, target = purposes[0]
            covered.update((act.i, marker.i, *(word.i for word in target.subtree)))
            purpose = said[marker.idx - ahead:target.right_edge.idx + len(target.right_edge.text) - ahead]
    if any(word.i not in covered and not (word.is_space or word.is_punct)
           for word in document if word.idx >= ahead):
        return None
    question = f"Which {field.upper()} should Aura use for the {operation} request?"
    if purpose:
        question = f"{question} The stated purpose was ‘{purpose}’."
    return PendingArguments(operation.casefold(), {selector: operation}, frozenset({field}), question)


def display_restatement(form: Any, said: str, *, read_operation: str) -> str | None:
    """Offer a closed, in-chat reading when the original left print medium open."""
    if not 0 < len(said) <= 4096:
        return None
    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    doc, ahead = _read_as_asked(plain)
    sentences = tuple(doc.sents) if doc is not None else ()
    if len(sentences) != 1:
        return None
    act = sentences[0].root
    if act.lemma_ != "print" or requested_predicates(doc) != {act.i}:
        return None
    begin = _back(written, act.idx - ahead)
    end = _back(written, act.idx + len(act.text) - ahead)
    if not 0 <= begin < end <= len(said):
        return None
    rendered = read_operation.capitalize() if said[begin].isupper() else read_operation
    proposed = said[:begin] + rendered + said[end:]
    binding, _ = bind_exact_operation_request(form, proposed, eligible={read_operation})
    return proposed if binding is not None else None


def what_each_input_is(form: Any, has: Iterable[Held], *, hers: Collection[str] = (), said: str = "",
                       finds_out: bool = False, near: Near | None = None, order: Order | None = None,
                       references: ReferenceFrame | None = None,
                       computations: ArgumentComputations | None = None,
                       operation_effects: OperationEffectEvidence | None = None,
                       action_selector: str | None = None) -> Inputs:
    """What an ability whose form is ``form`` is to be given, of what she ``has``. ``hers`` are the inputs for her own
    words. ``said`` is what was asked, which one of a set can be told from. ``finds_out`` is that all the ability does is
    find things out, so a question can be what it is given. Optional effect evidence
    must already be grounded for these exact words. It can exclude compatible
    forms by proof and carries no authority to dispatch the result.
    A dispatch caller can supply the registered action selector for an operation
    whose fields apply unconditionally.

    Literal observations of earlier requests need a current, scoped reference
    before they can supply an input. Separately observed results retain their
    own source and outside status.
    """
    has = tuple(has)
    if computations is not None and (computations.expressions or computations.arithmetic_spans or computations.mathematical_spans):
        try:
            has = _read_computations(said, has, computations)
        except ValueError as exc:
            fields = getattr(form, "model_fields", None) or {}
            return Inputs(open=dict.fromkeys(fields, str(exc)), assignment_complete=False)
    elif any(item.computation is not None or item.result_group is not None or item.component_index is not None or item.component_spans
             for item in has):
        fields = getattr(form, "model_fields", None) or {}
        return Inputs(open=dict.fromkeys(fields, "the computed argument has no current request custody"),
                      assignment_complete=False)
    if said:
        request_digest = hashlib.sha256(said.encode("utf-8")).hexdigest()
        has = tuple(
            one for one in has
            if one.outside or one.utterance_digest in ("", request_digest)
        )
        effect_reader = getattr(form, "observed_argument_effect", None)
        if operation_effects is None and callable(effect_reader) and (reading := effect_reader(said)) is not None:
            operation_effects, observed_operands = reading
            has += tuple(observed_operands)
    try:
        return _bind_inputs(form, has, hers=hers, said=said, finds_out=finds_out, near=near, order=order,
                            references=references, operation_effects=operation_effects, action_selector=action_selector)
    except ArgumentOptimizationIncompleteError:
        fields = getattr(form, "model_fields", None) or {}
        return Inputs(open=dict.fromkeys(fields, "the competing argument assignments could not be resolved"),
                      assignment_complete=False)


def _bind_inputs(form: Any, has: Iterable[Held], *, hers: Collection[str], said: str, finds_out: bool,
                 near: Near | None, order: Order | None, references: ReferenceFrame | None,
                 operation_effects: OperationEffectEvidence | None, action_selector: str | None) -> Inputs:
    fields = dict(getattr(form, "model_fields", None) or {})
    use_batch = near is None
    near, order = near or _by_her_encoder, order or _either_way(said)
    everything = list(has)
    has = [one for one in everything if finds_out or not one.outside]
    given: dict[str, Any] = {}
    came_from: dict[str, Held] = {}
    why: dict[str, str] = {}
    to_find_out: dict[str, Held] = {}
    unresolved_references: dict[str, Held] = {}
    ambiguous: dict[str, str] = {}

    names = [name for name, info in fields.items() if not _set_of(info.annotation)]
    named_fields = {name: fields[name] for name in names}
    selectors = _operation_selectors(fields)
    if action_selector is not None:
        selectors.add(action_selector)
    enumerated = {name: info for name, info in fields.items() if _set_of(info.annotation) and name not in selectors}
    grouped = [one for one in has if one.result_group is not None]
    if grouped:
        has = [one for one in has if one.result_group is None]
    addressed, address_gaps, reserved = _addressed_arguments(
        said, has, named_fields | enumerated, hers, references, finds_out=finds_out,
    )
    address_groups: dict[str, frozenset[str]] = {}
    linked_operands = dict.fromkeys(
        rule for info in named_fields.values() for rule in _argument_metadata(info)
        if isinstance(rule, PrepositionalOperand)
    )
    for relation in (*ClauseContent, *linked_operands):
        content, gaps, spans = _addressed_clause_content(relation, said, has, named_fields, hers, addressed)
        if content or gaps:
            _merge_addressed_observations(
                addressed, address_gaps, content, address_groups, group=content.keys() | gaps.keys(),
                reason=f"the {relation.value} conflicts with other addressed evidence", unresolved=gaps,
            )
            reserved.extend(spans)
    if finds_out:
        inquiry, inquiry_gaps, inquiry_spans = _addressed_inquiry(said, has, named_fields, hers, references)
        _merge_addressed_observations(
            addressed, address_gaps, inquiry, address_groups, group=inquiry.keys() | inquiry_gaps.keys(),
            reason="the complete question conflicts with other addressed evidence", unresolved=inquiry_gaps,
        )
        reserved.extend(inquiry_spans)
    bound_spans, unspoken_bounds = _addressed_intervals(said, has, named_fields, hers, addressed, address_gaps, address_groups)
    reserved.extend(bound_spans)
    if bound_spans:
        interval_fields = {name: info for name, info in named_fields.items() if name not in hers}
        recovered, gaps, spans = _recover_operand_beside_interval(said, addressed, interval_fields)
        if recovered or gaps:
            group = recovered.keys() | gaps.keys()
            _merge_addressed_observations(
                addressed, address_gaps, recovered, address_groups, group=group,
                reason="the literal beside the interval conflicts with another argument", unresolved=gaps,
            )
            reserved.extend(spans)
    written = _written_sequences(said, has, named_fields)
    if grouped or written:
        try:
            _bind_sequence_components([*grouped, *written], named_fields, addressed, address_gaps, hers,
                                      address_groups, unspoken_bounds)
        except ValueError as exc:
            return Inputs(open=dict.fromkeys(fields, str(exc)), assignment_complete=False)
    if written:
        # Parsing may have attached a trailing annotation to the noun phrase.
        # Keep the same source span up to the annotation; reserve the tuple so
        # neither the prompt nor another numeric field can also consume it.
        for sequence in written:
            begin, end = sequence.at
            for one in list(has):
                if (one.sort != "words" or one.at is None or one.utterance_digest != sequence.utterance_digest
                        or one.source != sequence.source or not one.at[0] < begin < end <= one.at[1]):
                    continue
                start = one.at[0]
                text = said[start:begin].rstrip(" ,:(")
                if text:
                    has.append(replace(one, value=text, at=(start, start + len(text))))
        reserved.extend(written)
    has = _without_addressed_adjunct(said, has, named_fields, addressed)
    stretches = {name for name in names if any(isinstance(rule, HowFarBack) for rule in _argument_metadata(fields[name]))}
    if stretches and (how_far := stretch_named(said)) is not None:
        seconds, at = how_far
        words = Held(said[slice(*at)], "stretch of time", "how far back", "what was said", at,
                     utterance_digest=hashlib.sha256(said.encode("utf-8")).hexdigest())
        given.update(dict.fromkeys(stretches, seconds))
        came_from.update(dict.fromkeys(stretches, words))
        reserved.append(words)
    for name, (value, source) in addressed.items():
        given[name], came_from[name] = value, source
    ambiguous.update(address_gaps)
    why.update(address_gaps)
    names = [name for name in names if name not in addressed and name not in address_gaps and name not in unspoken_bounds
             and name not in stretches
             and not any(entry is ClauseContent.EXCLUSION or (isinstance(entry, ArgumentRole) and entry.requires_address)
                         for entry in _argument_metadata(fields[name]))]
    has = [one for one in has if not one.address_only
           and not any(one.utterance_digest == span.utterance_digest and _share(one, span) for span in reserved)]
    operations = {name: operation_argument_contracts(form, name) for name in sorted(selectors)}
    operation_mentions = {name: _operation_mentions(said, fields[name], contracts) for name, contracts in operations.items()}
    named_operations = {name: mention.choice for name, mention in operation_mentions.items()}
    if operation_effects is not None:
        selector = operation_effects.selector
        digest = hashlib.sha256(said.encode()).hexdigest()
        if selector not in operations or digest != operation_effects.request_digest:
            return Inputs(open=dict.fromkeys(fields, "the effect evidence belongs to another request or operation schema"),
                          assignment_complete=False)
        contracts = operations[selector]
        if operation_effects.forecasts.keys() - contracts.keys():
            return Inputs(open={selector: "an effect forecast names an undeclared operation"}, assignment_complete=False)
        if operation_effects.argument_inputs.keys() - (fields.keys() - selectors):
            return Inputs(open={selector: "an effect forecast refers to an undeclared argument"}, assignment_complete=False)
    excluded_fields = {
        field_name for name, option in named_operations.items() if option is not None
        for field_name in operations[name][option].inactive
    }
    types = {name: _semantic_type(fields[name]) for name in names}
    identity_fields = {
        name for name in names
        if any(isinstance(entry, ArgumentRole) and entry.requires_identity for entry in _argument_metadata(fields[name]))
    }
    quantity_slots = {name for name in names if any(isinstance(entry, QuantityInput)
                      for entry in _argument_metadata(fields[name]))}
    for_what = {name: ". ".join(filter(None, (name.replace("_", " "), str(fields[name].description or "")))) for name in names}
    worth = np.full((len(has), len(names)), _NEVER)
    as_taken: dict[tuple[int, int], Any] = {}
    reference_sources: dict[tuple[int, int], Held] = {}
    deferred: set[tuple[int, int]] = set()
    unbound = object()
    incompatible_quantities: list[tuple[Held, str]] = []
    incompatible_computations: list[tuple[Held, str]] = []
    incompatible_operation_fields: frozenset[str] = frozenset()
    observations = {kind: references.resolve(kind, finds_out=finds_out)
                    for kind in set(types.values()) if kind is not None} if references else {}
    # One thing quoted, and one input for her own words: what it could be is settled by both being the only ones of
    # their sort, so the part only has to bear it out. Where there are two of either, the part has to say which.
    quoted = [one for one in has if one.sort == "quoted words"]
    only_quoted = len(quoted) == 1 and len([name for name in names if name in hers]) == 1
    compatible_rows: list[dict[str, Any]] = []
    for row, one in enumerate(has):
        could: dict[str, Any] = {}
        for column, name in enumerate(names):
            kind = types[name]
            if one.asks and (not finds_out or kind is not None or name in quantity_slots) and name not in hers:
                if isinstance(one.value, str) and one.value.strip():
                    could[name] = one.value
                    deferred.add((row, column))
            elif one.reference and kind is not None and name not in hers:
                observation = observations.get(kind)
                if observation is None:
                    could[name] = unbound
                    continue
                resolved = replace(one, reference=False, value=observation.value,
                                   antecedent=observation, outside=observation.outside)
                compatible, value = _could_be(resolved, fields[name], kind)
                if compatible:
                    reference_sources[row, column] = resolved
                    could[name] = value
                else:
                    could[name] = unbound
            elif name not in identity_fields:
                compatible, value = _could_be(one, fields[name], kind)
                if compatible:
                    could[name] = value
                elif one.measure is not None and name in quantity_slots:
                    incompatible_quantities.append((one, name))
                elif one.computation is not None:
                    annotation = fields[name].annotation
                    containers = {get_origin(candidate) or candidate
                                  for candidate in {annotation, *get_args(annotation)}}
                    expected = {tuple, list} if one.sort == "integer sequence" else {int, float}
                    if containers & expected:
                        incompatible_computations.append((one, name))
        # What is for her own words is somebody's only where they say it in so many words.
        compatible_rows.append({
            name: value for name, value in could.items() if name not in hers or one.sort == "quoted words"
        })

    batch_fits: dict[str, dict[str, float]] = {}
    if use_batch:
        from core.cognition.what_fits import how_parts_fit

        columns = {name for could in compatible_rows for name in could}
        batch_fits = how_parts_fit(
            (one.part for one, could in zip(has, compatible_rows, strict=True) if could),
            {name: purpose for name, purpose in for_what.items() if name in columns},
        )
    indices = {name: index for index, name in enumerate(names)}
    for row, (one, could) in enumerate(zip(has, compatible_rows, strict=True)):
        if not could:
            continue
        fits = batch_fits.get(one.part, {}) if use_batch else near(one.part, {name: for_what[name] for name in could})
        for name, value in could.items():
            column = indices[name]
            as_taken[row, column] = value
            if name in fits and math.isfinite(fits[name]):
                worth[row, column] = fits[name] - (FITS_HER_WORDS if name in hers and only_quoted else FITS)
                if worth[row, column] > 0 and one.sort == "words" and types[name] is None:
                    worth[row, column] += _A_WORD * len(str(one.value).split())

    if len(has) and len(names):
        active = [int(row) for row in np.flatnonzero(np.any(worth > 0, axis=1))]
        apart = [(one, other) for position, one in enumerate(active) for other in active[position + 1:]
                 if _share(has[one], has[other])]
        remaining = _ASSIGNMENT_BUDGET_S
        required_rows = frozenset()
        excluded_pairs: set[_ExcludedPair] = set()

        def solve(
            matrix: np.ndarray, *, require_one_of: Collection[tuple[int, int]] = (),
            pin_rows: frozenset[int] | None = None,
        ) -> _Assignment:
            # Charge this budget only for constraint solving. Semantic role
            # observations may be awaited between two solver calls.
            nonlocal remaining
            began = time.monotonic()
            result = _placed(matrix, apart, deadline=began + remaining, require_one_of=require_one_of,
                             excluded_pairs=excluded_pairs,
                             require_rows=required_rows if pin_rows is None else pin_rows)
            remaining -= time.monotonic() - began
            if remaining < 0:
                raise ArgumentOptimizationIncompleteError("argument_assignment_budget_exhausted")
            return result

        _the_right_way_round(worth, apart, has, [for_what[name] for name in names], order, as_taken.keys(), solve, excluded_pairs)
        if excluded_fields:
            worth, required_rows, incompatible_operation_fields = _with_operation_constraints(
                worth, names, excluded_fields, solve,
            )
        best, placed = solve(worth)
        exclusive: dict[_Edge, set[_Edge]] = {}
        for first, second in excluded_pairs:
            exclusive.setdefault(first, set()).add(second)
            exclusive.setdefault(second, set()).add(first)
        placed_obligations: set[int] = set()
        for row, column in placed.items():
            name = names[column]
            selected = has[row]
            value = as_taken[row, column]
            same = [
                other for other, one in enumerate(has)
                if (other, column) in as_taken and one.asks == selected.asks and one.outside == selected.outside
                and (not selected.reference or other == row)
                and one.reference == selected.reference
                and (
                    _same_value(value, as_taken[other, column])
                    or (types[name] is None and type(value) is str and _extends_text_span(said, selected, one))
                )
            ]
            if best - _otherwise(worth, apart, row, column, same, solve, exclusive) < AHEAD:
                why[name] = ambiguous[name] = "what she has could be put there in more than one way"
            elif value is unbound:
                why[name] = "the reference has no unique observed referent in this conversation"
                unresolved_references[name] = selected
            elif (row, column) in deferred:
                why[name], to_find_out[name] = "the answer to a question, which has to be found out first", selected
                placed_obligations.add(row)
            else:
                given[name] = value
                came_from[name] = reference_sources.get((row, column), selected)
                if selected.reference:
                    placed_obligations.add(row)

        # A tied assignment also keeps the argument open when the user
        # expressed a reference or asked for a value to be found.
        for row, one in enumerate(has):
            if row in placed_obligations or not (one.reference or one.asks):
                continue
            for column in np.flatnonzero(worth[row] > 0):
                column = int(column)
                if not (one.reference or (row, column) in deferred):
                    continue
                if best - _placed_with(worth, row, column, solve) >= AHEAD:
                    continue
                name = names[column]
                if one.reference:
                    unresolved_references.setdefault(name, one)
                    why.setdefault(name, "where the reference belongs is unresolved")
                else:
                    to_find_out.setdefault(name, one)
                    why.setdefault(name, "which argument the question would answer is unresolved")
                given.pop(name, None)
                came_from.pop(name, None)

    for one, name in incompatible_quantities:
        if name not in given and name not in why and near(one.part, {name: for_what[name]}).get(name, -np.inf) > FITS:
            why[name] = ambiguous[name] = "the observed quantity does not fit the input's unit or limits"

    for one, name in incompatible_computations:
        if name not in given and name not in why and near(one.part, {name: for_what[name]}).get(name, -np.inf) > FITS:
            why[name] = ambiguous[name] = "the computed value does not fit the input's type or limits"

    for name, info in enumerated.items():
        if name in given or name in ambiguous or any(
            isinstance(rule, ArgumentRole) and rule.requires_address for rule in _argument_metadata(info)
        ):
            continue
        chosen, may_default = _one_of(said, info, near)
        if chosen is not None:
            given[name] = chosen
            came_from[name] = Held(chosen, "one of a set", said, "what was said")
        elif not may_default and not info.is_required():
            why[name] = ambiguous[name] = "what was asked leaves this choice open and does not permit its default"

    requested = given.keys() | ambiguous.keys() | to_find_out.keys() | unresolved_references.keys() | incompatible_operation_fields
    operation_gaps: dict[str, str] = {}
    required_arguments: set[str] = set()
    for name, contracts in operations.items():
        info = fields[name]
        served = {option for option, contract in contracts.items() if contract.accepts_supplied(requested)}
        declared_effect = operation_effects is not None and operation_effects.selector == name
        mention = operation_mentions[name]
        chosen = mention.choice if mention.choice in served else None
        may_default = not mention.conflicted and mention.choice is None and not info.is_required()
        if declared_effect:
            eligible = (option for option, contract in contracts.items()
                        if (mention.choice is None or mention.choice == option) and contract.accepts_supplied(requested))
            unresolved_effect_inputs = operation_effects.argument_inputs.keys() & (requested - given.keys())
            if mention.conflicted or not said.strip():
                operation_gaps[name] = "the request does not settle how the named operations are being used"
                continue
            chosen = None if unresolved_effect_inputs else operation_effects.unique_option(eligible, bound_arguments=given)
            may_default = False
            if chosen is None:
                operation_gaps[name] = "the independently requested effects do not establish a unique compatible operation"
                continue
        if chosen is not None:
            given[name] = chosen
            came_from[name] = Held(
                chosen, "checked operation effect" if declared_effect else "one of a set", said,
                operation_effects.source if declared_effect else "what was said",
                utterance_digest=operation_effects.request_digest if declared_effect else "",
            )
        default_name = info.default if may_default and not info.is_required() else None
        effective = contracts.get(chosen if chosen is not None else default_name)
        if effective is not None and effective.accepts_supplied(requested):
            required_arguments.update(effective.required)
        elif chosen is None:
            if mention.conflicted:
                operation_gaps[name] = "the named operation is conflicting or outside the requested action"
            elif mention.choice is not None:
                operation_gaps[name] = f"the supplied arguments do not fit {mention.choice}"
            elif not served:
                operation_gaps[name] = "the supplied arguments fit no declared operation"
            else:
                operation_gaps[name] = "the operands fit " + ", ".join(sorted(served)) + ", and the requested effect is still open"

    for one in everything if len(has) < len(everything) else ():
        for name in names if one.outside else ():
            if name not in given and name not in why and name not in hers and _could_be(one, fields[name], types[name])[0] \
                    and near(one.part, {name: for_what[name]}).get(name, -np.inf) > FITS:
                why[name] = "only something from outside says it, and that never says what is done"

    still_open = {name: why.get(name, "the argument needs a current scoped identity" if name in identity_fields
                               else "nothing she was told or has found is it")
                  for name, info in fields.items() if info.is_required() and name not in given and name not in hers}
    for name in fields:
        if name in required_arguments and name not in given and name not in hers:
            still_open[name] = why.get(name, "the selected operation requires this input")
    still_open.update(ambiguous)
    still_open.update(operation_gaps)
    still_open.update((name, why[name]) for name in unresolved_references)
    still_open.update((name, why[name]) for name in to_find_out)
    return Inputs(given, came_from, tuple(name for name in fields if name in hers and name not in given), still_open,
                  to_find_out, unresolved_references)


def _with_operation_constraints(
    worth: np.ndarray, names: Sequence[str], excluded: set[str], solve: Callable[..., _Assignment],
) -> tuple[np.ndarray, frozenset[int], frozenset[str]]:
    """Apply the named operation if its valid assignments can retain the expressed values."""
    inactive = [column for column, name in enumerate(names) if name in excluded]
    if not np.any(worth[:, inactive] > 0):
        return worth, frozenset(), frozenset()

    _, unconstrained = solve(worth)
    displaced = frozenset(row for row, column in unconstrained.items() if column in inactive)
    constrained = worth.copy()
    constrained[:, inactive] = _NEVER
    if not displaced:
        return constrained, displaced, frozenset()

    required = frozenset(unconstrained)
    score, _ = solve(constrained, pin_rows=required)
    if not math.isfinite(score):
        return worth, frozenset(), frozenset(names[unconstrained[row]] for row in displaced)
    return constrained, required, frozenset()


def _share(one: Held, other: Held) -> bool:
    """Whether two things are in some of the same words."""
    same_reading = not (one.utterance_digest and other.utterance_digest
                        and one.utterance_digest != other.utterance_digest)
    return (same_reading and one.source == other.source and one.at is not None and other.at is not None
            and one.at[0] < other.at[1] and other.at[0] < one.at[1])


def _what_each_does(info: Any, options: Sequence[Any]) -> dict[str, str]:
    """Each of a set by its name, and what it does where the form says so (``enumDescriptions``, in the order of the set):
    "delete. Removes a file or folder." That is how an input is read too, by its name and what it is for."""
    extra = info.json_schema_extra if isinstance(getattr(info, "json_schema_extra", None), Mapping) else {}
    does = extra.get("enumDescriptions")
    does = list(does) if isinstance(does, Sequence) and not isinstance(does, str) and len(does) == len(options) else []
    names = [str(getattr(one, "value", one)) for one in options]
    return {name.casefold().replace("_", " "): ". ".join(filter(None, (name.replace("_", " "), str(does[at]) if does else "")))
            for at, name in enumerate(names)}


#: What joins a word to the one it says more of within the words that name one thing: "a", "red" and "kite" in "a red kite".
_IN_ONE_PHRASE = frozenset({"det", "amod", "compound", "nummod", "poss", "quantmod"})


def _denied_in(act: str) -> tuple[str, list[str]]:
    """An act without what it says is not to be had, and each of those: "put it in the box, not a copy" is "put it in the
    box", and "a copy" is denied. What is denied is the thing named right after "not", by its place, since the parser
    hangs "not" on the thing before as often as on the one after."""
    doc = parse(act)
    if doc is None:
        return act, []
    left_out: set[int] = set()
    denied: list[str] = []
    for word in doc:
        if word.dep_ != "neg" or word.head.pos_ in ("VERB", "AUX") or word.i + 1 >= len(doc):
            continue
        top = doc[word.i + 1]
        # Up to the word it says more of, and no further: in "a picture, not a photo", "a photo" and not the picture.
        while top.dep_ in _IN_ONE_PHRASE and top.head.i > top.i:
            top = top.head
        if top.pos_ not in ("NOUN", "PROPN", "NUM") or top.i <= word.i:
            continue
        thing = [one for one in top.subtree if word.i < one.i <= top.i]
        denied.append(" ".join(one.text for one in thing))
        left_out |= {word.i, *(one.i for one in thing)}
    if not denied:
        return act, []
    return "".join(one.text_with_ws for one in doc if one.i not in left_out).strip(" ,;"), denied


def _clearly_nearest(what: str, does: Mapping[str, str], near: Near) -> str | None:
    fits = sorted(near(what, does).items(), key=lambda one: -one[1])
    if not fits or fits[0][1] < FITS or (len(fits) > 1 and fits[0][1] - fits[1][1] < AHEAD):
        return None
    return fits[0][0]


def _operation_grammar(plain: str, operations: Iterable[Any]) -> str:
    """Keep an observed command, or read its declared operator in sentence case."""
    first = re.match(r"[A-Z]+(?=\s|$)", plain)
    if first is not None and first[0] in operations and the_verbs_asked_of_her(plain) == []:
        # The parser can read acronym typography as a proper name. Changing
        # only its case preserves the operator and every argument offset.
        return first[0].capitalize() + plain[first.end():]
    if not any(match[0] in operations for match in re.finditer(r"\b[A-Z]+\b", plain)):
        return plain
    document = parse(plain)
    sentences = tuple(document.sents) if document is not None else ()
    if len(sentences) == 1:
        root = sentences[0].root
        if (root.pos_ not in {"VERB", "AUX"} and root.text.isupper() and root.text in operations
                and all(word.is_space or word.is_punct or word.dep_ == "intj" and word.head == root
                        for word in document[:root.i])):
            return plain[:root.idx] + root.text.lower() + plain[root.idx + len(root.text):]
    return plain


@dataclass(frozen=True, slots=True)
class _OperationMention:
    choice: str | None = None
    conflicted: bool = False
    has_name: bool = False


def _operation_mentions(
    said: str, info: Any, options: Collection[str], *, document: Any = None, nominal_operator: Any = None,
) -> _OperationMention:
    """Read an operation named as a requested predicate or a declared object modifier."""
    names = {one.casefold().replace("_", " "): one for one in options}
    plain = _in_plain_words(said, _written_in(said))[0]
    doc = document
    if doc is None:
        doc, _ = _read_as_asked(_operation_grammar(plain, options))
    if doc is None:
        return _OperationMention(conflicted=bool(plain.strip()), has_name=bool(plain.strip()))
    predicates = requested_predicates(doc)
    roles = {rule.label for rule in _argument_metadata(info) if isinstance(rule, ArgumentRole)}
    named = {index: doc[index].lemma_.casefold() for index in predicates if doc[index].lemma_.casefold() in names}
    named.update({
        modifier.i: modifier.text.casefold()
        for index in predicates
        for operand in doc[index].children
        if operand.dep_ in ("obj", "dobj") and operand.lemma_.casefold() in roles
        for modifier in operand.children
        if modifier.dep_ in ("compound", "amod") and modifier.text.casefold() in names
    })
    if nominal_operator is not None and nominal_operator.text.casefold() in names:
        named[nominal_operator.i] = nominal_operator.text.casefold()
    mentions = {token.i for token in doc if token.text.casefold() in names or token.lemma_.casefold() in names}
    choices = set(named.values())
    if not predicates or mentions - named.keys() or len(choices) > 1:
        return _OperationMention(conflicted=True, has_name=bool(mentions))
    if choices:
        selected, = choices
        return _OperationMention(names[selected], has_name=True)
    return _OperationMention()


def _one_of(
    said: str, info: Any, near: Near, served: Collection[str] | None = None,
) -> tuple[Any | None, bool]:
    """Which of a set what was asked says: the one that is an act asked of her, by its grammar, else the one her encoder
    finds clearly nearest what each act asked of her does. Where nothing is asked, a question put to her is read in its
    place: "is there a file at /tmp/lock?". None where none says, where they say different ones, or where more than one is
    named.

    Only what is asked of her is looked at. "Don't delete it" says "delete", and her encoder finds it as near that as
    "delete it" is, so neither is ever given what is not asked. What an act says is not to be had is taken out of it
    before it is read, and anything it is clearly nearest is not given: in "put it there, not a copy", "a copy". One
    written in an act, other than as what is done, is named too: "send a DELETE request". Where the form has one it
    does unless told otherwise, only one that is named is given.

    Return the named or supported option and whether the request permits a schema default."""
    options = _set_of(info.annotation)
    written = {str(getattr(one, "value", one)).casefold().replace("_", " "): one for one in options}
    does = _what_each_does(info, options)
    plain = _in_plain_words(said, _written_in(said))[0]
    verbs, acts = the_verbs_asked_of_her(plain), the_acts_asked_of_her(plain)
    named = set(verbs or ()) & set(written)
    if acts is None:
        return None, False
    requested = acts or the_questions_put_to_her(plain)
    if not requested and plain.strip():
        return None, False
    read = [_denied_in(act) for act in requested or ()]
    # Read explicit names before filtering out incompatible options. An incompatible
    # named operation cannot silently turn into the schema default.
    if not named:
        named = {name for act, _denied in read for name in written
                 if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", act.casefold().replace("_", " "))}
    if served is not None:
        # One that is named and that nothing given is for is not given, and nor is another in its place.
        written = {name: one for name, one in written.items() if name in served}
        does = {name: what for name, what in does.items() if name in served}
        if named - set(written):
            return None, False
    if len(named) == 1:
        return written[named.pop()], False
    if named:
        return None, False
    # What a form does where nothing says otherwise is what it is given, and an act being like another of the set does
    # not say otherwise. An act asked in other words than any of their names is left to be asked about: read by how near
    # it is to what each does, it was the right one in 2 of 3 held out (1 December 2026), and a wrong one is run. A
    # question asks her only to find something out, and was read rightly in 2 of 2.
    if not info.is_required() or acts:
        denied_default = any(
            str(info.default).casefold().replace("_", " ") == _clearly_nearest(thing, does, near)
            for _act, denied in read for thing in denied
        )
        return None, not denied_default
    chosen: set[str] = set()
    for act, denied in read:
        ruled_out = {one for one in (_clearly_nearest(thing, does, near) for thing in denied) if one is not None}
        nearest = _clearly_nearest(act, {name: what for name, what in does.items() if name not in ruled_out}, near)
        if nearest is not None:
            chosen.add(nearest)
    return (written[chosen.pop()] if len(chosen) == 1 else None), False
