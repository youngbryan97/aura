"""Resolve one directive from a registered goal and the questions for its fields.

Both sides lower to a verb, its object and addressed arguments. No registry
name is a language alias. The literal reader owns the original spans and
the form owns every type. This module can propose a reading only.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

from core.cognition.described_operation import _OPERAND_GROUP, _OPERAND_LINK, _intent
from core.cognition.explicit_role_addresses import directed_document, noun_phrase_role
from core.cognition.reading_a_request import Part, Read, _Way, _ways
from core.cognition.units_asked_about import _counts, nominal_role
from core.cognition.values_in_words import exact_in
from core.cognition.what_each_input_is import Held, _role_words, held_in
from core.cognition.who_is_spoken_of import sentences_by_their_marks
from core.language.action_authority import action_source
from core.language.english_grammar import held as grammar_ready
from core.language.english_grammar import parse
from core.learning.paired_roles import unique_correspondence
from core.runtime.what_is_wanted import one_of_few

_Intent = tuple[str, str]


@dataclass(frozen=True)
class Address:
    role: str
    literal: Held


@lru_cache(maxsize=512)
def _goal(sentence: str) -> _Intent | None:
    """Invert a complete infinitival or passive complement of Wanted."""
    doc = parse(sentence)
    if not doc or len(tuple(doc.sents)) != 1:
        return None
    root = next(doc.sents).root
    verbs = [v for v in root.children if v.dep_ in ("xcomp", "ccomp") and v.pos_ == "VERB"]
    if len(verbs) != 1 or root.i != 1:
        return None
    verb, = verbs
    if verb.tag_ == "VB":
        if verb.i == 3 and doc[2].tag_ == "TO" and doc[2].head == verb:
            return _intent(doc[verb.i:].text)
        return None
    if verb.tag_ != "VBN" or verb.i != len(doc) - 2:
        return None
    subjects = [v for v in verb.children if v.dep_ in ("nsubj", "nsubjpass") and v.pos_ == "NOUN"]
    if len(subjects) != 1:
        return None
    noun, = subjects
    terms = _role_words(noun)
    covered = {word.i for word in terms}
    covered.update(w.i for w in noun.children if w.dep_ == "det" and "Art" in w.morph.get("PronType"))
    if covered != set(range(2, verb.i)) or any(w.dep_ not in ("amod", "compound") for w in terms[:-1]):
        return None
    return verb.lemma_.casefold(), " ".join(word.lemma_.casefold() for word in terms)


def _address(text: str, start: int, end: int, value: Held) -> Address | None:
    """One nominal containing exactly one source value, before or after its head."""
    left, right = value.at
    prefix, suffix = text[start:left].strip(), text[right:end].strip()
    if prefix and suffix:
        return None
    if not prefix and not suffix:
        return None
    if prefix and value.sort == "number":
        prefix = prefix.rstrip(":=").strip()
    role = noun_phrase_role(prefix or suffix)
    if not role or value.role_label and value.role_label != role and value.measure is None:
        return None
    return Address(role, value)


def _addresses(text: str, start: int, values: Sequence[Held]) -> tuple[Address, ...] | None:
    """Close each constituent at the sole coordination between adjacent values."""
    result = []
    for i, value in enumerate(values):
        if i + 1 == len(values):
            end = len(text.rstrip(" \r\n\t.?!"))
            after = end
        else:
            joins = list(_OPERAND_LINK.finditer(text, value.at[1], values[i+1].at[0]))
            if len(joins) != 1:
                return None
            end, after = joins[0].span()
        if not start <= value.at[0] < value.at[1] <= end:
            return None
        address = _address(text, start, end, value)
        if not address:
            return None
        result.append(address)
        start = after
    return tuple(result)


def _direct(text: str, values: Sequence[Held]) -> tuple[_Intent, tuple[Address, ...]] | None:
    if directed_document(text) is None:
        return None
    interpretations = []
    owners = set()
    for edge in _OPERAND_GROUP.finditer(text, 0, values[0].at[0]):
        if (intent := _intent(text[:edge.start()])) is not None:
            owners.add(intent)
            if addresses := _addresses(text, edge.end(), values):
                interpretations.append((intent, addresses))
    # A direct quantity can share its head with the object of the verb.
    if len(values) == 1 and values[0].sort == "number" and values[0].measure is None:
        left, right = values[0].at
        if (intent := _intent(text[:left] + text[right:])) is not None:
            if values[0].role_label == intent[1]:
                interpretations.append((intent, (Address(intent[1], values[0]),)))
    if len(interpretations) == 1:
        return interpretations[0]
    # A recognized directive with a contested complement (including
    # alternative values) cannot be completed by choosing a salient span.
    return (owners.pop(), ()) if len(owners) == 1 else None


def _definition(text: str, start: int, stop: int, literal: Held) -> Address | None:
    """A named input can be given separately in either direction of an equality."""
    left, right = literal.at
    before, after = text[start:left].strip(), text[right:stop].strip().removesuffix(".").strip()
    if bool(before) == bool(after):
        return None
    if before.endswith(("=", ":")):
        role = noun_phrase_role(before[:-1].casefold())
    else:
        # A current, unconditional identity with no unaccounted modifiers.
        doc = parse(before + " 1." if before else "1 " + after + ".")
        if not doc or len(tuple(doc.sents)) != 1:
            return None
        verb = next(doc.sents).root
        if (verb.lemma_ != "be" or "Pres" not in verb.morph.get("Tense")
                or verb.i != (len(doc) - 3 if before else 1)):
            return None
        role = noun_phrase_role(doc[:verb.i].text if before else doc[verb.i+1:-1].text)
    return Address(role, literal) if role else None


def _request(text: str, values: tuple[Held, ...]) -> tuple[_Intent, tuple[Address, ...]] | None:
    # Preserve offsets and keep punctuation inside a literal out of the
    # sentence grammar. Only the original Held can supply an argument.
    masked = list(text)
    for value in values:
        left, right = value.at
        masked[left:right] = "1" * (right-left)
    doc = parse("".join(masked))
    if doc is None:
        return None
    spans = [(s.start_char, s.end_char) for s in sentences_by_their_marks(doc)]
    if len(spans) == 1:
        return _direct(text, values)
    if not 2 <= len(spans) <= 13:
        return None
    addresses = []
    intents = []
    complete = True
    previous = 0
    for start, stop in spans:
        if text[previous:start].strip():
            return None
        previous = stop
        contained = [v for v in values if start <= v.at[0] < v.at[1] <= stop]
        sentence = text[start:stop].strip()
        if not contained and (intent := _intent(sentence)):
            intents.append(intent)
        elif len(contained) == 1 and (binding := _definition(text, start, stop, contained[0])):
            addresses.append(binding)
        else:
            complete = False
    if len(intents) != 1:
        return None
    if not complete or len(addresses) != len(values) or text[previous:].strip():
        return intents[0], ()
    return intents[0], tuple(addresses)


@lru_cache(maxsize=512)
def _question_role(question: str, intent: _Intent) -> str:
    """Close a field over its whole question, including its predicate.

    A noun can occur in several questions with opposing predicates. A
    direct count must be the object of the declared act, or unqualified.
    """
    if role := nominal_role(question):
        return role
    doc = parse(question)
    if not doc or doc[-1].text != "?" or len(tuple(doc.sents)) != 1:
        return ""
    if doc[0].tag_ == "WDT":
        return noun_phrase_role(doc[1:-1].text)
    counts = _counts(doc)
    if len(counts) != 1 or counts[0].i != 1 or doc[0].head != counts[0]:
        return ""
    head = counts[0].head
    terms = _role_words(head, unit_at=1)
    if tuple(terms) != tuple(doc[2:head.i+1]) or any(t.dep_ not in ("compound", "amod") for t in terms[:-1]):
        return ""
    role = " ".join(t.lemma_.casefold() for t in terms)
    if head.i == len(doc)-2:
        return role
    act = head.head
    if (head.dep_ != "nsubjpass" or act.dep_ != "ROOT" or act.tag_ != "VBN"
            or (act.lemma_.casefold(), role) != intent or act.i != len(doc)-2):
        return ""
    return role if all(t.head == act and t.dep_ in ("aux", "auxpass")
                       for t in doc[head.i+1:act.i]) else ""


def _bind(way: _Way, intent: _Intent, addresses: tuple[Address, ...]) -> Read | None:
    if not addresses or way.selector or one_of_few(way.form) or not 1 <= len(way.wanted.takes) <= 12:
        return None
    roles = {}
    for name in way.wanted.takes:
        question = way.asked_for[name]
        label = _question_role(question, intent)
        if not label:
            return None
        roles[name] = label
    choices = {str(i): {k for k, label in roles.items() if label == item.role}
               for i, item in enumerate(addresses)}
    fields = set().union(*choices.values())
    placement = unique_correspondence(fields, choices)
    if placement is None:
        return None
    given = {}
    for i, name in placement.items():
        if (value := way.as_the_input(name, addresses[int(i)].literal)) is not None:
            given[name] = value
    unresolved = tuple(k for k in way.wanted.takes if k not in given and (k in fields or k in way.wanted.needs))
    return Read(way.tool, way.selector, way.action, given, unresolved, 0.0)


def declared_parts(text: str, forms: Mapping[str, type], eligible: Callable[[str], bool]) -> tuple[Part, ...] | None:
    """None leaves the route open. An owned but contested act must abstain."""
    from core.language.how_a_reply_is_to_be_written import is_writing_no_tool_was_told_of

    if not forms or len(text) > 1200 or not grammar_ready() or not action_source(text).allows(0, len(text)):
        return None
    values = exact_in(text, held_in(text))
    if not 1 <= len(values) <= 12 or any(
        v.at is None or v.outside or v.reference or v.sort not in ("number", "quoted words") for v in values
    ):
        return None
    if any(v.measure is not None for v in values):
        from core.cognition.declared_scales import declared_scales

        if (scaled := declared_scales(text, forms, eligible)) is not None:
            return scaled
    if (request := _request(text, values)) is None:
        return None
    intent, addresses = request
    ways = [way for way in _ways(forms) if _goal(way.wanted.sentence) == intent]
    if not any(eligible(way.tool) for way in ways):
        return None
    reading = _bind(ways[0], intent, addresses) if len(ways) == 1 else None
    if reading and is_writing_no_tool_was_told_of(text, [ways[0].asked_for[k] for k in reading.open]):
        reading = None
    return (Part((0, len(text)), reading),)
