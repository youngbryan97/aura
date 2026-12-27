"""Join explicitly stated relationships, preserving the names in the source."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from core.language.english_grammar import parse, plural
from core.language.who_did_what import doings_in, said_by_itself
from core.reasoning.relational_query import Atom, Fact, QueryLimit, Variable, query, verifies_witness

_QUOTE = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
_CLAUSE = re.compile(r"[^.!?]+[.!?]?")
_INTERSECTION = re.compile(r"(?:what|which ([a-z-]+)) did (.+)\?", re.I)
_COORDINATED = re.compile(r",\s*(?:and\s+)?|\s+and\s+", re.I)
_JOIN = re.compile(r"who ([a-z-]+) the ([a-z-]+) that (.+)\?", re.I)
_MEMBERSHIP = re.compile(r'(?:"([^"\n]+)"|“([^”\n]+)”)\s+is\s+an?\s+([a-z-]+)\.', re.I)
_SPEECH = re.compile(r"\b(?:not|never|might|could|should|would|possibly|probably|if|unless|or)\b", re.I)
_NAME_WORDS = frozenset({"PROPN", "NOUN", "ADJ", "DET", "NUM"})
_NON_UNIQUE = frozenset({"a", "an", "any", "all", "each", "every", "no", "some"})
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")


@dataclass(frozen=True, slots=True)
class Entity:
    key: str
    shown: str


@dataclass(frozen=True, slots=True)
class Relationship:
    subject: Entity
    predicate: str
    object: Entity


@dataclass(frozen=True, slots=True)
class ReferenceReading:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str
    source_support: tuple[tuple[str, tuple[tuple[int, int], ...]], ...]


def _entity(span: Any, quoted: dict[str, str]) -> Entity | None:
    words = list(span)
    if not words or len(words) > 8:
        return None
    display = " ".join(word.text for word in words)
    if display.casefold() in quoted:
        value = quoted[display.casefold()]
        return Entity(" ".join(value.casefold().split()), value)
    if any(word.pos_ not in _NAME_WORDS or word.lower_ in _NON_UNIQUE for word in words):
        return None
    return Entity(display.casefold().removeprefix("the "), display)


def _marked_names(sentence: str) -> tuple[str, dict[str, str]] | None:
    quoted = {}
    visible = _QUOTE.sub("", sentence).casefold()

    def preserve(match: re.Match[str]) -> str:
        name = f"the {_ORDINALS[len(quoted)]} record"
        quoted[name] = match[1] or match[2]
        return name

    if len(_QUOTE.findall(sentence)) > len(_ORDINALS) or any(
        f"the {ordinal} record" in visible for ordinal in _ORDINALS
    ):
        return None
    return _QUOTE.sub(preserve, sentence), quoted


def _relations(sentence: str) -> tuple[Relationship, ...]:
    if (names := _marked_names(sentence)) is None:
        return ()
    marked, quoted = names
    if _SPEECH.search(marked):
        return ()
    doc = parse(marked)
    if doc is None or len(parts := tuple(doc.sents)) != 1:
        return ()
    root = parts[0].root
    if root.pos_ != "VERB":
        return ()
    dependents = list(root.children)
    name = root.lemma_.casefold()
    handled = {root.i}
    clause_verbs = {root, *(word for word in root.conjuncts if word.pos_ == "VERB")}
    declared = [event for event in doings_in(doc) if event.act in clause_verbs and said_by_itself(event)]
    if declared:
        if len(declared) != len(clause_verbs) or {event.act for event in declared} != clause_verbs:
            return ()
        output = []
        for event in declared:
            handled.add(event.act.i)
            handled.update(word.i for word in event.act.children if
                           (word.dep_ == "agent" and word.lower_ == "by")
                           or (word.dep_ == "auxpass" and word.lemma_ == "be")
                           or (word.dep_ == "aux" and word.lemma_ == "do")
                           or (word.dep_ == "cc" and word.lower_ == "and"))
            spans = [doc[word.left_edge.i:word.right_edge.i + 1] for word in (event.by, event.to)]
            handled.update(word.i for span in spans for word in span)
            left, right = (_entity(span, quoted) for span in spans)
            if left is None or right is None:
                return ()
            output.append(Relationship(left, event.act.lemma_.casefold(), right))
        return tuple(output) if _covers(doc, handled) else ()

    subjects = [word for word in dependents if word.dep_ == "nsubj"]
    prepositions = [word for word in dependents if word.dep_ == "prep"]
    if len(subjects) != 1 or len(prepositions) != 1:
        return ()
    subject, = subjects
    prep, = prepositions
    objects = [word for word in prep.children if word.dep_ == "pobj"]
    if len(objects) != 1:
        return ()
    obj, = objects
    name += f" {prep.lower_}"
    handled.add(prep.i)
    handled.update(word.i for word in dependents if word.dep_ == "aux" and word.lemma_ == "do")

    spans = [doc[word.left_edge.i:word.right_edge.i + 1] for word in (subject, obj)]
    covered = handled | {word.i for span in spans for word in span}
    left, right = (_entity(span, quoted) for span in spans)
    return (Relationship(left, name, right),) if left and right and _covers(doc, covered) else ()


def _covers(document: Any, tokens: set[int]) -> bool:
    return all(word.i in tokens or word.is_punct or word.is_space for word in document)


def statement_spans(text: str) -> tuple[tuple[int, int], ...] | None:
    """Split a complete passage, ignoring punctuation in quoted names."""
    if not 0 < len(text) <= 4096:
        return None
    masked = _QUOTE.sub(lambda match: "x" * len(match[0]), text)
    clauses = [part.span() for part in _CLAUSE.finditer(masked) if part[0].strip()]
    if not clauses or len(clauses) > 33:
        return None
    # Every non-space character belongs to a parsed clause. Standalone
    # punctuation and unmatched quotes cannot fill a gap in the inventory.
    ends = [0, *(last for _, last in clauses)]
    starts = [*(first for first, _ in clauses), len(text)]
    if any(text[a:b].strip() for a, b in zip(ends, starts, strict=True)):
        return None
    return tuple(clauses)


def read_stated_relation_inventory(text: str) -> tuple[Fact, ...] | None:
    """Compile a complete passage of grounded assertions and keep each source span."""
    clauses = statement_spans(text)
    if not clauses or "?" in _QUOTE.sub("", text):
        return None
    facts = []
    for a, b in clauses:
        statement = text[a:b].strip()
        if any(mark in _QUOTE.sub("", statement) for mark in ('"', "“", "”")):
            return None
        stated = _relations(statement)
        if not stated:
            return None
        facts.extend(Fact(fact.predicate, (fact.subject.key, fact.object.key), (a, b)) for fact in stated)
    return tuple(facts)


def _relation(sentence: str) -> Relationship | None:
    facts = _relations(sentence)
    return facts[0] if len(facts) == 1 else None


_PROJECTION_PRONOUN = "CatalogTarget"


def _projection(words: str) -> Relationship | None:
    # Parse one candidate verb frame with a named object in the missing slot.
    # The same relation compiler binds its subject, verb and preposition.
    if _PROJECTION_PRONOUN.casefold() in words.casefold():
        return None
    terms = words.split()
    readings = set()
    for tails in (1, 2):
        if len(terms) <= tails:
            continue
        verb = terms[-tails]
        if not re.fullmatch(r"[a-z-]+", verb, re.I):
            continue
        probe = parse(f"They {verb} the object.")
        if probe is None or len(sentences := tuple(probe.sents)) != 1:
            continue
        root = sentences[0].root
        if root.pos_ != "VERB" or root.text != verb:
            continue
        phrase = " ".join([*terms[:-tails], "did", root.lemma_, *terms[len(terms) - tails + 1:]])
        result = _relation(f'{phrase} "{_PROJECTION_PRONOUN}".')
        if result and result.object.key == _PROJECTION_PRONOUN.casefold():
            readings.add(result)
    return readings.pop() if len(readings) == 1 else None


def _kind(word: str | None) -> str:
    return "" if word is None or word.casefold() in {"title", "titles", "item", "items"} else word.casefold()


def _kind_witness(declarations: dict[str, tuple[int, int]], requested: str) -> tuple[int, int] | None:
    matches = [span for name, span in declarations.items() if name == requested or plural(name) == requested]
    return matches[0] if len(matches) == 1 else None


def _patient_query(text: str, patient: Variable) -> tuple[tuple[Atom, ...], str] | None:
    """Bind a shared questioned patient from grammatical roles in a passive clause."""
    document = parse(text)
    if document is None or len(sentences := tuple(document.sents)) != 1:
        return None
    root = sentences[0].root
    questioned = [token for token in root.children if token.dep_ == "nsubjpass"]
    if root.pos_ != "VERB" or len(questioned) != 1:
        return None
    slot, = questioned
    wanted = tuple(slot.subtree)
    if len(wanted) == 1 and slot.lower_ == "what":
        kind = ""
    elif len(wanted) == 2 and wanted[0].lower_ == "which" and slot.pos_ == "NOUN":
        kind = _kind(slot.lower_)
    else:
        return None
    required = {word.i for word in wanted}
    constraints = []
    for verb in (root, *root.conjuncts):
        if verb.pos_ != "VERB" or verb.tag_ != "VBN":
            return None
        agents = [word for word in verb.children if word.dep_ == "agent" and word.lower_ == "by"]
        if len(agents) != 1:
            return None
        agent, = agents
        names = [word for word in agent.children if word.dep_ == "pobj"]
        if len(names) != 1:
            return None
        phrase = tuple(names[0].subtree)
        if (name := _entity(phrase, {})) is None:
            return None
        required.update((verb.i, agent.i, *(word.i for word in phrase)))
        required.update(word.i for word in verb.children if
                        (word.dep_ == "auxpass" and word.lemma_ == "be")
                        or (word.dep_ == "cc" and word.lower_ == "and"))
        constraints.append(Atom(verb.lemma_.casefold(), (name.key, patient)))
    if any(word.i not in required and not word.is_punct and not word.is_space for word in document):
        return None
    return tuple(constraints), kind


def _answer_exclusion(clause: str) -> Entity | None:
    """Bind an answer-set exclusion without treating an in-world act as a filter."""
    from core.language.what_she_is_asked_to_do import directed_predicates

    if (names := _marked_names(clause)) is None:
        return None
    marked, quoted = names
    document = parse(marked)
    if document is None or len(sentences := tuple(document.sents)) != 1:
        return None
    root = sentences[0].root
    covered = {root.i}
    scope = frozenset()
    if root.lemma_ == "except" and root.pos_ in {"ADP", "SCONJ"}:
        objects = [word for word in root.children if word.dep_ == "pobj"]
    elif root.lemma_ in {"exclude", "omit"} and directed_predicates(document) == {root.i}:
        objects = [word for word in root.children if word.dep_ == "dobj"]
        if len(objects) != 1:
            return None
        links = [word for head in (root, objects[0]) for word in head.children
                 if word.dep_ == "prep" and word.lemma_ == "from"]
        if len(links) > 1:
            return None
        if links:
            (link,) = links
            destination = tuple(link.subtree)
            arguments = [word for word in link.children if word.dep_ == "pobj"]
            if (len(arguments) != 1 or arguments[0].lemma_ not in {"answer", "result"}
                    or any(word not in (link, arguments[0])
                           and (word.head != arguments[0] or word.dep_ != "det" or word.lower_ != "the")
                           for word in destination)):
                return None
            scope = frozenset(word.i for word in destination)
        elif root.lemma_ == "omit":
            return None
        covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    else:
        return None
    if len(objects) != 1:
        return None
    phrase = tuple(word for word in objects[0].subtree if word.i not in scope)
    return _entity(phrase, quoted) if _covers(document, covered | scope | {word.i for word in phrase}) else None


def asked_from_stated_relations(text: str) -> ReferenceReading | None:
    """Answer a join across two relationships only where each fact is bound."""
    if not 0 < len(text) <= 4096:
        return None
    masked = _QUOTE.sub(lambda match: "x" * len(match[0]), text)
    if masked.count("?") != 1:
        return None
    clauses = [part.span() for part in _CLAUSE.finditer(masked) if part[0].strip()]
    if not 2 <= len(clauses) <= 33:
        return None
    questions = [place for place in clauses if masked[place[1] - 1:place[1]] == "?"]
    if len(questions) != 1:
        return None
    (start, stop), = questions
    question = text[start:stop].strip()
    if question.partition(" ")[0].casefold() not in {"what", "which", "who"}:
        return None
    intersection = _INTERSECTION.fullmatch(question)
    chain = _JOIN.fullmatch(question)
    entity = Variable("entity")
    passive = _patient_query(question, entity) if not intersection and not chain else None
    if not (intersection or chain or passive):
        return None
    facts = []
    displays = {}
    classified = {}
    exclusions = {}
    for a, b in clauses:
        if (a, b) == (start, stop):
            continue
        clause = text[a:b].strip()
        if a >= stop and (excluded := _answer_exclusion(clause)) is not None:
            exclusions.setdefault(excluded.key, (a, b))
            continue
        if present := _MEMBERSHIP.fullmatch(clause):
            label = " ".join((present[1] or present[2]).casefold().split())
            classified.setdefault(label, {})[_kind(present[3])] = (a, b)
            continue
        stated = _relations(clause)
        if not stated:
            return None
        for fact in stated:
            facts.append(Fact(fact.predicate, (fact.subject.key, fact.object.key), (a, b)))
            for participant in (fact.subject, fact.object):
                displays.setdefault(participant.key, participant.shown)

    if passive:
        atoms, requested_kind = passive
        answer_variable = entity
    elif intersection:
        requested_kind = _kind(intersection[1])
        # Coordination is a conjunction over one answer variable, even
        # when the clauses use unrelated verb frames.
        visible = _QUOTE.sub(lambda match: "x" * len(match[0]), intersection[2])
        points = [(0, 0), *(break_.span() for break_ in _COORDINATED.finditer(visible)), (len(visible), len(visible))]
        readings = [_projection(intersection[2][left[1]:right[0]].strip()) for left, right in zip(points, points[1:])]
        if not 1 <= len(readings) <= 12 or any(item is None for item in readings) or len(set(readings)) != len(readings):
            return None
        atoms = tuple(Atom(read.predicate, (read.subject.key, entity)) for read in readings if read)
        answer_variable = entity
    else:
        assert chain is not None
        subject = _projection(chain[3])
        sought = _projection(f"Pat {chain[1]}")
        if not subject or not sought:
            return None
        requested_kind = _kind(chain[2])
        answer_variable = Variable("participant")
        atoms = (
            Atom(subject.predicate, (subject.subject.key, entity)),
            Atom(sought.predicate, (answer_variable, entity)),
        )
    outputs = (answer_variable, entity) if answer_variable != entity else (entity,)
    if not exclusions.keys() <= displays.keys() or len(exclusions) > 8:
        return None
    distinct = tuple((answer_variable, excluded) for excluded in exclusions)
    try:
        bindings = query(facts, atoms, outputs, distinct=distinct)
    except QueryLimit:
        return None
    witnesses = {}
    for witness in bindings:
        answer, label = witness.values[0], witness.values[-1]
        kind_witness = None
        if requested_kind:
            kind_witness = _kind_witness(classified.get(label, {}), requested_kind)
            if kind_witness is None:
                return None
        if not verifies_witness(witness, facts, atoms, outputs, distinct=distinct):
            return None
        spans = [fact.source for fact in witness.facts]
        if kind_witness is not None:
            spans.append(kind_witness)
        spans.extend(exclusions.values())
        support = tuple(dict.fromkeys(spans))
        witnesses.setdefault(answer, support)

    evidence = tuple((displays[key], witnesses[key]) for key in sorted(witnesses))
    answer = ", ".join(name for name, _ in evidence) if evidence else "No match in the stated relationships."
    return ReferenceReading((((start, stop), answer),), "I checked the stated relationships together.", evidence)
