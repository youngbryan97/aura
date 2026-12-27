"""Read explicit temporal relations without assuming that sentences are chronological."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from core.cognition.strict_comparisons import (
    StrictComparison, StrictComparisonProblem, checked_order_count, position_certificate, prove_comparison_order,
)
from core.language.action_authority import action_source
from core.language.english_grammar import parse
from core.language.fronted_object_question import fronted_object_question
from core.reasoning.partial_order import InconsistentOrder, order_position, total_order

_SENTENCE = re.compile(r"[^.?!;\n]+[.?!]?")
_CONNECTIVE = re.compile(r"\b(before|after|then)\b", re.I)
_SEQUENCE = re.compile(r"(?:(?:which event|what) (?:came|happened|occurred)) (first|last)\?", re.I)
_BETWEEN = re.compile(r"which (?:came|happened|occurred) (first|last), (.+?) or (.+)\?", re.I)
_COUNT = re.compile(r"how many (?:valid |possible )?(?:orders|orderings|sequences) (?:are there|are possible|could there be)\?", re.I)
_LABEL = re.compile(r"[^\W\d_][\w'-]*(?: [^\W\d_][\w'-]*){0,7}")
_HAPPENED = re.compile(r"\s+(?:happened|occurred|took place)$", re.I)
_UNSETTLED = re.compile(
    r"\b(?:not|never|didn't|isn't|wasn't|can't|might|may|can|could|should|would|will|must|"
    r"allegedly|probably|perhaps|if|unless|until|or|whether|maybe|sometimes|"
    r"before|after|then|said|thought|believed|planned|expected|claimed|remembered|"
    r"only|neither|yet|already|again|twice|thrice|a second time)\b", re.I,
)
_EMBEDDED = frozenset({"advcl", "ccomp", "xcomp", "relcl", "acl", "conj", "parataxis", "neg"})


@dataclass(frozen=True, slots=True)
class EventOrder:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str
    resolved: bool = True
    certificate: dict[str, Any] | None = None


def _named_event(phrase: str) -> tuple[str, str] | None:
    """Check the nominal in a complete assertion, preserving its original words."""
    document = parse(f"{phrase} occurred.")
    if document is None or len(sentences := tuple(document.sents)) != 1:
        return None
    root = sentences[0].root
    subjects = [word for word in root.children if word.dep_ == "nsubj"]
    if root.idx != len(phrase) + 1 or root.lemma_ != "occur" or len(subjects) != 1:
        return None
    subject, = subjects
    if subject.pos_ not in {"NOUN", "PROPN"} and subject.tag_ != "VBG":
        return None
    words = tuple(subject.subtree)
    if (" ".join(word.text for word in words) != phrase
            or any(word != subject and word.dep_ not in {"det", "amod", "compound", "nummod"} for word in words)):
        return None
    return phrase.casefold().removeprefix("the "), phrase


def _event(text: str, *, assertion: bool = False) -> tuple[str, str] | None:
    spoken = " ".join(text.strip(" ,").split())
    if len(spoken) > 120 or not _LABEL.fullmatch(spoken) or _UNSETTLED.search(spoken):
        return None
    bare = _HAPPENED.sub("", spoken)
    if bare != spoken:
        return _named_event(bare)
    doc = parse(bare)
    if doc is None or len(sentences := tuple(doc.sents)) != 1:
        return None
    root = sentences[0].root
    words = [token for token in doc if not token.is_space and not token.is_punct]
    if any(token.dep_ in _EMBEDDED or token.pos_ == "PRON" for token in words):
        return None
    if root.pos_ == "VERB" and any(token.dep_ in {"nsubj", "nsubjpass"} for token in root.children):
        if any(token != root and token.pos_ in {"VERB", "AUX"} for token in words):
            return None
        key = " ".join((root.lemma_ if token == root else token.text).casefold() for token in words)
        return key.removeprefix("the "), bare
    return _named_event(bare) if not assertion else None


def _read_pair(statement: str) -> tuple[tuple[str, str], tuple[str, str]] | None:
    matches = list(_CONNECTIVE.finditer(statement))
    if len(matches) != 1:
        return None
    mark, = matches
    relation = mark[0].casefold()
    if mark.start() == 0:
        if relation == "then" or statement.count(",") != 1:
            return None
        earlier_clause, later_clause = statement[mark.end():].split(",")
        if relation == "before":
            earlier_clause, later_clause = later_clause, earlier_clause
    else:
        earlier_clause, later_clause = statement[:mark.start()], statement[mark.end():]
        if relation == "after":
            earlier_clause, later_clause = later_clause, earlier_clause
    earlier, later = _event(earlier_clause), _event(later_clause)
    return (earlier, later) if earlier and later else None


def _try_before(graph: dict[str, set[str]], first: str, second: str) -> dict[str, list[str]]:
    trial = {**graph, second: graph[second] | {first}}
    try:
        return {"order": list(total_order(trial))}
    except InconsistentOrder as error:
        return {"cycle": list(error.cycle)}


def _asked_rank(text: str) -> tuple[str, str] | None:
    frame = fronted_object_question(text)
    if (frame is None or frame.aspect or frame.verb not in {"take", "occupy", "have"}
            or frame.modal not in {"can", "could", "must"} or frame.object_lemmas not in {("position",), ("rank",)}):
        return None
    event = _event(frame.subject)
    return (event[0], frame.modal) if event else None


def asked_of_event_order(text: str) -> EventOrder | None:
    """Keep both orders when a question is underdetermined by the stated events."""
    if not 0 < len(text) <= 4096 or text.count("?") != 1 or not action_source(text).allows(0, len(text)):
        return None
    clauses = [part for part in _SENTENCE.finditer(text) if part[0].strip()]
    if not 2 <= len(clauses) <= 21:
        return None
    questions = [part for part in clauses if part[0].strip().endswith("?")]
    if len(questions) != 1:
        return None
    question, = questions
    clauses.remove(question)
    asked = question[0].strip()
    global_order = _SEQUENCE.fullmatch(asked)
    relative = _BETWEEN.fullmatch(asked)
    counted = _COUNT.fullmatch(asked)
    ranked = _asked_rank(asked) if not (global_order or relative or counted) else None
    if not (global_order or relative or ranked or counted):
        return None

    names, graph, comparisons, premises = {}, {}, [], []
    for clause in clauses:
        statement = clause[0].strip().rstrip(".")
        pair = _read_pair(statement)
        if pair is None:
            # An asserted event with no stated time is part of the scene.
            # The order of the sentences gives it no precedence.
            occurrence = _event(statement, assertion=True)
            if occurrence is None or occurrence[0] in names:
                return None
            key, name = occurrence
            names[key] = name
            graph.setdefault(key, set())
            premises.append({"event": key, "span": list(clause.span())})
            continue
        (first, name), (second, other_name) = pair
        names.setdefault(first, name)
        names.setdefault(second, other_name)
        graph.setdefault(first, set())
        graph.setdefault(second, set()).add(first)
        comparisons.append(StrictComparison(lesser=first, greater=second))
        premises.append({"before": first, "after": second, "span": list(clause.span())})

    span = question.start() + len(question[0]) - len(question[0].lstrip()), question.end()
    if counted:
        answer, how, evidence = checked_order_count(graph)
        return EventOrder(((span, answer),), how, evidence["status"] == "proved", {**evidence, "premises": premises})
    if ranked:
        item, modal = ranked
        if item not in graph:
            return None
        try:
            bounds = order_position(graph, item)
        except InconsistentOrder as error:
            return EventOrder(((span, "The stated order is inconsistent."),), "The stated precedences form a cycle.",
                              False, {"cycle": list(error.cycle), "premises": premises})
        how = "I checked the earliest and latest orders against every stated precedence."
        name = names[item]
        name = name[:1].upper() + name[1:]
        fixed = bounds.first == bounds.last
        if fixed:
            answer = f"{name} must occupy position {bounds.first}."
        elif modal == "must":
            answer = f"No single position is required. {name} can occupy positions {bounds.first} through {bounds.last}."
        else:
            answer = f"{name} can occupy any position from {bounds.first} through {bounds.last}."
        return EventOrder(((span, answer),), how, True, {**position_certificate(bounds), "premises": premises})

    endpoints = None
    if relative:
        left, right = _event(relative[2]), _event(relative[3])
        if not left or not right or left[0] == right[0] or not {left[0], right[0]} <= names.keys():
            return None
        endpoints = left[0], right[0]
    if not comparisons:
        return None
    direction = (global_order or relative)[1].casefold()
    constrained = {endpoint for edge in comparisons for endpoint in (edge.lesser, edge.greater)}
    proof = prove_comparison_order(StrictComparisonProblem(
        dimension="time", comparisons=comparisons, find="minimum" if direction == "first" else "maximum",
    ))
    resolved = False
    certificate: dict[str, Any] = {"premises": premises}
    if "cycle" in proof:
        answer, how = "The stated order is inconsistent.", "The stated precedences form a cycle."
        certificate["cycle"] = proof["cycle"] if direction == "first" else proof["cycle"][::-1]
    elif endpoints:
        first, second = endpoints
        trials = [{"before": a, "after": b, **_try_before(graph, a, b)} for a, b in ((first, second), (second, first))]
        certificate["trials"] = trials
        ways = [(trial["before"], trial["after"]) for trial in trials if "order" in trial]
        if len(ways) == 1:
            answer = names[ways[0][direction == "last"]]
            how = "The reverse order conflicts with the stated precedences."
            resolved = True
        elif len(ways) == 2:
            answer, how = "Either event could come first.", "Both orders satisfy all the stated precedences."
        else:
            return None
    elif proof["status"] == "proved" and names.keys() <= constrained:
        answer = names[proof["answer"]]
        how = "The stated precedences connect this event to all the others in the requested direction."
        resolved = True
        certificate.update(position_certificate(order_position(graph, proof["answer"])))
    else:
        answer = f"The stated order does not determine which event happened {direction}."
        how = "Several listed events can occupy that position."
        blocked = ({prior for requirements in graph.values() for prior in requirements}
                   if direction == "last" else {item for item, requirements in graph.items() if requirements})
        certificate["possible"] = sorted(names.keys() - blocked)
    return EventOrder(((span, answer),), how, resolved, certificate)
