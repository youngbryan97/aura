"""Read action clauses and registered capability inputs without granting their effects."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from core.cognition.what_each_input_is import (
    _back,
    _in_plain_words,
    _read_as_asked,
    _written_in,
    requested_predicates,
)
from core.conversation.argument_sources import ArgumentSource
from core.language.what_she_is_asked_to_do import denied_predicates, directed_predicates, the_verbs_asked_of_her
from core.runtime.argument_types import OperationObservation
from core.runtime.pending_arguments import PendingArguments


@dataclass(frozen=True, slots=True)
class OperationClauses:
    parts: tuple[str, ...]
    denied: bool = False
    prerequisites: tuple[tuple[int, ...], ...] = ()
    normalized: bool = False

    def dependencies(self, index: int) -> tuple[int, ...]:
        return self.prerequisites[index] if self.prerequisites else ()


def admits_direct_operation_fallback(said: str) -> bool:
    """Keep undirected speech and unresolved exclusions out of legacy plans."""
    if _has_leading_qualification(said):
        return False
    plain, _ = _in_plain_words(said, _written_in(said))
    document, _ = _read_as_asked(plain)
    if document is None:
        return False
    directed = directed_predicates(document)
    return bool(directed) and not denied_predicates(document) and not _qualification_markers(document, directed)


def operation_clauses(said: str, *, allow_single: bool = False) -> OperationClauses | None:
    """Recover independently bound directives and explicit ordering."""
    return _operation_clauses(said, recover_order=True, allow_single=allow_single)


def _operation_clauses(said: str, *, recover_order: bool, allow_single: bool = False) -> OperationClauses | None:
    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None:
        return None
    sentences = tuple(document.sents)
    if not sentences:
        return None
    requested = requested_predicates(document)
    denied = denied_predicates(document)
    if len(sentences) > 1:
        if denied:
            return None
        starts = [0, *(_back(written, sentence.start_char - ahead) for sentence in sentences[1:])]
        parts: list[str] = []
        prerequisites: list[tuple[int, ...]] = []
        normalized = False
        previous_start = 0
        for index, (sentence, start, stop) in enumerate(zip(sentences, starts, [*starts[1:], len(said)], strict=True)):
            first = sentence[0]
            current_start = len(parts)
            prior = ()
            if (index and first.lower_ == "then" and first.dep_ == "advmod" and first.head == sentence.root
                    and first.i + 1 == sentence.root.i):
                start = _back(written, sentence.root.idx - ahead)
                prior = tuple(range(previous_start, current_start))
            part = said[start:stop].strip()
            if not part:
                return None
            if sentence.root.i not in requested:
                # Repetition can retag the leading imperative as a nominal
                # root or as a modifier of the following noun. Require an
                # independently complete reading of the original sentence.
                if (first.pos_ not in {"NOUN", "PROPN"}
                        or sentence.root.pos_ not in {"NOUN", "PROPN"}
                        or first != sentence.root and (
                            first.head != sentence.root or first.dep_ not in {"compound", "nmod"}
                        )
                        or not any(s.root.i in requested and s.root.lower_ == first.lower_ for s in sentences[:index])
                        or requested.intersection(range(sentence.start, sentence.end))):
                    return None
                clauses = _operation_clauses(part, recover_order=False, allow_single=True)
                if clauses is None or clauses.denied or clauses.parts != (part,):
                    return None
            elif (requested.intersection(range(sentence.start, sentence.end)) == {sentence.root.i}
                    and not _has_leading_qualification(part) and not _qualification_markers(sentence, requested)):
                clauses = OperationClauses((part,))
            else:
                clauses = _operation_clauses(part, recover_order=recover_order)
                if clauses is None or clauses.denied:
                    return None
            prerequisites.extend(
                prior + tuple(current_start + dependency for dependency in clauses.dependencies(member))
                for member in range(len(clauses.parts))
            )
            parts.extend(clauses.parts)
            normalized = normalized or clauses.normalized
            previous_start = current_start
        return OperationClauses(tuple(parts), prerequisites=tuple(prerequisites), normalized=normalized)

    sentence, = sentences
    root = sentence.root
    if not requested and denied == {root.i}:
        if any(word.head != root or word.dep_ not in {"aux", "auxpass", "nsubj", "neg", "intj"}
               for word in document[sentence.start:root.i] if word.idx >= ahead and not word.is_punct):
            return None
        if any(word.dep_ == "neg" and word.i >= root.i for word in root.children):
            return None
        return OperationClauses((said[_back(written, root.idx - ahead):],), denied=True)
    leading = _has_leading_qualification(said)
    qualifications = _qualification_markers(sentence, requested | {root.i} if leading else requested)
    if qualifications or leading:
        if not recover_order or denied or len(qualifications) != 1:
            return None
        marker, = qualifications
        if marker.lower_ not in {"after", "once"}:
            return None
        if marker.i != sentence.start and requested != {root.i}:
            return None
        return _read_prerequisite_clause(said, document, written, ahead, marker)
    if recover_order and not denied and root.i in requested:
        ordered = _read_explicit_sequence(said, document, written, ahead)
        if ordered is not None:
            return ordered
    if allow_single and requested == {root.i} and not denied:
        return OperationClauses((said.strip(),))
    if len(requested) < 2 or denied or root.i not in requested:
        return None
    acts = [document[position] for position in sorted(requested)]
    if acts[0] != root or any(act.dep_ != "conj" or act.head.i not in requested for act in acts[1:]):
        return None
    boundaries = []
    prerequisites: list[tuple[int, ...]] = [()]
    stage_start = 0
    terminal_conjunction = False
    for previous, act in zip(acts, acts[1:], strict=False):
        between = document[previous.i + 1:act.i]
        joints = [word for word in between
                  if word.dep_ == "cc" and word.head.i in requested]
        terminal_conjunction = bool(joints)
        prior = ()
        if not joints and between and between[-1].is_punct and between[-1].text == ",":
            # A serial comma separates two already proved conjuncts. The
            # terminal conjunction below still has to establish the series.
            joint = between[-1]
        elif len(joints) == 1 and joints[0].lemma_ == "and" and joints[0].i + 1 == act.i:
            joint, = joints
        elif (len(joints) == 1 and joints[0].lemma_ == "and" and joints[0].i + 2 == act.i
              and between[-1].lemma_ == "then" and between[-1].head == act and between[-1].dep_ == "advmod"):
            joint, = joints
            next_stage = len(prerequisites)
            prior = tuple(range(stage_start, next_stage))
            stage_start = next_stage
        else:
            return None
        prerequisites.append(prior)
        boundaries.append((_back(written, joint.idx - ahead), _back(written, act.idx - ahead)))
    if not terminal_conjunction:
        return None
    starts = [0, *(begin for _, begin in boundaries)]
    stops = [*(end for end, _ in boundaries), len(said)]
    parts = tuple(said[start:stop].strip().rstrip(",").rstrip() for start, stop in zip(starts, stops, strict=True))
    return OperationClauses(parts, prerequisites=tuple(prerequisites))


_QUALIFICATION_WORDS = frozenset({"after", "before", "if", "once", "unless", "until", "when"})
_QUALIFICATION_WORD = re.compile(r"\b(?:" + "|".join(sorted(_QUALIFICATION_WORDS)) + r")\b", re.IGNORECASE)
_LEADING_QUALIFICATION = re.compile(r"\s*(?:(?:after|before|if|unless|until|when)\b|once\s+you\b)", re.IGNORECASE)


def _has_leading_qualification(said: str) -> bool:
    return _LEADING_QUALIFICATION.match(said) is not None


def _qualification_markers(words: Iterable[Any], predicates: Collection[int]) -> tuple[Any, ...]:
    """Find timing and conditions attached to a requested action."""
    from core.language.questions_in_full import hangs_as_a_question

    def asks_for_a_time(word: Any) -> bool:
        clause = word.head
        return word.lower_ == "when" and hangs_as_a_question(clause) and any(
            one.dep_ in {"dobj", "obj", "dative"} and "1" in one.morph.get("Person") for one in clause.head.children
        )

    return tuple(word for word in words if word.lower_ in _QUALIFICATION_WORDS and (
        (word.dep_ == "prep" and word.head.i in predicates)
        or ((word.dep_ == "mark" or (word.lower_ == "when" and word.dep_ == "advmod"))
            and word.head.dep_ == "advcl" and word.head.head.i in predicates and not asks_for_a_time(word))
    ))


def has_operation_prerequisite(said: str) -> bool:
    """Withhold immediate dispatch while an attached condition is unresolved."""
    if not _QUALIFICATION_WORD.search(said):
        return False
    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None:
        return False
    leading = _has_leading_qualification(said)
    if directed := directed_predicates(document):
        return leading or bool(_qualification_markers(document, directed))
    if not leading:
        return False
    # A leading clause can make an imperative with an ambiguous verb form
    # read as past tense. Recheck the main clause after its observed comma.
    root = document[:].root
    separators = [word for word in root.children if word.text == "," and word.i < root.i]
    if not separators or not _qualification_markers(document, {root.i}):
        return False
    comma = _back(written, separators[-1].idx - ahead)
    main, _ = _in_plain_words(said[comma + 1:], _written_in(said[comma + 1:]))
    tail, _ = _read_as_asked(main)
    return tail is not None and bool(directed_predicates(tail))


def _read_prerequisite_clause(
    said: str, document: Any, written: list[tuple[str, str, int, int]], ahead: int, lead: Any,
) -> OperationClauses | None:
    """Bind a temporal clause only when its actor is the addressee."""
    main = document[:].root
    leading = lead.i == 0
    if lead.dep_ == "mark" and lead.head.head == main:
        verb = lead.head
        subjects = [word for word in verb.children if word.dep_ == "nsubj"]
        if len(subjects) != 1 or subjects[0].lower_ != "you" or subjects[0].i != lead.i + 1:
            return None
        prefix = document[subjects[0].i + 1:verb.i]
        if any(word.dep_ != "aux" or word.lemma_ != "have" or word.head != verb for word in prefix):
            return None
    elif lead.dep_ == "prep" and lead.head == main and lead.i + 1 < len(document):
        verb = document[lead.i + 1]
        if verb.head != lead or verb.dep_ != "pcomp" or verb.tag_ != "VBG":
            return None
    else:
        return None
    if verb.pos_ != "VERB" or (verb.i < main.i) != leading:
        return None

    after_verb = _back(written, verb.idx + len(verb.text) - ahead)
    if leading:
        separators = [word for word in document[verb.i + 1:main.i] if word.text == ","]
        if not separators:
            return None
        separator = separators[-1]
        split = _back(written, separator.idx - ahead)
        if not 0 < after_verb < split < len(said) or said[split] != ",":
            return None
        qualifications = document[verb.i + 1:separator.i]
        prior_text, main_text = said[after_verb:split], said[split + 1:]
    else:
        split = _back(written, lead.idx - ahead)
        if not 0 < split < after_verb < len(said):
            return None
        qualifications = document[verb.i + 1:]
        prior_text, main_text = said[after_verb:], said[:split].rstrip().rstrip(",")
    if any(word.dep_ in {"neg", "cc", "conj", "advcl"} for word in qualifications):
        return None
    producer = _operation_clauses(f"{verb.lemma_}{prior_text}".strip(), recover_order=False, allow_single=True)
    consumer = _operation_clauses(main_text.strip(), recover_order=True, allow_single=True)
    if producer is None or producer.denied or len(producer.parts) != 1 or consumer is None or consumer.denied:
        return None
    return OperationClauses(
        (*producer.parts, *consumer.parts),
        prerequisites=((), *((0, *(index + 1 for index in consumer.dependencies(member)))
                             for member in range(len(consumer.parts)))),
        normalized=True,
    )


def _read_explicit_sequence(
    said: str, document: Any, written: list[tuple[str, str, int, int]], ahead: int,
) -> OperationClauses | None:
    """Reparse full directive clauses around an unquoted comma and temporal connective."""
    from core.language.typography import quotation_spans

    boundaries = []
    quotations = quotation_spans(said, include_unclosed=True)
    for prior, marker, following in zip(document, document[1:], document[2:]):
        if prior.text != "," or marker.lower_ != "then" or marker.dep_ != "advmod" or following.pos_ != "VERB":
            continue
        if prior.i and document[prior.i - 1].lemma_ == "and":
            continue
        left, middle, right = (_back(written, token.idx - ahead) for token in (prior, marker, following))
        if left < 0 or any(start <= middle < stop for start, stop in quotations):
            continue
        boundaries.append((left, right))
    if not boundaries or len(boundaries) > 7:
        return None
    parts: list[str] = []
    prerequisites: list[tuple[int, ...]] = []
    previous_start = 0
    for start, stop in zip([0, *(right for _, right in boundaries)], [*(left for left, _ in boundaries), len(said)], strict=True):
        part = said[start:stop].strip()
        if clauses := _operation_clauses(part, recover_order=False):
            if clauses.denied:
                return None
        else:
            literals = _written_in(part)
            plain, _ = _in_plain_words(part, literals)
            syntax, _ = _read_as_asked(plain)
            if syntax is None or len(sentences := tuple(syntax.sents)) != 1:
                return None
            predicates = requested_predicates(syntax)
            if (denied_predicates(syntax) or predicates != {sentences[0].root.i}
                    or _has_leading_qualification(part) or _qualification_markers(syntax, predicates)):
                return None
            clauses = OperationClauses((part,))
        current_start = len(parts)
        prior = tuple(range(previous_start, current_start))
        prerequisites.extend(
            prior + tuple(current_start + dependency for dependency in clauses.dependencies(member))
            for member in range(len(clauses.parts))
        )
        parts.extend(clauses.parts)
        previous_start = current_start
    return OperationClauses(tuple(parts), prerequisites=tuple(prerequisites))


def question_boundary_after_operation(said: str) -> int | None:
    """Find a complete opening operation followed by requests for a verbal answer."""
    from core.language.what_she_is_asked_to_do import the_questions_put_to_her
    from core.language.typography import quotation_spans

    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(sentences := tuple(document.sents)) < 2:
        return None
    boundary = None
    directed = directed_predicates(document)
    denied = denied_predicates(document)
    quotations = quotation_spans(said, include_unclosed=True)
    for sentence in reversed(sentences[1:]):
        begin = _back(written, sentence.start_char - ahead)
        predicate = _back(written, sentence.root.idx - ahead)
        if begin <= 0 or any(left <= begin < right or left <= predicate < right for left, right in quotations):
            break
        acts = directed.intersection(range(sentence.start, sentence.end))
        if denied.intersection(range(sentence.start, sentence.end)):
            break
        question = not acts and the_questions_put_to_her(sentence.text)
        explanation = acts == {sentence.root.i} and _asks_for_spoken_explanation(sentence.root)
        if not (question or explanation):
            break
        boundary = begin
    return boundary


def _asks_for_spoken_explanation(root: Any) -> bool:
    """Read a communication predicate with an embedded question as a reply obligation."""
    if root.lemma_ not in {"tell", "explain", "describe"}:
        return False
    questions = [
        child for child in root.children if child.dep_ in {"ccomp", "xcomp", "dobj", "obj"}
        and any(token.tag_ in {"WDT", "WP", "WP$", "WRB"}
                or (token.dep_ == "mark" and token.lemma_ in {"whether", "if"}) for token in child.subtree)
    ]
    if len(questions) != 1:
        return False
    question, = questions
    return all(
        child == question or child.dep_ in {"nsubj", "aux", "punct", "intj", "advmod"}
        or (child.dep_ in {"dative", "dobj", "obj"} and "1" in child.morph.get("Person"))
        for child in root.children
    )


@dataclass(frozen=True, slots=True)
class ResultConsumer:
    """A requested operation on an earlier result with an optional destination."""

    destination: str | None
    predicate: str
    result_number: int | None = None
    peer_result_number: int | None = None
    projection: str = ""
    peer_projection: str = ""


_TEXT_AT_SOURCE = r"(?:the )?(?:text|contents?|body) (?:at|in|of|from) (?:(?:the )?(?P<{slot}>file|url) )?"
_TEXT_COMPARISON = re.compile(
    rf"(?:(?:please|(?:can|could|would) you(?: please)?) )?compare "
    rf"{_TEXT_AT_SOURCE.format(slot='left')}\x00 (?:with|to|against) "
    rf"{_TEXT_AT_SOURCE.format(slot='right')}\x00[?.!]?", re.I,
)


def read_text_source_comparison(said: str) -> tuple[tuple[str, str], tuple[str, str]] | None:
    """Read two explicitly located text operands without inventing a read request."""
    if not 0 < len(said) <= 4096 or re.search(r"[\x00-\x1f]", said) or "compare" not in said.lower():
        return None
    literals = _written_in(said)
    if len(literals) != 2:
        return None
    shape = said
    for _, _, start, stop in reversed(literals):
        shape = shape[:start] + "\x00" + shape[stop:]
    grammar = _TEXT_COMPARISON.fullmatch(" ".join(shape.split()))
    if grammar is None:
        return None
    sources = []
    for side, (kind, value, _, _) in zip(("left", "right"), literals, strict=True):
        hint = (grammar[side] or "").lower()
        if not value or value != value.strip() or any(char in value for char in "\x60<>"):
            return None
        if (kind in {"web address", "quoted words"} and re.fullmatch(r"https?://[^\s\x22']+", value, re.I)):
            if hint == "file":
                return None
            sources.append(("http", value))
        elif kind in {"file path", "quoted words"} and value.startswith(("/", "~/", "./", "../")):
            if hint == "url":
                return None
            sources.append(("file", value))
        else:
            return None
    left, right = sources
    return (left, right) if left != right else None


# Recognize an explicitly written relative path in a destination slot. The
# dependency parse below still has to attach the entire literal to that slot.
_RELATIVE_DESTINATION = re.compile(r"(?:[\w.@%+-]+/)*[\w.@%+-]+\.[\w@%+-]+$")


def _ordinal_result(operand: Any, modifiers: tuple[Any, ...]) -> int | None:
    from core.voice.duplex.spoken_form import two_digit_ordinal

    if operand.lemma_ != "result" or len(modifiers) != 2:
        return None
    determiners = [word for word in modifiers if word.dep_ == "det" and "Def" in word.morph.get("Definite")]
    if len(determiners) != 1:
        return None
    modifier, = (word for word in modifiers if word != determiners[0])
    if modifier.dep_ in {"amod", "nummod"} and modifier.i + 1 == operand.i and not tuple(modifier.children):
        return two_digit_ordinal(modifier.text)
    return None


def result_consumer(
    said: str, *, predicate: str | None = None, destination_relation: str | None = None,
    allow_numbered_results: bool = False, allow_result_pair: bool = False,
) -> ResultConsumer | None:
    """Read a complete consumer clause without supplying either of its inputs."""
    clause = said.rstrip(" .!?")
    written = _written_in(clause)
    if destination_relation and not written:
        tail = clause.rsplit(maxsplit=1)[-1] if clause else ""
        if _RELATIVE_DESTINATION.fullmatch(tail):
            written = [("file path", tail, len(clause) - len(tail), len(clause))]
    plain, begins = _in_plain_words(clause, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if ((predicate is not None and root.lemma_ != predicate)
            or requested_predicates(document) != {root.i} or denied_predicates(document)
            or the_verbs_asked_of_her(document.text) != [root.lemma_]):
        return None
    operands = [word for word in root.children if word.dep_ in {"dobj", "obj"}]
    if len(operands) != 1:
        return None
    operand, = operands
    modifiers = tuple(word for word in operand.children if not word.is_punct)
    points_back = (
        operand.pos_ == "PRON" and not modifiers
        and ("Neut" in operand.morph.get("Gender")
             or ("Dem" in operand.morph.get("PronType") and "Sing" in operand.morph.get("Number")))
    )
    determiner = [word for word in modifiers if word.dep_ == "det" and "Def" in word.morph.get("Definite")]
    names_result = operand.lemma_ == "result" and len(determiner) == 1 and len(modifiers) == 1
    result_number = _ordinal_result(operand, modifiers) if allow_numbered_results else None
    covered = {root.i, operand.i, *(word.i for word in modifiers)}
    projection = ""
    if (allow_result_pair and allow_numbered_results and not destination_relation and result_number is None
            and operand.pos_ == "NOUN" and operand.lemma_ != "result" and len(determiner) == 1):
        # "Apply the procedure from the first result to the second result."
        attached = [word for word in modifiers if word.dep_ == "prep"]
        if len(modifiers) != 1 + len(attached):
            return None
        links = [word for word in (*root.children, *attached) if word.dep_ == "prep" and word.lemma_ == "from"]
        if len(links) != 1:
            return None
        link, = links
        sources = [word for word in link.children if word.dep_ == "pobj"]
        if len(sources) != 1:
            return None
        source, = sources
        parts = tuple(word for word in source.children if not word.is_punct)
        result_number = _ordinal_result(source, parts)
        projection = operand.lemma_.casefold()
        covered.update({link.i, source.i, *(word.i for word in parts)})
    if not (points_back or names_result or result_number is not None):
        return None

    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})
    destination = None
    peer_result_number = None
    peer_projection = ""
    if allow_result_pair and result_number is not None and not destination_relation:
        anchors = (root, operand) if projection else (root,)
        peers = [word for anchor in anchors for word in anchor.children if word.dep_ == "prep" and word.lemma_ in {"with", "to"}]
        if len(peers) == 1:
            connector, = peers
            targets = [word for word in connector.children if word.dep_ == "pobj"]
            if len(targets) == 1:
                target, = targets
                peer_modifiers = tuple(word for word in target.children if not word.is_punct)
                peer_result_number = _ordinal_result(target, peer_modifiers)
                if peer_result_number is not None:
                    covered.update({connector.i, target.i, *(word.i for word in peer_modifiers)})
                elif target.pos_ == "NOUN" and target.lemma_ != "result" and len(peer_modifiers) == 2:
                    articles = [word for word in peer_modifiers if word.dep_ == "det" and "Def" in word.morph.get("Definite")]
                    links = [word for word in peer_modifiers if word.dep_ == "prep" and word.lemma_ == "from"]
                    if len(articles) == len(links) == 1:
                        link, = links
                        sources = [word for word in link.children if word.dep_ == "pobj"]
                        if len(sources) == 1:
                            source, = sources
                            parts = tuple(word for word in source.children if not word.is_punct)
                            peer_result_number = _ordinal_result(source, parts)
                            if peer_result_number is not None:
                                peer_projection = target.lemma_.casefold()
                                covered.update({connector.i, target.i, *(word.i for word in peer_modifiers),
                                                source.i, *(word.i for word in parts)})
    if destination_relation:
        locators = [word for word in root.children if word.dep_ == "prep" and word.lemma_ == destination_relation]
        if len(locators) > 1:
            return None
        if locators:
            locator, = locators
            objects = [word for word in locator.children if word.dep_ == "pobj"]
            if len(objects) != 1:
                return None
            target, = objects
            literal = begins.get(target.idx - ahead)
            if literal is not None:
                kind, value, _, _ = written[literal]
                exact_locator = all(
                    word == target or (word.head == target and word.dep_ == "det")
                    for word in target.subtree if not word.is_punct
                )
                quoted_path = kind == "quoted words" and (
                    value.startswith(("/", "./", "../", "~/")) or _RELATIVE_DESTINATION.fullmatch(value)
                )
                if exact_locator and len(written) == 1 and (kind == "file path" or quoted_path):
                    destination = value
            covered.update(word.i for word in locator.subtree)
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in document if word.idx >= ahead):
        return None
    if projection and peer_result_number is None:
        return None
    return ResultConsumer(destination, root.lemma_, result_number, peer_result_number, projection, peer_projection)


@dataclass(frozen=True, slots=True)
class OperationReading:
    name: str
    registration: Any
    operation: str
    effect_scope: str | None
    arguments: dict[str, Any] | None
    gap: str
    pending: PendingArguments | None = None
    inquiry_source: str = ""
    observation: OperationObservation | None = None
    prerequisites: tuple[int, ...] = ()
    argument_sources: tuple[ArgumentSource, ...] = ()


@dataclass(frozen=True, slots=True)
class RegisteredOperationContract:
    digest: str
    effect_scope: str | None


def registered_operation_contract(
    name: str, registration: Any, arguments: dict[str, Any], goal: str, *, inquiry_source: str = "",
) -> RegisteredOperationContract:
    """Bind the invocation's effect scope to the same identity as its exact arguments."""
    from core.cognition.invoking_herself import registered_argument_schema, result_form_of
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.skills.action_scope import action_effect_scope, declared_action_name, resolve_skill_target
    from core.skills.catalog_policy import effect_scope_of

    if registration is None or not getattr(registration, "enabled", True):
        raise ValueError("The registered operation is unavailable")
    target = resolve_skill_target(registration)
    action = declared_action_name(target, arguments)
    output = result_form_of(registration)
    scope = action_effect_scope(target, action, effect_scope_of(name, registration), arguments=arguments)
    source_fields = {}
    if inquiry_source:
        from core.cognition.registered_inquiries import inquiry_query_field
        from core.skills.action_scope import within_scope

        if (not within_scope(scope, "read_only") or not any(
            query is not None and query[1] == inquiry_source
            and isinstance(arguments.get(query[0]), str) and arguments[query[0]].strip()
            for query in (inquiry_query_field(registration, annotation)
                          for annotation in ("auraInquirySource", "auraOptionalInquirySource"))
        )):
            raise ValueError("The registered source does not own this inquiry")
        source_fields["inquiry_source"] = inquiry_source
    digest = canonical_request_hash({
        **source_fields,
        "name": name, "version": getattr(registration, "contract_version", "1"),
        "implementation": getattr(registration, "source_sha256", ""),
        "inputs": registered_argument_schema(registration), "outputs": output.model_json_schema() if output else None,
        "action": action, "scope": scope,
        "arguments": arguments, "goal": goal,
    })
    return RegisteredOperationContract(digest, scope)


def read_operations(said: str, catalog: Mapping[str, Any]) -> list[OperationReading]:
    """Read registered operations and their unsatisfied inputs without dispatching."""
    from core.cognition.invoking_herself import (
        bind_registered_command,
        bind_registered_literal_action,
        bind_registered_located_action,
        form_of,
        registered_argument_schema,
    )
    from core.skills.action_scope import (
        action_effect_scope,
        declared_action_name,
        resolve_skill_target,
    )
    from core.skills.catalog_policy import DESK_COMPANY_TOOLS, NOT_OFFERED_TO_A_TURN, effect_scope_of

    readings = []
    managed_commands = []
    for name, registration in catalog.items():
        if name in NOT_OFFERED_TO_A_TURN - DESK_COMPANY_TOOLS or not getattr(registration, "enabled", True):
            continue
        schema = registered_argument_schema(registration)
        if isinstance(schema, Mapping) and schema.get("auraForegroundOperationBinding") is True:
            form = form_of(registration)
            if getattr(form, "foreground_operation_binding", False) is True:
                reading = _read_scoped_operation(name, registration, form, said)
                if reading is not None:
                    readings.append(reading)
            continue
        pending: list[PendingArguments] = []
        arguments, operation, gap = bind_registered_command(registration, said, on_pending=pending.append)
        if not operation:
            arguments, operation, gap = bind_registered_literal_action(registration, said, on_pending=pending.append)
        if not operation or (arguments is None and not pending):
            located, located_operation, open_request = bind_registered_located_action(registration, said)
            if located_operation and (not operation or located is not None or open_request is not None):
                arguments, operation, gap = located, located_operation, ""
                if open_request is not None:
                    pending.append(open_request)
                    gap = open_request.question
        if not operation:
            continue
        scope = effect_scope_of(name, registration)
        if arguments is not None:
            target = resolve_skill_target(registration)
            scope = action_effect_scope(target, declared_action_name(target, arguments), scope, arguments=arguments)
        readings.append(OperationReading(
            name, registration, operation, scope, arguments, gap, pending[0] if len(pending) == 1 else None,
        ))
        if (arguments is not None or len(pending) == 1) and isinstance(schema, Mapping):
            for field in schema.get("properties", {}).values():
                if not isinstance(field, Mapping) or not field.get("auraCommandOperand"):
                    continue
                prefix = tuple(field["auraCommandOperand"])
                managed_commands.append(prefix)
                if launcher := field.get("auraModuleLauncher"):
                    managed_commands.append((launcher, "-m", *prefix))
    if not readings:
        # A tool with no taught input reader can still have a complete
        # grammatical contract in its registered documentation.
        readings = _read_documented_computation(said, catalog)
    if managed_commands:
        # A proved registered operation owns its exact executable form. A
        # generic executor cannot bypass its identity and scope checks.
        readings = [
            reading for reading in readings if not (
                reading.arguments
                and (operand := getattr(form_of(reading.registration), "generic_command_operand", None))
                and isinstance(command := reading.arguments.get(operand), str)
                and any(tuple(command.casefold().split()[:len(prefix)]) == prefix for prefix in managed_commands)
            )
        ]
    return readings


def _read_documented_computation(said: str, catalog: Mapping[str, Any]) -> list[OperationReading]:
    """Offer one newly read computation through the ordinary operation checks."""
    from core.cognition.described_operation import (
        _intent,
        read_described_arguments,
        registered_description_contract,
    )
    from core.cognition.documented_options import with_documented_options
    from core.cognition.invoking_herself import _validated_skill_arguments, form_of, registered_argument_schema
    from core.cognition.procedure import _same_constant
    from core.conversation.request_coverage import markdown_fences
    from core.language.action_authority import action_source
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.action_scope import (
        action_effect_scope,
        declared_action_name,
        resolve_skill_target,
    )
    from core.skills.catalog_policy import effect_scope_of
    from core.utils.english_cardinals import spoken_integer_spans

    if len(said) > 1200 or not action_source(said).allows(0, len(said)):
        return []
    if markdown_fences(said) or extract_supplied_material(said).has_material:
        return []
    present = (("[" in said and "]" in said) or ("{" in said and "}" in said)
               or any(sort in {"quoted words", "number"} for sort, *_ in _written_in(said))
               or bool(spoken_integer_spans(said)))
    noun_directive = _intent(said) if not present and not said.rstrip().endswith("?") else None
    candidates: list[OperationReading] = []
    for name, registration in catalog.items():
        matches_directive = (
            noun_directive is not None and effect_scope_of(name, registration) == "pure_compute"
            and _intent(str(getattr(registration, "description", "")).partition(".")[0]) == noun_directive
        )
        if not present and not matches_directive:
            form = form_of(registration, load_class=False)
            if form is not None and not with_documented_options(form, said, (), bounds=(0, len(said))):
                continue
            if form is None:
                schema = registered_argument_schema(registration)
                properties = schema.get("properties", {}) if isinstance(schema, Mapping) else {}
                if not isinstance(properties, Mapping) or not any(
                    isinstance(field, Mapping) and ("enum" in field or "const" in field or field.get("type") == "boolean")
                    for field in properties.values()
                ):
                    continue
        contract = registered_description_contract(registration, name)
        if contract is None:
            continue
        form, description, _ = contract
        target = resolve_skill_target(registration)
        read = read_described_arguments(form, description, said, name)
        if read is None:
            continue
        if read.pending is not None:
            candidates.append(OperationReading(name, registration, name, "pure_compute", None,
                                               read.pending.question, read.pending))
            continue
        arguments, _ = _validated_skill_arguments(registration, given=read.arguments, inquiry="")
        if arguments is None:
            continue
        if any(not _same_constant(arguments.get(key), value) for key, value in read.arguments.items()):
            continue
        scope = action_effect_scope(target, declared_action_name(target, arguments), "pure_compute", arguments=arguments)
        if scope == "pure_compute":
            candidates.append(OperationReading(name, registration, name, scope, arguments, ""))
    return candidates if len(candidates) == 1 else []


_SCOPED_OPERATION_EFFECTS = frozenset({"read_only", "pure_compute", "external_io"})


def _read_scoped_operation(name: str, registration: Any, form: type, said: str) -> OperationReading | None:
    from core.cognition.invoking_herself import bind_scoped_operation_arguments, result_form_of
    from core.cognition.what_each_input_is import (
        has_argument_literal,
        unresolved_endpoint_request,
        unresolved_named_endpoint_request,
    )
    from core.runtime.argument_types import ArgumentType, UnresolvedEndpoint, operation_argument_contracts
    from core.skills.action_scope import (
        action_field_and_default,
        declared_action_name,
        declared_action_scopes,
        resolve_skill_target,
    )

    target = resolve_skill_target(registration)
    if getattr(target, "input_model", None) is not form:
        return None
    scopes = {action: scope for action, scope in declared_action_scopes(target).items()
              if scope in _SCOPED_OPERATION_EFFECTS}
    if not scopes:
        return None
    endpoint_types = {
        kind for info in form.model_fields.values()
        if any(isinstance(entry, UnresolvedEndpoint) for entry in info.metadata)
        for kind in info.metadata if isinstance(kind, ArgumentType)
    }
    if endpoint_types and not any(has_argument_literal(said, kind) for kind in endpoint_types):
        partial = unresolved_named_endpoint_request(form, said, eligible=scopes)
        if partial is None and (endpoint := unresolved_endpoint_request(form, said)) is not None:
            operation, field = endpoint
            selector, _ = action_field_and_default(target)
            options = frozenset(
                action for action, contract in operation_argument_contracts(form, selector).items()
                if contract.required == {field} and scopes.get(action.casefold()) == "read_only"
            ) if selector else frozenset()
            if options:
                choices = " or ".join(sorted(options))
                partial = PendingArguments(operation, {}, frozenset({field, selector}),
                                           f"Which {field.upper()} should Aura check, and should she use {choices}?",
                                           operation_options=options)
            else:
                partial = PendingArguments(operation, {}, frozenset({field}), f"Which {field.upper()} should Aura check?")
        return (OperationReading(name, registration, partial.operation, None, None, partial.question, partial)
                if partial is not None else None)
    pending: list[PendingArguments] = []
    observations: list[OperationObservation] = []
    arguments, gap = bind_scoped_operation_arguments(
        registration, said, scopes=_SCOPED_OPERATION_EFFECTS, on_pending=pending.append,
        on_observation=observations.append,
    )
    if arguments is None and not gap and not pending:
        return None
    operation = declared_action_name(target, arguments) if arguments is not None else ""
    observation = observations[0] if observations else None
    if observation is not None and (
        (output := result_form_of(registration)) is None or observation.result_field not in output.model_fields
    ):
        return OperationReading(name, registration, operation, None, None,
                                 f"The capability has no validated result field for {observation.label}.")
    return OperationReading(name, registration, operation, scopes.get(operation), arguments, gap,
                             pending[0] if len(pending) == 1 else None, observation=observation)
