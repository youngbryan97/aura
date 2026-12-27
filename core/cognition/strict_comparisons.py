"""Bind strict comparisons and prove a unique extreme in the resulting order.

A comparison is read in any degree an adjective or adverb takes by its ending ("older", "runs faster"), and one said in
its opposite ("younger") is the same order turned round, as WordNet gives opposites. A degree made with a word of its own
("more patient") is not read yet."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from graphlib import CycleError, TopologicalSorter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.reasoning.order_count import OrderCountLimit, count_orders, verifies_order_count
from core.reasoning.partial_order import InconsistentOrder, OrderPosition, order_position


class StrictComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    greater: str = Field(min_length=1, max_length=128)
    lesser: str = Field(min_length=1, max_length=128)


class StrictComparisonProblem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    dimension: str = Field(min_length=1, max_length=128)
    comparisons: list[StrictComparison] = Field(min_length=1, max_length=128)
    find: Literal["maximum", "minimum"] = "maximum"


class FiniteOrderProblem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    items: list[str] = Field(min_length=1, max_length=128)
    comparisons: list[StrictComparison] = Field(max_length=512)

    def graph(self) -> dict[str, set[str]]:
        graph: dict[str, set[str]] = {item: set() for item in self.items}
        if len(graph) != len(self.items) or any(not item for item in graph):
            raise ValueError("An order must list each named member once.")
        for pair in self.comparisons:
            if pair.greater not in graph or pair.lesser not in graph:
                raise ValueError("A comparison refers to a member outside the stated order.")
            graph[pair.greater].add(pair.lesser)
        return graph


class OrderPositionProblem(FiniteOrderProblem):
    item: str


def position_certificate(ranks: OrderPosition) -> dict[str, Any]:
    return {
        "first": ranks.first, "last": ranks.last,
        "must_precede": sorted(ranks.ancestors), "must_follow": sorted(ranks.descendants),
        "earliest_order": list(ranks.at(ranks.first)), "latest_order": list(ranks.at(ranks.last)),
    }


def settle_order_position(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    request = OrderPositionProblem.model_validate({k: value for k, value in given.items() if k != "within_s"})
    try:
        ranks = order_position(request.graph(), request.item)
    except InconsistentOrder as error:
        return request.item, "The stated constraints form a cycle.", "The cycle replays through the stated precedences.", {
            "status": "unresolved", "cycle": list(error.cycle),
        }
    answer = (f"{request.item} must be at position {ranks.first}." if ranks.first == ranks.last else
              f"{request.item} can occupy any position from {ranks.first} through {ranks.last}.")
    return request.item, answer, "Every required predecessor comes before it and every required successor comes after it.", {
        "status": "proved", **position_certificate(ranks),
    }


def checked_order_count(graph: dict[str, set[str]]) -> tuple[str, str, dict[str, Any]]:
    try:
        result = count_orders(graph)
    except InconsistentOrder as error:
        return "0 orders.", "The stated constraints form a cycle.", {
            "status": "proved", "count": "0", "cycle": list(error.cycle),
        }
    except OrderCountLimit:
        return "The exact count is still open.", "The count exceeded its state limit.", {"status": "unresolved"}
    if not verifies_order_count(graph, result):
        raise ValueError("The order count did not replay.")
    word = "order" if result.count == 1 else "orders"
    parts = result.steps[-1].parts
    facts = {
        "status": "proved", "count": str(result.count), "states": len(result.steps),
        "independent_groups": [[name for i, name in enumerate(result.names) if part & (1 << i)] for part in parts],
    }
    return f"{result.count:,} {word}.", (
        "I counted the valid choices for the first item of each suborder and checked how independent parts interleave."
    ), facts


def settle_order_count(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    request = FiniteOrderProblem.model_validate({k: value for k, value in given.items() if k != "within_s"})
    return "the number of valid orders", *checked_order_count(request.graph())


def prove_comparison_order(problem: StrictComparisonProblem) -> dict[str, Any]:
    """A unique source in a finite acyclic strict order reaches every other item. A proved answer carries its premises:
    the stated comparisons that take it past every other item, each item by the fewest."""
    graph: dict[str, set[str]] = {}
    for comparison in problem.comparisons:
        above, below = comparison.greater, comparison.lesser
        first, second = (above, below) if problem.find == "maximum" else (below, above)
        graph.setdefault(first, set())
        graph.setdefault(second, set()).add(first)
    ordered = TopologicalSorter(graph)
    try:
        ordered.prepare()
    except CycleError as exc:
        return {"status": "unresolved", "cycle": list(exc.args[1])}
    choices = sorted(ordered.get_ready())
    if len(choices) != 1:
        return {"status": "unresolved", "possible": choices}
    answer = choices[0]
    return {"status": "proved", "answer": answer, "items": len(graph), "direction": problem.find,
            "premises": _premises(answer, problem)}


def _premises(answer: str, problem: StrictComparisonProblem) -> list[dict[str, str]]:
    """The comparisons that take ``answer`` past each other item, in the order they were stated."""
    toward = problem.find == "maximum"
    onward: dict[str, list[StrictComparison]] = {}
    for comparison in problem.comparisons:
        onward.setdefault(comparison.greater if toward else comparison.lesser, []).append(comparison)
    reached, used, waiting = {answer}, set(), deque([answer])
    while waiting:
        for comparison in onward.get(waiting.popleft(), []):
            beyond = comparison.lesser if toward else comparison.greater
            if beyond not in reached:
                reached.add(beyond)
                used.add(id(comparison))
                waiting.append(beyond)
    return [{"greater": c.greater, "lesser": c.lesser} for c in problem.comparisons if id(c) in used]


def premises_written(proof: dict[str, Any], dimension: str) -> str:
    """A proof's premises as its order states them: "Fen > Dita, Gia > Dita (old)"."""
    stated = ", ".join(f"{c['greater']} > {c['lesser']}" for c in proof.get("premises", []))
    return f"{stated} ({dimension})" if stated else ""


def read_strict_comparisons(text: str) -> dict[str, Any] | None:
    """Admit a whole question whose premises all express the same strict order, as each of her two parses reads it.

    Her shared parse is spaCy's, learned from news; her Universal Dependencies parse is Stanza's, learned from other
    treebanks (core/language/universal_dependencies.py). Each reads the question here on its own, and it is admitted
    only where every parse here reads the same order, the same way round, asked of the same end: a formalization two
    readers made apart is checked by the other, and one they read differently is left unresolved rather than settled by
    either. Where Stanza is not installed, her shared parse reads it alone. On an event loop, where Stanza may not be
    asked, nothing is read: a caller there reads through a worker (interface/routes/chat_floor_analysis.py). The second
    is asked only of what the first has read as such a question: most of what is put to her is not one.

    MEASURED 18 December 2026 (`tools/measure_comparison_formalization.py`). On 44 word problems written after it was
    changed on the first set, 38 of them with an order to read: the reader before read 1 as written, this one 25, none
    wrongly, and the 6 with no order were refused by both. One fault was mended after the first count on them, found
    by an older test and not by them ("deeper" read only as a degree of deeply), and it added one. Read by spaCy's
    parse alone it read the same 25, and by Stanza's alone 28, neither wrongly, so there the agreement cost 3 and
    stopped nothing. On the 48 written first, which found the faults mended since, Stanza's parse alone read two
    wrongly ("Mo." taken with its full stop for a name, and "sings better" as a degree of good where spaCy read well),
    and the agreement admitted neither."""
    from core.language.english_grammar import UNIVERSAL, parse
    from core.language.universal_dependencies import is_worker_thread

    if len(text) > 4096 or "?" not in text or not is_worker_thread():
        return None
    first = parse(text)
    reading = _read(first) if first is not None else None
    if reading is None:
        return None
    second = parse(text, UNIVERSAL)
    if second is None:
        return reading
    return reading if _read(second) == reading else None


def readings_of(text: str) -> dict[str, dict[str, Any] | None]:
    """What each parse here reads of ``text``, by the parse's name; a parse that is not here is left out."""
    from core.language.english_grammar import PARSER, UNIVERSAL, parse

    if len(text) > 4096 or "?" not in text:
        return {}
    readings: dict[str, dict[str, Any] | None] = {}
    for name in (PARSER, UNIVERSAL):
        doc = parse(text, name)
        if doc is not None:
            readings[name] = _read(doc)
    return readings


#: How a phrase naming a compared thing may be made: its head and these.
_NAMING = frozenset({"det", "compound", "amod"})


def _degree(token: Any) -> str:
    """The adjective or adverb ``token`` is a degree of, by WordNet's morphology (core/language/what_a_word_names.py):
    the parse's own lemma where WordNet gives it, else the one word WordNet gives. Where WordNet gives two ("better":
    good or well) the parse's part of speech chose, so two parses that chose differently read two orders."""
    from core.language.what_a_word_names import degree_of

    lemma = token.lemma_.lower()
    bases = degree_of(token.text) or frozenset()
    if lemma in bases or len(bases) != 1:
        return lemma
    return next(iter(bases))


def _verb_of(degree: Any, clause: Any) -> str:
    """The verb a degree is of ("runs faster"), or "" where it is said of the thing itself ("is older")."""
    return clause.lemma_.lower() if clause is not degree and clause.pos_ == "VERB" else ""


def _named(head: Any, doc: Any) -> Any | None:
    """The phrase naming a compared thing, from its head; None where more than a name is said there."""
    if head.pos_ not in {"NOUN", "PROPN"} or any(t != head and t.dep_ not in _NAMING for t in head.subtree):
        return None
    return doc[head.left_edge.i:head.right_edge.i + 1]


def _as_named(span: Any) -> str:
    """The name a phrase gives, the same wherever in a sentence it stands: a determiner is capitalised only where it
    begins one ("The crate is heavier" and "than the crate" name one crate)."""
    return " ".join(token.text.lower() if token.pos_ == "DET" else token.text for token in span)


def _read(doc: Any) -> dict[str, Any] | None:
    """One parse's reading: every premise a comparison of two named things in one degree or its opposite, and one
    question for an end of that order. Every word of a premise must be accounted for, so a "not", a clause beside it,
    or a degree made with a word of its own ("more patient") leaves it unread."""
    comparisons: list[tuple[str, str, str, str]] = []
    mentions: list[tuple[Any, bool]] = []
    question: tuple[str, str] | None = None
    for sentence in doc.sents:
        root = sentence.root
        significant = {token.i for token in sentence if not (token.is_space or token.is_punct)}
        if not significant:
            continue
        if root.lemma_ == "answer" and question:
            # A literal name-only response instruction can accompany the
            # order question. It contributes no premise or new objective.
            if [token.lemma_.lower() for token in sentence if token.i in significant] not in (
                ["answer", "with", "just", "the", "name"], ["answer", "with", "only", "the", "name"],
            ):
                return None
            continue
        degrees = [token for token in sentence if token.tag_ in {"JJR", "RBR", "JJS", "RBS"}]
        if not degrees or any(token.dep_ == "advmod" and token.head.pos_ in {"ADJ", "ADV"} for token in degrees):
            return None
        if sentence.text.rstrip().endswith("?"):
            asking = [token for token in sentence if token.tag_ in {"WP", "WDT"}]
            if question or len(degrees) != 1 or degrees[0].tag_ not in {"JJS", "RBS"} or len(asking) != 1:
                return None
            end, = degrees
            covered = {end.i, asking[0].i, root.i, end.head.i if end.head.pos_ in {"AUX", "VERB"} else end.i}
            if asking[0].dep_ == "det" and asking[0].head.pos_ == "NOUN":
                covered.add(asking[0].head.i)  # "Which box is the lightest?": what kind of thing is asked for
            covered |= {token.i for token in sentence if token.dep_ in {"cop", "aux", "det"} and token.head.i in covered}
            for of in (token for token in end.children if token.dep_ == "prep" and token.lemma_ == "of"):
                # "the oldest of the three": which ones are meant, and nothing more.
                if any(token.pos_ not in {"ADP", "DET", "NUM", "PRON"} for token in of.subtree):
                    return None
                covered |= {token.i for token in of.subtree}
            if significant - covered:
                return None
            question = _degree(end), _verb_of(end, end.head if end.head.pos_ == "VERB" else end)
            continue
        covered = {token.i for token in sentence if token.dep_ == "cc"}
        for degree in degrees:
            if degree.tag_ not in {"JJR", "RBR"}:
                return None
            clause = degree.head if degree.dep_ in {"acomp", "advmod", "attr"} else degree
            near = [*degree.children, *(clause.children if clause is not degree else ())]
            subjects = [token for token in near if token.dep_ == "nsubj"]
            thans = [token for token in near if token.dep_ == "prep" and token.lemma_ == "than"]
            objects = [token for than in thans for token in than.children if token.dep_ == "pobj"]
            if len(subjects) != 1 or len(thans) != 1 or len(objects) != 1:
                return None
            spans = [_named(subjects[0], doc), _named(objects[0], doc)]
            if any(span is None for span in spans):
                return None
            covered |= {token.i for span in spans for token in span}
            covered |= {degree.i, clause.i, thans[0].i} | {token.i for token in near if token.dep_ in {"cop", "aux"}}
            mentions += [(span, span.start == sentence.start) for span in spans]
            comparisons.append((_as_named(spans[0]), _as_named(spans[1]), _degree(degree), _verb_of(degree, clause)))
        if significant - covered:
            return None
    if not question or not comparisons:
        return None
    spelled = _one_spelling(mentions)
    return _ordered([(spelled[a], spelled[b], lemma, of) for a, b, lemma, of in comparisons], question)


def _one_spelling(mentions: list[tuple[Any, bool]]) -> dict[str, str]:
    """Each name as one thing, whatever its case: a sentence's first word is capitalised whatever it names, so "Iron is
    denser" and "than iron" name one thing, spelled as it is met where nothing made it capital."""
    best: dict[str, tuple[bool, str]] = {}
    for span, at_start in mentions:
        name = _as_named(span)
        held = best.get(name.lower())
        if held is None or (held[0] and not at_start):
            best[name.lower()] = (at_start, name)
    return {_as_named(span): best[_as_named(span).lower()][1] for span, _ in mentions}


def _ordered(comparisons: list[tuple[str, str, str, str]], question: tuple[str, str]) -> dict[str, Any] | None:
    """The comparisons in the first one's degree, each turned round where it is said in the opposite (WordNet's, read by
    core/language/what_a_word_names.py), and which end the question asks for."""
    from core.language.what_a_word_names import opposites

    degree, verb = comparisons[0][2], comparisons[0][3]

    def way(lemma: str, of: str) -> int | None:
        if of != verb:
            return None
        if lemma == degree:
            return 1
        mine, theirs = opposites(degree) or frozenset(), opposites(lemma) or frozenset()
        return -1 if lemma in mine or degree in theirs else None

    pairs: list[dict[str, str]] = []
    for greater, lesser, lemma, of in comparisons:
        turned = way(lemma, of)
        if turned is None:
            return None
        pairs.append({"greater": greater, "lesser": lesser} if turned > 0 else {"greater": lesser, "lesser": greater})
    end = way(*question)
    if end is None:
        return None
    return {"dimension": f"{verb} {degree}".strip(), "comparisons": pairs, "find": "maximum" if end > 0 else "minimum"}
