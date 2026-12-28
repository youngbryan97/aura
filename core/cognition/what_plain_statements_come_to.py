"""What follows from statements made in plain sentences: "Everyone who likes cats is kind. Ana likes cats. Is Ana kind?"

core/cognition/what_a_clause_claims.py reads each sentence. Here a text is put together from them: which of its sentences state
something and which only say how the next is meant ("Second premise:", "It follows that"), what it asks, and which statement an
argument is for. core/reasoning/said_of_all.py works out what has to hold.

What has to hold where some of the statements do has to hold where all of them do. So a yes or a no stands though a sentence was not
read, and "that does not follow" is said only where every one was. A sentence that can be taken two ways is taken both, and the answer
is given where it comes out the same.
"""
from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from core.cognition.what_a_clause_claims import DID, WAS, Clauses
from core.cognition.where_one_stands import Line, a_line_of, ends_named, on_one_line, those_placed
from core.language.options_offered import Offered, options_offered
from core.language.words_of_a_sentence import Word, can_say_what_is_done, names_in, words_of
from core.reasoning.said_of_all import ANYBODY, of_whom

__all__ = ["Plain", "Put", "what_is_put", "worked_out"]

#: What leads on to a statement and is no part of it. English has few such words, and what is not one of them stays in the sentence,
#: so that "sometimes" and "in Paris" are never passed over.
_LEADS_ON = re.compile(
    r"(?:and|plus|also|so|then|next|now|again|besides|finally|lastly|moreover|furthermore|additionally|therefore|hence|thus|consequently|"
    r"accordingly|necessarily|(?:in|as)(?: an?)? (?:consequence|addition|result|conclusion|short|sum)|to (?:begin|start) with|first of all|"
    r"(?:the )?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last)(?:ly)?|because of (?:this|that)|for (?:this|that) reason)\b", re.IGNORECASE)
_RUN_ON = re.compile(r"(?<=\w\w)\.(?=" + _LEADS_ON.pattern + r"|\s+(?-i:[A-Z])[\w ]{1,20},\s)", re.IGNORECASE)
_ENDS_A_SENTENCE = re.compile(r"[.?!](?=\s|\"|”|$)")
#: The kinds of question: whether an argument holds, whether something is so, and which option must, cannot or may be so.
FOLLOWS, WHETHER, MUST, CANNOT, MAY = "follows", "whether", "must", "cannot", "may"
#: Whether it is so of a whole kind, "Do roses need water?": its goals are that, and that it is so of none of them.
OF_THEM_ALL = "of them all"
_AT_ODDS, _UNCLEAR = "the statements cannot all hold", "it depends on how a sentence is taken"
_POINTS_BACK = frozenset({"he", "she", "it", "they", "him", "her", "them", "his", "hers", "its", "their", "theirs", "this", "that", "these", "those",
                          "one", "ones", "both", "neither", "none"})
#: How many ways the whole of a text is put together before it is given up as unclear.
_WAYS = 8


@dataclass(frozen=True, slots=True)
class Put:
    """One question a text puts: where it stands, what kind of question it is, what has to hold for a yes in each way that can be
    taken, one such list for each option where it chooses, and the words of each answer."""

    span: tuple[int, int]
    kind: str
    goals: tuple[tuple[Any, ...], ...]
    answers: dict[str, str]


@dataclass(slots=True)
class Plain:
    """What a text states, each statement in every way it can be taken, what it asks, and whether every statement was read.
    ``sets_out`` are the sentences that only lead up to it, and ``line`` is everyone who stands in the order it speaks of."""

    stated: list[tuple[Any, ...]] = field(default_factory=list)
    premises: list[str] = field(default_factory=list)
    asked: list[Put] = field(default_factory=list)
    all_read: bool = True
    sets_out: list[str] = field(default_factory=list)
    line: list[str] = field(default_factory=list)

    def problem(self, text: str) -> dict[str, Any]:
        """The problem as her engine takes it, with each question in the words of ``text``."""
        return {"stated": [list(one) for one in self.stated], "all_read": self.all_read, "line": self.line,
                "asked": [{"words": text[slice(*one.span)].rstrip(" .!?"), "answers": one.answers, "kind": one.kind, "goals": [list(ways) for ways in one.goals]} for one in self.asked]}


def worked_out(given: Mapping[str, Any]) -> list[str | None]:
    """What each question comes to, the same in every way the statements and it can be taken: "yes" or "no", or for a choice the
    place of the option, from 1. None for one that is left open."""
    ways = list(itertools.islice(itertools.product(*given["stated"]), _WAYS + 1))
    if len(ways) > _WAYS:
        return [None for _ in given["asked"]]
    within = float(given.get("within_s", 10.0)) / max(1, len(ways) * sum(len(taken) for one in given["asked"] for taken in one["goals"]))
    return [_came_to(asked["kind"], [_verdict(ways, taken, within, given.get("line", ())) for taken in asked["goals"]], given["all_read"]) for asked in given["asked"]]


def engine_answer(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """The question, the answer, how it was got and its evidence, as every engine of hers gives them."""
    came_to = worked_out(given)
    asked = "; ".join(one["words"] for one in given["asked"])
    evidence = {"schema": "aura.plain_statements.v1", "status": "unresolved" if None in came_to else "proved", "answers": came_to,
                "statements": len(given["stated"])}
    if None in came_to:
        return asked, "unresolved", "The statements that were read leave this open.", evidence
    answer = " ".join(one["answers"][at] for one, at in zip(given["asked"], came_to, strict=True))
    return asked, answer, "Every way the statements can hold together was gone through.", evidence


def _verdict(ways: Sequence[Any], goals: Sequence[Any], within_s: float, line: Sequence[str]) -> str:
    """Whether what is asked has to hold: "yes", "no", ``NOT_SETTLED``, ``_AT_ODDS`` where the statements cannot all hold, and
    ``_UNCLEAR`` where that depends on how a sentence is taken."""
    from core.reasoning.said_of_all import follows

    found = {follows(way, goal, within_s=within_s, line=line) or _AT_ODDS for way in ways for goal in goals}
    return found.pop() if len(found) == 1 else _UNCLEAR


def _came_to(kind: str, verdicts: Sequence[str], all_read: bool) -> str | None:
    if _UNCLEAR in verdicts:
        return None
    if kind == FOLLOWS:
        # Whatever is claimed follows from statements that cannot all hold.
        return "yes" if verdicts[0] in ("yes", _AT_ODDS) else "no" if all_read else None
    # What somebody asks of the world is not settled by the half of what they said about it that was read.
    if not all_read or _AT_ODDS in verdicts:
        return None
    if kind == OF_THEM_ALL:
        of_all, of_none = verdicts
        # Where it neither has to be so nor cannot be, the statements do not make it so of all of them.
        return None if of_all == of_none == "yes" else "yes" if of_all == "yes" else "no" if "no" == of_all or of_none == "yes" else "open"
    if kind == WHETHER:
        return verdicts[0] if verdicts[0] in ("yes", "no") else None
    fits = [at for at, one in enumerate(verdicts, 1) if {MUST: one == "yes", CANNOT: one == "no", MAY: one != "no"}[kind]]
    return str(fits[0]) if len(fits) == 1 else None


@functools.lru_cache(maxsize=8)
def what_is_put(text: str) -> Plain | None:
    """What ``text`` states and asks; None where nothing it asks could be settled by what it states. What comes back is kept for the
    next that asks, and is not to be changed."""
    from core.cognition.who_is_spoken_of import past_its_label, sentences_by_their_marks
    from core.language.english_grammar import parse

    whole, offered = text, options_offered(text)
    text = _supposed_first(text)
    if "?" not in text and offered is None or len(_ENDS_A_SENTENCE.findall(text)) < 2:
        return None
    if offered is not None:
        text = f"{text[:offered.span[0]]}{' ' * (offered.span[1] - offered.span[0])}{text[offered.span[1]:]}"
    # Where the space after a sentence was left out ("of Gene.third, every"), or a name before its mark ends in a capital ("Color 9N.
    # Finally, "), a line's end stands for the mark: nothing moves.
    document = parse(_RUN_ON.sub("\n", text))
    if document is None:
        return None
    clauses, roots, names = Clauses(), _roots(document), names_in(document)
    spans = [span for span in sentences_by_their_marks(document) if any(one.is_alpha for one in span)]
    told: list[tuple[str, list[Any]]] = []
    unread: dict[str, tuple[Word, ...]] = {}
    about: set[str] = set() if offered is None else set(re.findall(r"\w+", whole[slice(*offered.span)].lower()))
    choices: list[str] = []
    line: Line | None = None
    sets_out: list[str] = []
    questions: list[tuple[Any, tuple[Word, ...]]] = []
    for span in spans:
        body = [one for one in span if not one.is_space]
        if any(one.text == "?" for one in body[-3:]):
            questions.append((span, words_of(body, roots, names)))
            about |= _spoken_of(questions[-1][1])
            continue
        said = whole[span.start_char:span.end_char].strip()
        if questions and _is_offered(body):
            choices.append(said)
            continue
        words = words_of(past_its_label(span), roots, names)
        if (found := a_line_of(words)) is not None:
            if line is not None:
                return None
            line = found
            clauses.line = line
            sets_out.append(said)
            about |= _spoken_of(words)
            continue
        if (opened := _opens_an_argument(words)) is not None:
            # What stands before "the following argument:" tells what it is about.
            told, words = [], words[opened:]
            # A question in the quotation that holds the argument is asked there, and of nobody here.
            quoted = whole[:span.start_char]
            if quoted.count('"') % 2 or quoted.count("“") > quoted.count("”"):
                sets_out = [whole[one.start_char:one.end_char].strip(' "“\n') for one, _ in questions]
                questions.clear()
        if questions and _asks_her_to(words):
            # "Please think it through first." after the question is said to her, and is no part of what was argued.
            sets_out.append(said)
            continue
        # "Hello!" and "One more:" state nothing.
        if any(can_say_what_is_done(one) for one in words):
            told.append((said, _stated(clauses, words)))
            if told[-1][1]:
                about |= _spoken_of(words)
            else:
                unread[said] = tuple(words)
    told = _still_so(told)
    put = Plain()
    last = next((ways for _, ways in reversed(told)), [])
    for _, words in questions:
        start = words[0].start
        asks = _whether_it_follows(words)
        if asks is not None and (concluded := _its_own_conclusion(words)):
            # "Does it follow that Tom is an animal?" says itself what is to follow, and every statement is a premise.
            if len(questions) > 1 or not told or not (ways := clauses.claims(words[concluded:])):
                return None
            put.asked.append(Put((start, words[-1].stop), FOLLOWS, (tuple(ways),), asks))
        elif asks is not None and len(told) > 1 and last:
            put.asked.append(Put((start, words[-1].stop), FOLLOWS, (tuple(last),), asks))
        elif asks is not None:
            return None
        elif (found := _which(clauses, words, offered, names) or _who(clauses, words, line, offered) or _whether(clauses, words, told, offered)
              or _of_a_kind(clauses, words, told, roots, names)) is not None:
            put.asked.append(found)
    if not questions and offered is not None and (found := _so_of_them(clauses, MUST, offered, names, offered.span)) is not None:
        # Statements to choose from and no question: which of them is so.
        put.asked.append(found)
    if not put.asked:
        return None
    argued = any(one.kind == FOLLOWS for one in put.asked)
    if argued:
        if len(put.asked) > 1:
            return None
        if not _its_own_conclusion(questions[0][1]):
            *told, (claimed, _) = told
            put.sets_out.append(claimed)
    for said, ways in told:
        if ways:
            put.stated.append(tuple(ways))
            put.premises.append(said)
        elif not argued and said in unread and not _bears_on(unread[said], about):
            put.sets_out.append(said)
        else:
            put.all_read = False
    if not _put_in_places(put, line):
        return None
    put.sets_out.extend(sets_out)
    put.sets_out.extend(choices if offered is None else [line.strip() for line in whole[slice(*offered.span)].splitlines() if line.strip()])
    return put if put.stated else None


def _supposed_first(text: str) -> str:
    """"If all robins are birds and all birds sing, do all robins sing?" told as statements and then a question. No word of it moves."""
    from core.cognition.who_is_spoken_of import ASKS

    if (opens := re.match(r"\s*(If|Suppose(?: that)?|Given that|Assuming(?: that)?)\b", text)) is None or text.count("?") != 1:
        return text
    turns = [one for one in re.finditer(r",\s+(\w+)", text) if one[1].lower() in ASKS]
    if len(turns) != 1 or "." in text[:turns[0].start()].rstrip("."):
        return text
    turn = turns[0]
    told = text[opens.end():turn.start()]
    first = len(told) - len(told.lstrip())
    return f"{' ' * (opens.end() + first)}{told[first:first + 1].upper()}{told[first + 1:]}.{text[turn.start() + 1:turn.start(1)]}{turn[1].capitalize()}{text[turn.end(1):]}"


def _spoken_of(words: Sequence[Word]) -> set[str]:
    return {one.root for one in words if one.pos in ("NOUN", "PROPN", "ADJ", "VERB")} | {one.low.lower() for one in words if one.pos == "PROPN"}


def _bears_on(words: Sequence[Word], about: Collection[str]) -> bool:
    """Whether a sentence that was not read could change what was read: it speaks of something that is spoken of there, or points back
    to it. "The statements below are all true" does neither."""
    return bool(_spoken_of(words) & set(about)) or any(one.low in _POINTS_BACK and one.tag != "WDT" for one in words)


def _roots(document: Any) -> dict[str, str]:
    """One root for each word of the text, the shortest it is given: "users" and "user" are one word here."""
    roots: dict[str, str] = {}
    for one in document:
        if one.is_alpha:
            root = one.lemma_.lower()
            if one.lower_ not in roots or len(root) < len(roots[one.lower_]):
                roots[one.lower_] = root
    return roots


def _is_offered(body: Sequence[Any]) -> bool:
    """Whether a line after a question offers an answer to it, or says that some follow."""
    low = [one.lower_ for one in body]
    return low[0] in "-*•(" or low[:2] == ["options", ":"]


def _opens_an_argument(words: Sequence[Word]) -> int | None:
    """Where the first premise begins in "The following argument pertains to this: first, ..."; None where nothing of the sort is said."""
    from core.language.what_a_word_names import names_a_kind_of

    colon = next((at for at, one in enumerate(words) if one.low == ":"), None)
    if colon is None or not any(one.pos == "NOUN" and names_a_kind_of(one.root, "argument") for one in words[:colon]):
        return None
    return colon + 1


def _stated(clauses: Clauses, words: Sequence[Word]) -> list[Any]:
    """Each way a sentence can be taken as a statement, past the words that lead on to it."""
    at = 0
    while at < len(words):
        if found := clauses.claims(words[at:]):
            return found
        at = _past_what_leads_on(words, at)
    return []


def _past_what_leads_on(words: Sequence[Word], at: int) -> int:
    """Where the sentence goes on after a "Therefore," "Second premise:" or "It follows that" at ``at``; its end where there is none."""
    rest = words[at:]
    if len(words) > at and rest[0].low in (",", ":", ";", "-"):
        return at + 1
    said = " ".join(one.low for one in rest)
    if (leads := _LEADS_ON.match(said)) is not None and leads.end():
        return at + len(leads[0].split())
    stop = next((place for place, one in enumerate(rest[:9]) if place and one.low in ("that", ":", ",")), None)
    if stop is None:
        return len(words)
    before = rest[:stop]
    if rest[stop].low == ":" and not any(one.pos in ("VERB", "AUX") for one in before) or any(one.pos == "VERB" and _infers(one.root) for one in before):
        return at + stop + 1
    return len(words)


def _infers(verb: str) -> bool:
    """Whether the verb says that something is drawn from what went before: conclude, follow, entail, imply, mean."""
    from core.language.what_a_word_names import an_act_of

    return verb == "follow" or bool(an_act_of(verb, most=0, conclude=0, imply=0, entail=0, infer=0, deduce=0))


def _still_so(told: Sequence[tuple[str, list[Any]]]) -> list[tuple[str, list[Any]]]:
    """``told`` without what was so of somebody before something was done: "The light was off. Ana pressed the switch."."""
    kept: list[tuple[str, list[Any]]] = []
    done = False
    for said, ways in reversed(told):
        plain = [one for way in ways for one in of_whom(way)]
        happened = {what.partition(" ")[0] for way in ways for what in _things_said(way)} & {WAS, DID}
        kept.append((said, [] if done and WAS in happened and ANYBODY not in plain else ways))
        done |= DID in happened and ANYBODY not in plain
    return kept[::-1]


def _where_it_infers(words: Sequence[Word]) -> int | None:
    """Where a question has the verb that asks what is drawn from something: "Does it follow", "Can we conclude". None in "five red,
    followed by four white", where one thing stands behind another, and where the question asks why, or whether it does not."""
    at = next((at for at, one in enumerate(words) if one.pos == "VERB" and _infers(one.root) and (at + 1 == len(words) or words[at + 1].low != "by")), None)
    if at is None or any(one.tag.startswith("W") or one.low in ("not", "n't", "never") for one in words[:at]):
        return None
    return at


def _its_own_conclusion(words: Sequence[Word]) -> int:
    """Where the conclusion begins that the question itself puts, "Does it follow that Tom is an animal?"; nought where it puts none.

    Before 28 December 2026 the last statement was taken for it, so "All cats are animals. Tom is a cat." and that question came to no.
    """
    at = _where_it_infers(words)
    if at is None:
        return 0
    rest = next((place for place in range(at + 1, len(words)) if words[place].pos != "ADV" and words[place].low != ","), len(words))
    if rest == len(words) or words[rest].low in ("?", ".") or words[rest].pos == "ADP":
        return 0
    return rest + 1 if words[rest].low == "that" and rest + 2 < len(words) else rest


def _asks_her_to(words: Sequence[Word]) -> bool:
    """Whether a sentence tells the reader to do something: "Please think it through first."."""
    return next((one.tag == "VB" for one in words if one.pos != "INTJ" and one.low not in (",", "please")), False)


def _whether_it_follows(words: Sequence[Word]) -> dict[str, str] | None:
    """The two answers to a question that asks whether an argument holds; None for any other."""
    from core.language.what_a_word_names import names_a_kind_of

    roots = {one.root for one in words}
    about = [one.root for one in words if one.pos == "NOUN" and any(names_a_kind_of(one.root, kind) for kind in ("argument", "reasoning", "decision"))]
    if about and "valid" in roots | {one.low for one in words}:
        return {"yes": f"The {about[0]} is valid.", "no": f"The {about[0]} is invalid."}
    at = _where_it_infers(words)
    if at is not None and (_its_own_conclusion(words) or words[at].root == "follow" and any(one.root in (*about, "it", "that", "this") for one in words[:at])):
        what = f"The {about[0]}" if about else "It"
        return {"yes": f"Yes. {what} follows.", "no": f"No. {what} does not follow."}
    return None


def _which(clauses: Clauses, words: Sequence[Word], offered: Offered | None, names: Collection[str]) -> Put | None:
    """A question which of the statements offered has to be so, cannot be, or may be."""
    roots = {one.root for one in words} | {one.low for one in words}
    if offered is None or not roots & {"which", "what"} or roots & {"except", "least", "most"}:
        return None
    turned = bool(roots & {"not", "n't", "cannot", "never"}) ^ ("false" in roots)
    if not roots & {"true", "false", "follow"} and not any(one.pos == "VERB" and _infers(one.root) for one in words):
        return None
    loose = bool(roots & {"can", "could", "may", "might"}) and bool(roots & {"true", "false"})
    # "Cannot be true" is what must be false. "Need not be true" and "could be false" ask for what is not forced, and are left.
    kind = CANNOT if turned and ("true" in roots) == loose else MUST if not turned and not loose else MAY if loose and not turned else ""
    return _so_of_them(clauses, kind, offered, names, (words[0].start, words[-1].stop)) if kind else None


def _so_of_them(clauses: Clauses, kind: str, offered: Offered, names: Collection[str], span: tuple[int, int]) -> Put | None:
    """Which of the statements offered is so in the way ``kind`` says, where each of them was read."""
    from core.language.english_grammar import parse

    goals = []
    for option in offered.options:
        document = parse(option.says)
        goals.append(tuple(_stated(clauses, words_of(document, _roots(document), names))) if document is not None else ())
    if not all(goals):
        return None
    answers = {str(at): f"({option.label}) {option.says.rstrip(' .')}." for at, option in enumerate(offered.options, 1)}
    return Put(span, kind, tuple(goals), answers)


def _who(clauses: Clauses, words: Sequence[Word], line: Line | None, offered: Offered | None) -> Put | None:
    """A question which of those in an order something is so of: "Who finished second?", "Which book is the oldest?"."""
    from core.reasoning.said_of_all import put_of

    if line is None or words[0].low not in ("who", "which", "what"):
        return None
    at = 2 if len(words) > 2 and words[1].root == line.kind else 1
    asked = [one for one in clauses.goes(words[at:]) if those_placed([one])]
    if not asked:
        return None
    answers = {}
    for place, (who, shown) in enumerate(line.those.items(), 1):
        option = offered.that_says(who) if offered is not None else None
        if offered is not None and option is None:
            return None
        answers[str(place)] = f"{shown[:1].upper()}{shown[1:]}." if option is None else f"({option.label}) {option.says.rstrip(' .')}."
    return Put((words[0].start, words[-1].stop), MUST, tuple(tuple(put_of(one, who) for one in asked) for who in line.those), answers)


def _put_in_places(put: Plain, line: Line | None) -> bool:
    """Put where each one stands as a place in the order that is asked about. False where there is no one such order."""
    goals = [one for asked in put.asked for ways in asked.goals for one in ways]
    if line is None or not those_placed(goals):
        put.stated, put.premises, put.all_read = _without(put, lambda ways: not those_placed(ways))
        return bool(put.stated) and not those_placed(goals)
    of = next(iter(ends_named(goals)))
    # What puts them in another order is left, and leaves what the rest comes to as it was. What else is told of one of them may have
    # changed how they stand: "Ben overtook Ana."
    others = [ways for ways in put.stated if not those_placed(ways) and set(line.those) & {who for one in ways for who in of_whom(one)}]
    apart = [ways for ways in put.stated if those_placed(ways) and on_one_line(ways, len(line.those), of) is None]
    if apart and any(one.kind == MAY for one in put.asked):
        return False
    put.stated, put.premises, _ = _without(put, lambda ways: ways not in others and ways not in apart)
    put.all_read &= not others
    if not put.stated or on_one_line(goals, len(line.those), of) is None:
        return False
    put.stated = [tuple(on_one_line(ways, len(line.those), of) or ()) for ways in put.stated]
    put.asked = [replace(one, goals=tuple(tuple(on_one_line(ways, len(line.those), of) or ()) for ways in one.goals)) for one in put.asked]
    put.line = list(line.those)
    return True


def _without(put: Plain, kept: Callable[[Any], bool]) -> tuple[list[tuple[Any, ...]], list[str], bool]:
    """The statements of ``put`` that are ``kept``, their words, and whether that is all of them and every one was read."""
    pairs = [(ways, said) for ways, said in zip(put.stated, put.premises, strict=True) if kept(ways)]
    return [ways for ways, _ in pairs], [said for _, said in pairs], put.all_read and len(pairs) == len(put.stated)


def _whether(clauses: Clauses, words: Sequence[Word], told: Sequence[tuple[str, list[Any]]], offered: Offered | None) -> Put | None:
    """A question that a yes or a no answers, about somebody the text named and something it said."""
    from core.cognition.who_is_spoken_of import ASKS

    start, stop = words[0].start, words[-1].stop
    at = _past_what_asks(words)
    if at >= len(words) or words[at].low not in ASKS:
        return None
    known = {who for _, ways in told for claim in ways for who in of_whom(claim)} - {ANYBODY} | set(clauses.line.those if clauses.line else ())
    said = {what for _, ways in told for claim in ways for what in _things_said(claim)}
    verb, rest = words[at], [one for one in words[at + 1:] if one.low != "?"]
    found: dict[int, tuple[list[Any], str]] = {}
    for cut in range(1, len(rest)):
        turned = clauses.claims((*rest[:cut], verb, *rest[cut:]))
        goals = [goal for goal in turned if set(of_whom(goal)) <= known | {ANYBODY} and set(_things_said(goal)) <= said]
        if goals:
            found[cut] = goals, " ".join(one.text for one in rest[:cut])
    if len(found) != 1:
        return None
    goals, whom = found.popitem()[1]
    answers = {"yes": f"Yes, {whom} {verb.low}.", "no": f"No, {whom} {verb.low} not."}
    if offered is not None:
        if any(offered.that_says(one) is None for one in answers):
            return None
        answers = {one: f"{answers[one]} That is option ({option.label})." for one in answers if (option := offered.that_says(one)) is not None}
    return Put((start, stop), WHETHER, (tuple(goals),), answers)


def _of_a_kind(clauses: Clauses, words: Sequence[Word], told: Sequence[tuple[str, list[Any]]], roots: dict[str, str], names: Any) -> Put | None:
    """A question about a whole kind: "Are all robins birds?", "Do snakes have fur?". It is turned into the statement it asks about and
    that is read like any other, since the grammar takes a question's words differently."""
    from core.cognition.who_is_spoken_of import ASKS
    from core.language.english_grammar import parse

    at = _past_what_asks(words)
    if at + 2 >= len(words) or words[at].low not in ASKS:
        return None
    verb, rest = words[at], [one for one in words[at + 1:] if one.low != "?"]
    every = rest[0].low in ("all", "every", "each")
    if not every and rest[0].tag != "NNS" and not (rest[0].pos == "ADJ" and any(one.tag == "NNS" for one in rest[1:3])):
        return None
    said = {what for _, ways in told for claim in ways for what in _things_said(claim)}
    # "Birds fly" is said of birds in general, and there may be some that do not. That is for whoever knows birds.
    if any(claim[0] == "so" and claim[1] != ANYBODY and roots.get(claim[1].lower()) in said for _, ways in told for claim in ways):
        return None
    found = []
    for cut in range(1 + every, len(rest)):
        document = parse(" ".join([*([] if every else ["all"]), *(one.text.lower() if one is rest[0] else one.text for one in rest[:cut]), verb.low, *(one.text for one in rest[cut:])]) + ".")
        turned = clauses.claims(words_of([one for one in document or () if not one.is_punct], roots, names))
        if len(turned) == 1 and turned[0][0] == "every" and set(_things_said(turned[0])) <= said:
            found.append((turned[0], " ".join(one.text for one in rest[:cut])))
    if len(found) != 1:
        return None
    (_, of, then), whom = found[0]
    answers = {"yes": f"Yes, {whom} {verb.low}.", "no": f"No, {whom} {verb.low} not." if not every else f"No, not {whom} {verb.low}.",
               "open": "Not necessarily: what is said does not settle it."}
    return Put((words[0].start, words[-1].stop), OF_THEM_ALL, ((["every", of, then],), (["every", of, ["not", then]],)), answers)


def _past_what_asks(words: Sequence[Word]) -> int:
    """Where the question itself begins, past "Therefore," and the like."""
    at = 0
    while at < len(words) and (words[at].low in (",", ":") or _LEADS_ON.fullmatch(words[at].low)):
        at += 1
    return at


def _things_said(claim: Any) -> Collection[str]:
    kind = claim[0]
    if kind == "so":
        return {claim[2]}
    if kind == "says":
        return _things_said(claim[2])
    parts = claim[1] if kind == "count" else [one for one in claim[1:] if isinstance(one, (list, tuple))]
    return {what for part in parts for what in _things_said(part)}
