"""What can be asked of a text and settled by looking at it, whether an act in a request asks it of the whole text, and which
words the text is to open or to end with.

"Use no commas" asks it of the whole reply. "The first line should have no commas" asks it of a part, "explain why no commas
are used" of nothing, and "avoid commas" turns the act round as "do not use commas" does.

What is shown is taken as the very words to end on only where it has no blank to fill in, and the request is said back whole
only where nothing in the sentence changes it.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from core.language.what_a_word_names import an_act_of, names_a_kind_of

__all__ = [
    "MARKS", "WORDS", "IN_CASE", "ENDS_ON", "OPENS_ON", "CAPITAL", "SMALL", "Demand", "as_plain_text", "OBJECT",
    "HAS_IN_IT", "SAYS_BACK", "TURNS_ROUND", "way_over", "is_wanting", "is_an_act", "is_asked_of_the_text",
    "how_it_ends", "is_a_form", "what_is_said_back",
]

MARKS, WORDS, IN_CASE, ENDS_ON, OPENS_ON = "marks", "words", "words in one case", "ends on", "opens on"
CAPITAL, SMALL = "Lu", "Ll"
OBJECT = frozenset({"dobj", "obj"})
#: The verbs of having something in a text, as the sense of the verb each is met in.
HAS_IN_IT = {"include": 0, "use": 0, "mention": 0, "say": 0, "contain": 0, "write": 0, "add": 0, "have": 0, "put": 0, "limit": 0, "keep": 0}
SAYS_BACK = frozenset({"repeat", "copy"})
_EDGES = " \t\r\n\"'“”‘’*_`"


@dataclass(frozen=True, slots=True)
class Demand:
    """One thing asked of the writing: what kind it is, what is counted or has to stand there, how the request calls it, and
    the fewest and the most there may be."""

    kind: str
    what: str
    called: str
    fewest: int = 0
    most: float = math.inf

    def counts(self, text: str) -> tuple[int, ...]:
        """How often it is there. Counters differ over a capital that stands alone, so both counts are given."""
        if self.kind == MARKS:
            if self.what in (CAPITAL, SMALL):
                return (sum(unicodedata.category(one) == self.what for one in text),)
            return (sum(one in self.what for one in text),)
        if self.kind == WORDS:
            return (len(re.findall(rf"(?<!\w){re.escape(self.what)}(?!\w)", text, re.IGNORECASE)),)
        if self.kind == IN_CASE:
            upper = self.what == CAPITAL
            written = [one for one in re.findall(r"\w+(?:['’-]\w+)*", text) if (one.isupper() if upper else one.islower())]
            return len(written), sum(len(one) > 1 for one in written)
        there = as_plain_text(text).endswith(as_plain_text(self.what)) if self.kind == ENDS_ON else as_plain_text(text).startswith(as_plain_text(self.what))
        return (int(there),)

    def is_kept_by(self, text: str) -> bool:
        return any(self.fewest <= count <= self.most for count in self.counts(text))


def as_plain_text(text: str) -> str:
    return " ".join(text.lower().split()).strip(_EDGES + ".!")


#: The prepositions that say where in a text, and how long or in what way it is written. After any other the act is of some places only.
_WHERE_IN_A_TEXT = frozenset({"in", "within", "throughout", "at", "of", "from", "as", "during", "with", "without", "to", "by", "about", "on"})
#: The verbs that turn round what stands under them, as the sense of the verb each is met in.
TURNS_ROUND = {"avoid": 0, "refrain": 0, "omit": 0, "exclude": 0, "forbid": 0, "forget": 0, "fail": 0}


def way_over(word: Any) -> int:
    """1 where what is asked puts ``word`` in the text, -1 where it keeps it out: "without", "no", "avoid", "never". Two turn back."""
    way = 1
    # "No letter" and "not a single letter"; and for "is capitalized", what it is said of.
    said_of = [child for child in word.children if child.dep_ in ("nsubj", "nsubjpass")] if word.pos_ == "VERB" else []
    if any(child.lower_ == "no" and child.dep_ in ("det", "intj") or child.dep_ == "neg" for one in (word, *said_of) for child in one.children):
        way = -way
    for above in word.ancestors:
        if above.lower_ == "without":
            return -way
        if not is_an_act(above):
            continue
        if any(child.dep_ == "neg" for child in above.children) or any(
                child.dep_ == "nsubj" and any(one.lower_ == "no" for one in child.children) and child != word for child in above.children):
            way = -way
        if an_act_of(above.lemma_.lower(), most=0, **TURNS_ROUND) or above.lower_ == "leave" and any(child.lower_ == "out" for child in above.children):
            way = -way
        if above.dep_ not in ("xcomp", "ccomp", "pcomp", "aux", "auxpass"):
            break
    return way


def is_wanting(verb: Any) -> bool:
    return an_act_of(verb.lemma_.lower(), most=0, want=0, need=0, like=1) is True


def is_an_act(word: Any) -> bool:
    """A verb, or the opening word of an order that is one in her dictionary: "Refrain from using commas" is tagged an adjective, and
    "Answer in capitals" a noun."""
    return word.pos_ in ("VERB", "AUX") or word.dep_ == "ROOT" and word.i == word.sent.start and an_act_of(
        word.lemma_.lower(), most=1, answer=0, **HAS_IN_IT, **TURNS_ROUND) is True


def _is_of_a_part(word: Any) -> bool:
    """Whether what is asked is of a part of the text: "no commas in the title", "the first line should have three question marks"."""
    from core.cognition.how_much_is_allowed import is_a_part_of_the_text

    def is_one(noun: Any) -> bool:
        whole = any(child.lower_ in ("all", "any", "every", "each") for child in noun.children)
        return is_a_part_of_the_text(noun) and noun.lemma_.lower() != "word" and not (whole and way_over(word) < 0)

    for one in (word, *word.ancestors):
        within = [held for child in one.children if child.dep_ == "prep" and child.lower_ in ("in", "into", "within", "of", "for") for held in child.children]
        if any(held.dep_ == "pobj" and is_one(held) for held in within):
            return True
        if is_an_act(one):
            if any(child.dep_ in ("nsubj", "nsubjpass") and child != word and is_one(child) for child in one.children):
                return True
            if one.dep_ in ("relcl", "acl") and is_one(one.head):
                return True
            if one.dep_ not in ("xcomp", "ccomp", "pcomp", "aux", "auxpass"):
                return False
    return False


def is_asked_of_the_text(word: Any, *, of_a_part: bool = False) -> bool:
    """Whether what stands over ``word`` is an order or says what has to be so, and is of the whole text and of no part of it."""
    from core.language.words_a_reply_is_to_hold import is_ordered

    document, sentence = word.doc, word.sent
    if sentence.text.rstrip().endswith("?"):
        opens = sentence.text.split()[:2]
        if len(opens) < 2 or opens[0].lower() not in ("can", "could", "will", "would") or opens[1].lower() != "you":
            return False
    if word.dep_ == "ROOT" and any(child.lower_ == "no" for child in word.children):
        return True
    chain = [word]
    for above in word.ancestors:
        chain.append(above)
        if above.lower_ == "without" and above.i > 0 and document[above.i - 1].text == ",":
            # Set off by a comma it is said of the whole order: "explain why tides turn, without using the word 'moon'".
            chain.append(sentence.root)
            break
    clauses = [*chain, *(child for one in chain if one.pos_ in ("VERB", "AUX") for child in one.children if child.dep_ == "advcl")]
    if any(child.lower_ in ("if", "when", "unless", "whenever") and child.dep_ in ("mark", "advmod") for one in clauses for child in one.children) or any(child.tag_ in ("WRB", "WP") and child.dep_ != "nsubj"
           for one in chain if one.pos_ in ("VERB", "AUX") for child in one.children):
        return False
    acts = [one for one in chain if is_an_act(one)]
    from core.language.a_text_asked_for import can_be_the_text

    if any(one.dep_ in ("relcl", "acl") and one.pos_ == "VERB" and one != word and not can_be_the_text(one.head) and abs(one.head.i - word.i) > 1
           and one.head.pos_ == "NOUN" and one.i < word.i for one in acts):
        return False  # "a talk between two people who try not to use the letter k"
    if any(one.dep_ == "ccomp" and an_act_of(one.head.lemma_.lower(), most=2, say=0, tell=0, explain=0, write=0) for one in acts):
        return False  # "explain that no commas should be used" is what is to be told, and no order for the telling
    if acts and any(child.dep_ == "prep" and child.lower_ not in _WHERE_IN_A_TEXT and "time" not in {one.lemma_.lower() for one in child.children}
                    for child in acts[0].children if child != word and word not in child.subtree):
        return False  # "do not use a comma before a verb", "use capitals for the names"
    if not acts:
        # "No commas, please." has no verb and is an order for all that.
        return any(child.lower_ == "no" for child in word.children) or any(one.lower_ == "without" for one in word.ancestors)
    if any(child.dep_ == "nsubj" and child.morph.get("Person") == ["1"] for child in acts[-1].children) and not is_wanting(acts[-1]):
        return False
    wanted = any(child.dep_ == "nsubj" and child.lower_ == "i" for child in acts[-1].children)
    allowed = way_over(word) < 0 and an_act_of(acts[0].lemma_.lower(), most=0, allow=0, permit=0)  # "no capitals allowed"
    ordered = is_ordered(word) or wanted or allowed or any(one.pos_ not in ("VERB", "AUX") for one in acts)
    return ordered and (of_a_part or not _is_of_a_part(word))


_SAID_BACK = "the request, said back first"


def how_it_ends(document: Any, text: str, quoted: Sequence[tuple[int, int]]) -> list[Demand]:
    """The words the text is to end on: "end with the words 'See you there.'", "finish it with: See you there.", "the very
    last sentence should be 'See you there.'"."""
    from core.cognition.how_much_is_allowed import is_a_part_of_the_text

    found: list[Demand] = []
    shown = [(start, start + 1, end - 1) for start, end in quoted]
    for word in document:
        # What stands after a colon, to the end of its line or on the next that has anything.
        if word.text == ":" and not any(start < word.idx < end for start, end in quoted):
            line = re.compile(r"\s*([^\n]*\w[^\n]*)").match(text, word.idx + 1)
            if line and not any(start <= line.start(1) < end for start, end in quoted):
                shown.append((word.idx, line.start(1), line.end(1)))
    for start, first, last in sorted(shown):
        before = [word for word in document if word.idx < start]
        said = text[first:last].strip()
        if not before or not re.search(r"\w", said) or is_a_form(document, text, first, last):
            continue
        verb = next((word for word in reversed(before[-14:]) if is_an_act(word)), None)
        if verb is None or verb.tag_ == "VBG" or verb.sent != before[-1].sent and before[-1].text != ":" or any(child.dep_ == "neg" for child in verb.children):
            continue
        held = [child for child in verb.children if child.dep_ in (*OBJECT, "nsubj", "nsubjpass")]
        between = {word.lower_ for word in document[verb.i + 1:before[-1].i + 1]}
        act = verb.lemma_.lower()
        its_end = act in ("be", "read") and any(one.lower_ in ("end", "ending", "last", "final") for word in held if word.dep_ == "nsubj" for one in (word, *word.children))
        ends = between & {"with", "on", "by"} and an_act_of(act, most=0, end=0, finish=0, conclude=2) and not any(is_a_part_of_the_text(word) for word in held)
        if (its_end or ends) and is_asked_of_the_text(verb, of_a_part=its_end):
            found.append(Demand(ENDS_ON, said, f'"{said}"', 1, 1))
    return found[-1:]


def is_a_form(document: Any, text: str, start: int, end: int) -> bool:
    """Whether what is shown has a blank to be filled in: one drawn ("Total: [sum]", "Name: ___"), or a name the same
    sentence goes on to say the meaning of ("end with 'My pick is N', where N is the number of the boat")."""
    said = text[start:end]
    if re.search(r"[\[<{(]\s*\w[^\]>})]*[\]>})]|_{2,}|\.{3}|…", said):
        return True
    names = set(re.findall(r"\w+", said))
    for word in document:
        if word.idx <= end:
            continue
        if word.text in (".", "!", "?") or "\n" in word.text:
            return False
        if word.text in names and word.pos_ != "PRON" and word.dep_ in ("nsubj", "nsubjpass", "pobj", "dobj") and not any(child.dep_ in ("det", "poss") for child in word.children):
            return True
    return False


def _is_said_back_as_it_is(act: Any, what: Any, same_again: frozenset[int]) -> bool:
    """Whether nothing said of the act or of its object changes what is said back. "Repeat the question before you answer",
    "word for word" and "without any change" do not; "twice", "but leave out the last word" and "in French" do.
    ``same_again`` is where a noun is said to be done by the same noun, as in "word for word"."""
    whole = {"above", "below", "following", "entire", "whole", "full", "complete", "exact", "same", "original"}
    if any(child.i not in same_again and (child.dep_ == "prep" and not _changes_nothing(child, same_again)
           or child.dep_ in ("amod", "advmod", "nummod") and child.lower_ not in whole) for child in what.children):
        return False
    beside = ("aux", "conj", "nsubj", "dep", "intj", "ccomp", "parataxis")
    return all(child == what or child.i in same_again or child.is_punct or child.is_space or child.dep_ in beside or child.dep_ == "cc" and child.lower_ == "and"
               or _changes_nothing(child, same_again) for child in act.children)


def _changes_nothing(word: Any, same_again: frozenset[int]) -> bool:
    """Whether ``word``, said of a repeating, says only when and where it is done, or that it is exact."""
    under = [one for one in word.subtree if not (one.is_punct or one.is_space)]
    lead = under[0].lower_ if under else ""
    if lead == "without":
        return any(names_a_kind_of(one.lemma_.lower(), "change") or an_act_of(one.lemma_.lower(), most=2, change=0) for one in under)
    if lead in ("at", "in", "from"):
        return any(one.dep_ == "pobj" and names_a_kind_of(one.lemma_.lower(), "beginning") and any(child.dep_ == "det" for child in one.children) for one in under)
    if lead == "as":
        return any(one.lemma_ == "be" for one in under)
    return all(one.i in same_again for one in under) or lead in ("first", "then", "before", "after", "again", "just", "above", "below", "exactly", "verbatim")


def what_is_said_back(document: Any, text: str, added: Sequence[int]) -> list[Demand]:
    """The part of the request the reply is to say back before anything else: "First repeat the question above word for word"."""
    for sentence in document.sents:
        act = next((word for word in sentence if word.pos_ == "VERB" and word.lemma_.lower() in SAYS_BACK
                    and not any(child.dep_ in ("neg", "nsubj", "nsubjpass") and child.lower_ not in ("us", "'s", "’s") for child in word.children) and word.tag_ in ("VB", "VBP")), None)
        if act is None:
            continue
        same_again = frozenset(at for word in sentence[1:-1] if word.lower_ in ("for", "by") and document[word.i - 1].lemma_ == document[word.i + 1].lemma_
                               for at in (word.i - 1, word.i, word.i + 1))
        what = next((child for child in act.children if child.dep_ in OBJECT), None)
        if what is not None and what.i in same_again:  # "the request word for word", where the first "word" is taken for the object
            what = next((child for child in what.children if child.dep_ == "compound"), None)
        if what is None or not (what.lower_ == "it" or names_a_kind_of(what.lemma_.lower(), "message") or names_a_kind_of(what.lemma_.lower(), "string_of_words")):
            continue
        if not _is_said_back_as_it_is(act, what, same_again):
            continue
        said = {word.lower_ for word in sentence}
        after = next((one for one in document.sents if one.start == sentence.end), ())
        if not (said | {word.lower_ for word in after}) & {"first", "before", "beginning", "start"}:
            continue
        told = sentence
        for later in document.sents:  # "Do not say a word before repeating it", on the next line, is said of the repeating too
            if later.start >= told.end and any(word.lemma_.lower() == act.lemma_.lower() for word in later):
                told = later
            elif later.start >= told.end:
                break
        line_ends = text.find("\n", told.end_char - 1)
        ahead, behind = (_as_written(text, added, *part).strip() for part in ((0, sentence.start_char), (line_ends if line_ends >= 0 else len(text), len(text))))
        below = bool(said & {"below", "following"})
        asked = behind if below or not ahead else ahead
        if asked and len(asked.split()) > 2:
            return [Demand(OPENS_ON, asked, _SAID_BACK, 1, 1)]
    return []


def _as_written(text: str, added: Sequence[int], start: int, end: int) -> str:
    return "".join(one for at, one in enumerate(text[start:end], start) if at not in added)
