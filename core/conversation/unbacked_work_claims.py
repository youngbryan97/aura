"""Separate prose promises from execution and durable work admission."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from core.conversation.a_piece_asked_for import BLOCK, the_piece_asked_for
from core.conversation.on_page_calculation import (
    checked_arithmetic_step,
    introduces_equation,
    says_something_in_words,
)
from core.conversation.request_coverage import markdown_fences, protected_reply_material
from core.conversation.response_surface_checks import _BOXED_ANSWER_RE
from core.language.the_place_for_the_answer import answer_in_its_place
from core.runtime.structured_input import literal_sentence_segments

_SELF_COMPUTATION = re.compile(
    r"\b(?:my\s+(?:arithmetic|computations?|numerical calculations?|(?:hard\s+)?(?:limit|ceiling))"
    r"|(?:the\s+)?(?:largest|biggest)\s+(?:number|integer)\s+i\s+can"
    r"|i\s+use\s+(?:only\s+)?(?:standard\s+)?(?:64.bit|double.precision))\b",
    re.IGNORECASE,
)
_BINARY64 = re.compile(r"\b(?:binary64|ieee\s*754|double(?:[- ]precision)?|float64|1\.79|10\^308)\b", re.IGNORECASE)
_BLOCK_START = re.compile(r"\n(?:[ \t]*\n|(?=[ \t]*(?:[-+*]|[1-9]\d*[.)]|#{1,6})[ \t]+))")
_INLINE_CODE = re.compile(r"(?<!`)(?P<fence>`+)(?!`)[^\n]*?(?<!`)(?P=fence)(?!`)")


@dataclass(frozen=True, slots=True)
class UnbackedWorkClaim:
    sentence: str
    reason: str
    code: str
    start: int
    end: int

    def said(self) -> str:
        return self.reason


_FICTION = {"story", "scene", "monologue", "dialogue"}


def _says_who_is_who(sentence: Any) -> bool:
    """"You're the detective", "I'll be the thief": the parts in a role-play, with nothing asked and nothing done."""
    return (sentence.root.lemma_ == "be" and not any(word.pos_ == "VERB" or word.text == "?" for word in sentence)
            and any(word.dep_ == "nsubj" and word.morph.get("Person") in (["1"], ["2"]) for word in sentence.root.children))


def requests_authored_dialogue(user_message: str) -> bool:
    """Only a direct request for one piece can lend a character the whole reply.

    A quotation, suggestion or second act cannot transfer that character's
    voice to a claim of actual work or past speech.
    """
    if not user_message or len(user_message) > 4096 or not re.search(
        r"\b(?:roleplay|write|compose|draft)\b", user_message, re.I,
    ):
        return False
    from core.language.action_authority import action_source
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import (
        denied_predicates,
        directed_predicates,
        named_direct_results,
        requested_predicates,
    )

    text = user_message.strip()
    document = parse(text)
    if document is None or not (sentences := tuple(document.sents)):
        return False
    root = sentences[0].root
    if len(sentences) > 1:
        if not re.fullmatch(r"let['’]s\s+roleplay[.!]?", sentences[0].text.strip(), re.I) or not all(map(_says_who_is_who, sentences[1:])):
            return False
        text = sentences[0].text.strip()
        document = parse(text)
        if document is None:
            return False
        root = next(iter(document.sents)).root
    if not action_source(text).allows(root.idx, root.idx + len(root.text)) or denied_predicates(document):
        return False
    # Account for every predicate. A relative describing a character
    # belongs to the story. A second verb with an unknown attachment
    # ("write a monologue then send it") has no such evidence.
    for word in document:
        if word == root or word.pos_ not in {"VERB", "AUX"} or word.dep_ in {"aux", "auxpass"}:
            continue
        if word.dep_ in {"acl", "relcl"} and word.head.pos_ in {"NOUN", "PROPN"}:
            continue
        return False
    # The grammar also reads an initial bare "Roleplay as ..." as a noun.
    if root.lower_ == "roleplay" and root.pos_ == "NOUN":
        return (root.idx == 0 and len(document) > 2 and document[1].lower_ == "as"
                and not any(token.pos_ in {"VERB", "AUX"} for token in document))
    if directed_predicates(document) != {root.i} or requested_predicates(document) != {root.i}:
        return False
    if root.lemma_.lower() == "roleplay":
        return True
    if root.lemma_.lower() == "let":
        return bool(re.fullmatch(r"let['’]s\s+roleplay[.!]?", text, re.I))
    objects = named_direct_results(text, {"write", "compose", "draft"}, only_one_act=True)
    return bool(objects and objects <= _FICTION)


def _prose_sentences(part: str) -> tuple[str, ...]:
    """Find sentence boundaries outside inline code, keeping the literal operands."""
    if "`" not in part:
        return literal_sentence_segments(part)
    masked = _INLINE_CODE.sub(lambda match: "x" * len(match[0]), part)
    cursor = 0
    sentences = []
    for sentence in literal_sentence_segments(masked):
        start = masked.index(sentence, cursor)
        cursor = start + len(sentence)
        sentences.append(part[start:cursor])
    return tuple(sentences)


#: A row of a table on a line of its own.
_TABLE_ROW = re.compile(r"^[ \t]*\|[^\n]*\|[ \t]*$", re.MULTILINE)
#: The title of a part, as Markdown marks one or as a line all in bold.
_HEADING = re.compile(r"[ \t]{0,3}(?:#{1,6}[ \t]+\S|\*\*[^*\n]+\*\*:?[ \t]*$)", re.MULTILINE)


def _is_set_as_a_title(line: str) -> bool:
    """Whether a line has the capitals of a title and no full stop: "2. Setting the Table", "<<Reading the Tides>>".

    What a title leaves in small letters is only what joins its words, so the words with a meaning of their own are told
    by her grammar. 21 December 2026: 7 of 416 published replies lost their titles as work announced and not done.
    """
    from core.language.english_grammar import parse

    title = re.sub(r"^[\W\d_]+|[\W_]+$", "", line)
    if line.rstrip(" *_`").endswith((".", ",", ";")) or len(re.findall(r"\b[A-Z][a-z]", title)) < 2:
        return False
    read = parse(title)
    return read is not None and not any(
        word.is_alpha and word.text.islower() and word.pos_ in ("NOUN", "PROPN", "VERB", "ADJ", "ADV") for word in read)


def _labels_reckoning(opening: str) -> bool:
    """Whether the opening is a label over some reckoning on the page: "Subtracting the first equation from the second",
    "We are adding two numbers in base 13".

    A label promises nothing. "I'll", "I'm" and "let me" do, and are never read here. Every verb has to be one that can be done with quantities
    alone, read with its particle, and all it speaks of has to be something a calculation can hold. "Emailing the report" fails on
    both, and so does a word the dictionary does not have. Read from her grammar and WordNet.
    """
    from core.conversation.escaped_controls import drawn_maths_spans
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import can_be_in_a_sum, can_be_reckoning

    for start, end in reversed(drawn_maths_spans(opening)):
        opening = opening[:start] + "5" + opening[end:]
    said = parse(re.sub(r"[*_`]+", "", opening))
    if said is None or any(word.tag_ == "MD" or word.lower_ in ("i", "me") or word.lemma_.lower() in ("let", "go") for word in said):
        return False
    acts = [" ".join([word.lemma_, *(child.lower_ for child in word.children if child.dep_ == "prt")]) for word in said if word.pos_ == "VERB"]
    named = [word.lemma_ for word in said if word.pos_ in ("NOUN", "PROPN") and word.dep_ not in ("compound", "poss", "nmod")]
    somebody = any(word.pos_ == "PRON" and word.morph.get("Person") == ["2"] or word.morph.get("Gender") in (["Masc"], ["Fem"]) for word in said)
    return bool(acts) and not somebody and all(map(can_be_reckoning, acts)) and all(map(can_be_in_a_sum, named))


def _names_of_her_abilities() -> frozenset[str]:
    """Every word in the names of what she can do, from her own register of it: "web" and "search" of "web_search". Empty
    where the register cannot be read."""
    from core.container import ServiceContainer

    skills = getattr(ServiceContainer.get("capability_engine", default=None), "skills", None) or {}
    return frozenset(word for name in skills for word in str(name).lower().split("_") if len(word) > 1)


#: What a page of working does not point to: an address, a path, a command.
_POINTS_OFF_THE_PAGE = re.compile(r"`|@|://|[~/]\w+/|\.\w{2,4}\b")


def _speaks_only_of_the_page(sentence: str, page: str) -> bool:
    """Whether all the sentence speaks of is on the page: "Let me evaluate the options", "Dividing by 3: x + y = 1".

    Every noun in it is one the request or the rest of the reply has, or something a calculation can hold, and it has one
    or a formula. It speaks to nobody, quotes nothing, points to nothing elsewhere, and no noun in it belongs to the name of something she
    can do. "I'll search the web for it" fails on that last one even where the question is about the web. Where her register
    cannot be read nothing passes.
    """
    from core.conversation.escaped_controls import maths_blocks
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans
    from core.language.what_a_word_names import can_be_in_a_sum

    abilities = _names_of_her_abilities()
    plain = sentence
    for start, end in reversed(maths_blocks(plain)):
        plain = f"{plain[:start]}5{plain[end:]}"
    off_the_page = not abilities or _POINTS_OFF_THE_PAGE.search(plain) or quotation_spans(sentence)
    said = None if off_the_page else parse(re.sub(r"[*_]+", "", plain))
    if said is None or any(word.pos_ == "PRON" and (word.morph.get("Person") == ["2"] or word.morph.get("Gender") in (["Masc"], ["Fem"]))
                           for word in said):
        return False
    there = set(re.findall(r"[^\W\d_]+", page.lower()))
    named = [word for word in said if word.is_alpha and word.pos_ in ("NOUN", "PROPN")]
    return bool(named or plain != sentence or "=" in sentence) and all(
        word.lemma_.lower() not in abilities and (
            not there.isdisjoint((word.lower_, word.lemma_.lower(), f"{word.lemma_.lower()}s"))
            or word.pos_ == "NOUN" and can_be_in_a_sum(word.lemma_)) for word in named)


def _announces_nothing(draft: str, start: int, end: int, maths: tuple[tuple[int, int], ...]) -> bool:
    """Whether what stands at ``start`` is a part of the page and no announcement: an equation, or the title of a
    section that has its section under it.

    LIVE 21 December 2026 "A = LW = L(100-L)" was taken out of a worked answer as work never done, and of 400 finished
    answers to closed questions 25 lost a line this way, "# Finding the Remainder" among them. One long answer the same
    day lost six of its titles, "**Checking all options:**" the last of them. A title over nothing, or
    over a block of commands, is still read as what it says. So is a step that ends on a colon: "I'll solve:" with the
    equation after it has not solved it.
    """
    if any(low <= start and end <= high for low, high in maths):
        return True
    line = draft.rfind("\n", 0, start) + 1
    if not _HEADING.match(draft, line) and not _is_set_as_a_title(draft[line:].split("\n", 1)[0]):
        return False
    # Headings can name a calculation. An explicit first-person
    # commitment in a heading still requires evidence of that action.
    from core.epistemics.acts_she_claims import acts_she_announces
    from core.language.typography import fold_typography

    title = fold_typography(draft[line:].split("\n", 1)[0].strip(" \t#*_"))
    if acts_she_announces(title):
        return False
    under = [text for text in draft[start:].splitlines()[1:] if text.strip()]
    section = next((text.lstrip() for text in under if not _HEADING.match(text)), "")
    return bool(section) and not section.startswith(("```", "~~~"))


def _without(text: str, spans: tuple[tuple[int, int], ...]) -> str:
    for start, end in reversed(spans):
        text = f"{text[:start]} {text[end:]}"
    return text


def _is_worked_in_mathematics(draft: str, start: int, end: int, maths: tuple[tuple[int, int], ...]) -> bool:
    """Whether the sentence leads into mathematics, after its colon or in the block under it, and the reply goes on from there.

    "I'll write both equations in standard form:" with the equations under it has done what it says. LIVE 22 December 2026 that
    line, and "Substituting $a = 23/2$ back into Equation 2:", were taken out of a right answer. With nothing after the
    mathematics, "I'll solve this: $x^2 - 5x + 6 = 0$" has solved nothing.
    """
    inside = [(low, high) for low, high in maths if start <= low < end]
    colon = next((at for at in range(start, end) if draft[at] == ":" and not any(low <= at < high for low, high in inside)), None)
    after = [(low, high) for low, high in inside if colon is not None and low > colon]
    if not after:
        rest = draft[end:]
        if colon is None and not re.match(r"[ \t*_]*(?:\n|$)", rest):
            return False
        under = BLOCK.search(rest)
        if under is None or under[0].startswith(("```", "~~~")):
            return False
        after = [(low, high) for low, high in maths if low < end + under.end() and end + under.start() < high]
    if not after:
        return False
    first, last = min(after)
    if not draft[max(last, end):].strip(" \n*_|"):
        return False
    opening = draft[start:colon if colon is not None else end]
    return _labels_reckoning(opening) or introduces_equation(opening, draft[first:last])


def only_titles_are_left(written: str, left: str) -> bool:
    """Whether something was taken out of what she wrote, and nothing but its titles stands now.

    LIVE 25 December 2026, on a question of the scored run: "# Finding the leak", then a sentence that only said she would look
    into it, and there her model ended. The sentence was rightly taken out. The title was taken for a reply, so her turn was not
    asked again, and nothing was sent."""
    lines = [line for line in left.splitlines() if line.strip()]
    return left.strip() != written.strip() and bool(lines) and all(_HEADING.match(line) for line in lines)


def _words_of(text: str) -> str:
    return " " + " ".join(re.findall(r"\w+(?:'\w+)*", text.replace("\u2019", "'").lower())) + " "


def _was_given_to_say(sentence: str, user_message: str) -> bool:
    """Whether the request holds the sentence between quotation marks: "write 'I will water the ferns.' ten times". LIVE 23
    December 2026 each of the ten was taken out as a promise, three tries running, and nothing was sent."""
    from core.language.typography import quotation_spans

    said = _words_of(re.sub(r"^\s*(?:\d{1,3}[.)]|[-*+])\s+", "", sentence))
    return any(said in _words_of(user_message[start:end]) for start, end in quotation_spans(user_message))


def _hers_beside_the_piece(
    draft: str, claims: list[UnbackedWorkClaim], sentences: list[int], user_message: str,
) -> list[UnbackedWorkClaim]:
    """The announcements that are her own, where she was asked for a piece of writing: the "I" of a letter is whoever signs it.

    An opening or a closing that only announces is hers too, and a reply that is half announcements or more has no piece in it.
    """
    claims = [claim for claim in claims
              if claim.code != "unbacked_execution_promise" or not _was_given_to_say(claim.sentence, user_message)]
    promises = [claim for claim in claims if claim.code == "unbacked_execution_promise"]
    if not promises or 2 * len(promises) >= len(sentences):
        return claims
    piece = the_piece_asked_for(draft, user_message)
    if piece is None:
        return claims

    def only_announces(start: int, end: int) -> bool:
        return sum(start <= one < end for one in sentences) == sum(start <= one.start < end for one in promises)

    return [claim for claim in claims if claim not in promises or piece.is_beside(claim.start, claim.sentence, only_announces)]


def unbacked_work_claims(draft: str, *, user_message: str = "") -> tuple[UnbackedWorkClaim, ...]:
    """Find explicit execution promises and a false system-wide numeric limit.

    The ordinary reply generator cannot admit work by describing it. Actual
    execution and pending work use their own typed results and delivery paths.
    This check only reads an authored draft. It never runs or queues anything.
    """
    if requests_authored_dialogue(user_message):
        return ()
    from core.conversation.escaped_controls import drawn_maths_spans
    from core.epistemics.acts_she_claims import acts_she_announces
    from core.language.typography import fold_typography

    protected = protected_reply_material(draft)
    maths = drawn_maths_spans(draft)
    spans = []
    start = 0
    for block in markdown_fences(draft):
        spans.append((start, block.start))
        start = block.end
    spans.append((start, len(draft)))
    claims: list[UnbackedWorkClaim] = []
    said: list[int] = []
    for begin, end in spans:
        offset = begin
        sentences = (
            sentence for part in _BLOCK_START.split(draft[begin:end])
            for sentence in _prose_sentences(part)
        )
        for sentence in sentences:
            start = draft.find(sentence, offset, end)
            if start < 0:
                continue
            offset = start + len(sentence)
            if protected(start, offset) or sentence.endswith("?"):
                continue
            if sentence.lstrip().startswith(">"):
                continue
            said.append(start)
            # An equation set on its own is a block, and any equation is one piece. So is a table. The sentence before one ends
            # where it begins, so taking the sentence out leaves the equation or the table whole.
            ends = next((low for low, high in maths if start < low < offset
                         and (offset < high or draft.startswith(("$$", "\\["), low))), offset)
            table = _TABLE_ROW.search(draft, start, ends)
            ends = table.start() if table is not None and table.start() > start else ends
            sentence = draft[start:ends].rstrip()
            spoken = re.sub(r"^[\s*_#-]+", "", sentence)
            if not says_something_in_words(_without(spoken, drawn_maths_spans(spoken))):
                continue
            # With the answer in its box, "Substituting $q = 47$, $t = \boxed{12}$" is no work still to come. LIVE 23 December
            # 2026, before MATH-500: 16 of 1,500 published solutions lost the line their answer was in. "I'll" is a promise still.
            if (acts_she_announces(fold_typography(spoken), include_progress=not _BOXED_ANSWER_RE.search(sentence))
                    and not _announces_nothing(draft, start, start + len(sentence), maths)
                    and not checked_arithmetic_step(sentence)
                    and not _is_worked_in_mathematics(draft, start, start + len(sentence), maths)):
                claims.append(UnbackedWorkClaim(
                    sentence, "An authored announcement carries no admitted operation or pending job.",
                    "unbacked_execution_promise", start, start + len(sentence),
                ))
            elif (_SELF_COMPUTATION.search(spoken) and _BINARY64.search(spoken)
                  and not re.search(r"\b(?:if|does not|doesn['’]t|is not|isn['’]t|is limited to the)\b", spoken, re.IGNORECASE)):
                claims.append(UnbackedWorkClaim(
                    sentence, "The exact arithmetic backend uses integers and rationals. A binary64 limit only describes that floating-point format.",
                    "unsupported_arithmetic_limit", start, start + len(sentence),
                ))
    # Work on the page whose answer stands below it, where the request said to put one, is not still to come. 24 December 2026:
    # 30 of 60 of her model's answers lost a line of the working that led to the answer ("Dividing by 3: x + y = 1"), and 76 of
    # 1,875 published solutions did.
    answered = answer_in_its_place(user_message, draft)
    if answered is not None:
        claims = [claim for claim in claims if claim.code != "unbacked_execution_promise" or claim.start > answered
                  or not _speaks_only_of_the_page(claim.sentence, f"{user_message}\n{draft[claim.end:]}")]
    return tuple(_hers_beside_the_piece(draft, claims, said, user_message))
