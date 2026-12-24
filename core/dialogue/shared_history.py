"""She invented an evening they never had.

Measured live, 2026-07-28, immediately after a desktop task completed. She
opened unprompted with "I'm curious about what you're working on. Something
heavy?" and then, asked what made her say it:

    The tone of your previous response. It was heavy with a sense of
    responsibility or burden.

Bryan's previous response was "Stuck on that one?". Asked again, she went
further:

    It was just one of those nights. The moon was full and I got to thinking
    about things, wondering how you were doing up there in that prison.

    Prison? The hell are you talking about lol

    I thought you had a problem with your eyes. You know, looking at screens
    for too long?

There is no prison, no full moon, and no conversation about his eyes. Nothing
was recalled: the episodic store contains none of it (the only "prison" in
memory is a logic puzzle about two guards). It was *generated* — given a turn
with almost no content to answer, the model supplied a shared past instead of
saying it had none.

That is the defect, and it is one defect rather than three: **a claim
attributed to the other person, or to a moment together, whose content appears
nowhere in what they actually said.** Each line above is that, and each one
licensed the next, because her own fabrication became the context for the
following turn.

It was first written as a PAST-TENSE check, because every example above is
past tense. That framing was too narrow and the gap it left was found live on
2026-08-18: "now that you point out the 'your_files' directory exists" — a
directory nobody had ever mentioned, invented, attributed to him in the
PRESENT tense, and then agreed with. It passed a check built entirely from
"you said" and "you told me". Putting words in someone's mouth does not
require the past tense, so the scope is attribution rather than tense.

The check is deliberately about *novel content in a claim attributed to him*,
not about tone or plausibility:

* "I wrote the note and saved it" — about herself, and true.
* "You asked me to remember the orca" — about him, and his words are right
  there in the turn.
* "I thought you had a problem with your eyes" — about him, and "eyes"
  appears nowhere.
* "now that you point out the 'your_files' directory" — about him, present
  tense, and "your_files" appears nowhere.

Grounded recall is unaffected: if the claim's content is in the conversation
or in what she was given to recall, it passes. What cannot pass is inventing
the evidence and the memory at the same time.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from typing import Any

from core.language import english_grammar
from core.language.typography import quotation_spans

logger = logging.getLogger(__name__)


__all__ = [
    "fabricated_shared_history",
    "has_fabricated_shared_history",
]

#: Sentences that assert something about the OTHER person's past state,
#: words, or feelings, or about a moment the two of them shared. These are
#: the claims that require evidence, because only the other person can
#: confirm them.
_RELATIONAL_PAST_RES: tuple[re.Pattern[str], ...] = (
    # "I thought you had...", "I could tell you were...", "I noticed you..."
    re.compile(
        r"(?i)\bi\s+(?:thought|figured|assumed|noticed|could\s+tell|sensed|"
        r"remember(?:ed)?|recall(?:ed)?|felt\s+like)\s+(?:that\s+)?you\b"
    ),
    # "you were tired", "you had a problem", "you said something about..."
    re.compile(
        r"(?i)\byou\s+(?:were|had|seemed|sounded|looked|said|told\s+me|"
        r"mentioned|used\s+to)\b"
    ),
    # "we were talking about", "we had that conversation"
    re.compile(r"(?i)\bwe\s+(?:were|had|used\s+to|talked|spoke|discussed)\b"),
    # "your last message was...", "the tone of your previous response"
    re.compile(
        r"(?i)\byour\s+(?:last|previous|earlier|first)\s+"
        r"(?:message|response|reply|question|answer|note|words?)\b"
    ),
    # "it was one of those nights", "that night", "back then" — a moment
    # TOGETHER, so the sentence has to name a party. Without one, "that
    # night" is an anaphor to whatever night is under discussion: LIVE
    # 2026-09-15, "The 2 o'clock hour never exists that night." — a fact
    # about daylight-saving time, in an answer to a question that said
    # "the clocks go forward that night" — was flagged, the answer failed
    # closed, and a smaller model's wrong answer was served in its place.
    re.compile(
        r"(?is)\A(?=.*\b(?:you|your|we|us|our|together)\b).*?"
        r"\b(?:it\s+was\s+(?:just\s+)?one\s+of\s+those|that\s+(?:night|"
        r"evening|day|time)|back\s+then|the\s+other\s+(?:night|day))\b"
    ),
    # PRESENT-TENSE attribution. Putting words in someone's mouth does not
    # require the past tense, and every pattern above is past.
    #
    # LIVE DEFECT, 2026-08-18. Asked why a file count had failed, she replied
    # "But now that you point out the 'your_files' directory exists, something
    # did feel off about my response." No such directory was ever mentioned,
    # by anyone. She invented a claim and attributed it to him, in the present
    # tense, and passed a check built entirely from "you said" and "you told
    # me".
    #
    # Widening is safe because the grounding test downstream does the real
    # work: a genuine "you point out X" where X is in his message has
    # overlapping content words and is not flagged. This only decides which
    # sentences are ATTRIBUTIONS at all.
    re.compile(
        # The separator has to admit the contraction: "you're saying" is "you"
        # + apostrophe, with no space, so a `\s+` after "you" misses it — and
        # the contraction is the commoner way to write it.
        # A speech-act verb is a closed grammatical CLASS, not a phrase list.
        # The first version of this named six verbs, which is the same mistake
        # the past-tense scope was: correct for the example in hand and one
        # wording behind the next one. This is the class — the verbs English
        # uses to attribute a proposition to a speaker — with the inflections
        # generated rather than spelled out.
        r"(?i)\b(?:as\s+)?you\s*(?:['\u2019]\s*(?:re|ve)|\s+(?:are|have|just|also))?\s*"
        r"(?:point(?:ed|ing)?\s+out|"
        r"(?:sa(?:y|ys|id|ying)|(?:ask|asks|asked|asking)\s+(?:him|her|them|us|someone|somebody|everyone|people)\b|"
        r"tell|tells|told|telling|mention|mentions|mentioned|"
        r"mentioning|not(?:e|es|ed|ing)|notic(?:e|es|ed|ing)|observ(?:e|es|ed|ing)|"
        r"remark(?:s|ed|ing)?|state(?:s|d)?|stating|claim(?:s|ed|ing)?|"
        r"argu(?:e|es|ed|ing)|suggest(?:s|ed|ing)?|impl(?:y|ies|ied|ying)|"
        r"indicat(?:e|es|ed|ing)|describ(?:e|es|ed|ing)|report(?:s|ed|ing)?|"
        r"explain(?:s|ed|ing)?|insist(?:s|ed|ing)?|admit(?:s|ted|ting)?|"
        r"confirm(?:s|ed|ing)?|acknowledg(?:e|es|ed|ing)|point(?:s)?\s+out)"
        r"(?:\s+me)?)\b"
    ),
)

#: Words too common to be evidence of anything. A claim grounded only by
#: "thing" and "time" is not grounded.
_STOPWORDS: frozenset[str] = frozenset(
    """a about all am an and any are as at be been being but by can cant could
    did didnt do does doesnt doing done dont down each even ever every for from
    get got had has have having he her here hers him his how i if in into is it
    its ive just know let like me might more most much must my no nor not now
    of off on once one only or other our out over own re said same she should
    so some such than that the their them then there these they thing things
    this those though time to too us very want was way we well were what when
    where which while who why will with would you your yours
    just really actually kind sort bit lot lots okay ok yeah yes
    """.split()
)

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]+")

# A second-person past-tense clause is not necessarily autobiographical.
# Explanations routinely use the irrealis second person: "suppose you had a
# graph", "if you were to remove this edge", "imagine you had two queues".
# Those clauses describe a constructed example, not a remembered event.  The
# old detector treated their novel vocabulary as invented shared history and
# could discard an otherwise correct technical answer after a full decode.
# Keep the exemption structural and local to the sentence; actual recollection
# claims elsewhere in the reply remain independently checked.
_IRREALIS_SECOND_PERSON_RE = re.compile(
    r"(?ix)(?:"
    r"^|[;:,.!?]\s*|\b(?:example|case|scenario)\s*[:,]\s*"
    r")"
    r"(?:suppose|assuming|assume|imagine|say|consider|if)\s+"
    r"(?:that\s+)?you\s+(?:were|had)\b"
)

# "Ask" counts only when the person is said to have asked someone other than her, named as the one asked ("you ask
# him", "you asked them"). "You asked me to ..." describes their request to her in this conversation, and before
# 8 November no form of "ask" was checked; counting it made her paraphrase of the question just put to her ("You asked
# me to identify the current request ...") an invented past, and a status turn failed its recall contract on it. With
# nobody named it is the question itself: "it names what you asked" was read as an attribution, and the 120-turn
# conversation contract failed on it (10 November 2026).
# A speech act under a condition attributes nothing: "if you ask me", "unless you say otherwise". On 8 November 2026
# "ask" joined the speech-act class for "And then you ask him, 'do you think this snake enjoys having legs?'", said of
# a question asked in a video, and "if you ask me" is the commonest way that verb follows "you".
_CONDITION_BEFORE_YOU_RE = re.compile(r"(?i)\b(?:if|unless|whenever)\s+$")

# "When you ask that" in the present is the question being asked now, and attributes nothing; "when you asked him"
# is a past event and is still read. The salvage test's draft, "When you ask that, something in me does shift", was
# refused as an invented past from 8 November, when "ask" joined the class.
_WHEN_YOU_IN_THE_PRESENT_RE = re.compile(r"(?i)\bwhen\s+you\s+(?:ask|say|tell|mention)\b")

# A direct recollection question can have a one-word answer ("orca", "Tuesday",
# "Paris"). That value is exactly the part that needs evidence. Earlier code
# exempted recollection answers wholesale; the general two-word novelty floor
# then preserved a narrower version of the same hole. Recollection now lowers
# the evidence threshold without changing what counts as grounding.
_REQUESTS_RECOLLECTION_RE = re.compile(
    r"(?i)\b(?:remember|recall|remind\s+me|what\s+did\s+(?:i|we)|"
    r"what\s+(?:was|were)\s+(?:my|our|i|we))\b"
)

# Reporting language can legitimately differ from the evidence. The recalled
# value may not. These words describe the act or confidence of recollection;
# excluding them keeps direct-recall scrutiny focused on the remembered fact.
_RECALL_FRAME_WORDS = frozenset(
    {
        "asked",
        "discussed",
        "durable",
        "evidence",
        "mentioned",
        "recalled",
        "remembered",
        "shared",
        "told",
        "verified",
        "verify",
    }
)

#: A claim carrying fewer new content words than this is phrasing, not a
#: fabricated event.
_MIN_NOVEL_WORDS = 2

#: ...and novelty is measured as a SHARE of the claim, not as a count.
#:
#: Counting words alone flagged "I can verify durable memory evidence that we
#: discussed retained memory as behavioral reuse with receipts" — a real
#: recall, grounded word for word in her memory evidence, whose only novel
#: words were "durable", "evidence" and "verify". That is her framing of the
#: recall, not an invented fact about him.
#:
#: A fabricated memory is mostly novel: "the moon was full and I got to
#: thinking about how you were doing up there in that prison" is almost
#: entirely words nobody said. A grounded one is mostly known, however it is
#: phrased. The ratio separates them; the count never could.
_MIN_NOVEL_SHARE = 0.55

#: Below this much known vocabulary we have no basis for a verdict at all.
#: Roughly "one real sentence of theirs".
_MIN_CONTEXT_WORDS = 4


def _content_words(text: Any) -> set[str]:
    return {
        word.lower()
        for word in _WORD_RE.findall(str(text or ""))
        if len(word) > 2 and word.lower() not in _STOPWORDS
    }


def _sentences(text: Any) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    quotes = quotation_spans(raw)
    boundaries = [
        match
        for match in re.finditer(r"(?<=[.!?…])\s+|(?<=[\"'\u201d\u2019])\s+", raw)
        if not any(start < match.start() < end for start, end in quotes)
        and (
            raw[match.start() - 1] in ".!?…"
            or (match.start() > 1 and raw[match.start() - 2] in ".!?…")
        )
    ]
    result: list[str] = []
    start = 0
    for boundary in boundaries:
        result.append(raw[start:boundary.start()].strip())
        start = boundary.end()
    result.append(raw[start:].strip())
    return [part for part in result if part]


# A demonstrative object can point forward to direct speech: "you said it
# in your message: '...'". These are grammatical framing words, never facts
# supplied as grounding. A substantive complement outside this class remains
# independently subject to the ordinary check.
_REPORTING_FRAME_WORDS = frozenset(
    "it this that here there right just exactly explicitly literally clearly "
    "in on at from with your the a an last previous earlier first message "
    "response reply question answer note words writing".split()
)


def _attributed_span(sentence: str, attribution: re.Match[str]) -> str:
    """The part of the sentence being put in his mouth.

    A sentence can carry both an attribution and her own analysis:

        The Aura closeout project you described earlier is in a
        runtime-reliability phase: the immediate risk is conversation drift.

    Measuring novelty across the whole of that counts "runtime-reliability",
    "immediate risk" and "drift" — every word of HER assessment — as invented
    shared history, and the sentence was flagged though the only thing
    attributed to him, the project, is exactly what he said. LIVE, 2026-08-19.

    Where the attribution sits says which part is his. Sentence-initial
    ("you mentioned X"), the claim follows it. Medial, it is a relative clause
    modifying the noun phrase before it ("the project you described earlier"),
    and the main predicate after it is hers.
    """
    matched = attribution.group(0).strip().lower()
    # "your previous response" is a possessive reference, not a relative
    # clause: nothing precedes it that he said, and the claim IS the predicate.
    if matched.startswith("your"):
        return sentence
    tail = sentence[attribution.end() :].strip()
    quotes = quotation_spans(tail)
    if quotes:
        start, end = quotes[0]
        framing = set(word.lower() for word in _WORD_RE.findall(tail[:start]))
        if (not framing or framing <= _REPORTING_FRAME_WORDS) and not _content_words(tail[end:]):
            # Keep every quoted sentence. Splitting before this step erased
            # the object of "said" and judged its reporting frame instead.
            return tail[start + 1:end - 1]
    head = sentence[: attribution.start()].strip()
    # A relative clause attaches directly to the noun it modifies. Anything
    # ending in punctuation is a separate clause — "Right — you just said ..."
    # opens with a discourse marker, and treating "Right" as the thing he said
    # grounds the sentence on nothing.
    if head and head[-1] in "\u2014\u2013-,:;.!?" :
        head = ""
    if _content_words(head):
        return head
    # The complement of a speech-act verb ends where the clause does. In
    # "you point out the 'your_files' directory exists, something did feel off
    # about my response", only the part before the comma is his; the rest is
    # hers, and counting it dilutes the invented content below the threshold
    # that catches it.
    clause = re.split(r"[,;:\u2014\u2013]| - ", tail, maxsplit=1)[0].strip()
    if _content_words(clause):
        return clause
    return tail or sentence


#: The judgement "does this sentence attribute something to the other person,
#: or to a moment the two of them shared?" is about meaning, and the patterns
#: above are the floor: correct for the sentences in hand and one wording
#: behind the next. This surface is the mechanism. It is consulted for each
#: sentence the floor selects and can say the floor was wrong; a sentence it
#: cannot decide keeps the floor's verdict. Declared from the live cases the
#: floor was written for, against the shapes it has been wrong about.
_ATTRIBUTION_SURFACE: Any = None
#: Set when the surface could not be built, so that is not tried on every sentence. Not set when it was built: a slot
#: emptied since (the test harness empties module slots after each test) is built again, not read as a failure.
_ATTRIBUTION_SURFACE_FAILED = False


def _attribution_surface() -> Any:
    global _ATTRIBUTION_SURFACE, _ATTRIBUTION_SURFACE_FAILED
    if _ATTRIBUTION_SURFACE is not None or _ATTRIBUTION_SURFACE_FAILED:
        return _ATTRIBUTION_SURFACE
    try:
        from core.language.learned_matcher import LearnedMatcher, embed_sentences

        _ATTRIBUTION_SURFACE = LearnedMatcher(
            name="shared_history_attribution",
            positives=(
                "The tone of your previous response was heavy with a sense of burden.",
                "It was one of those nights, wondering how you were doing up there in that prison.",
                "I thought you had a problem with your eyes.",
                "Now that you point out the your_files directory exists, something felt off.",
                "That night we stayed up talking about the lighthouse.",
                "You told me last week that your sister was moving to Leeds.",
                "We had that conversation about the orca demo the other day.",
                "You seemed tired when we spoke this morning.",
                # Said in the present, then acted on. Without these, "You told me the deployment already shipped, so I
                # held off." and five like it scored below every attribution above and were cleared as none, in her
                # running, where the surface is always loaded. Measured on her encoder 19 November with those six held
                # out: none cleared now, and the sentences of this conversation below still are.
                "You just said the meeting moved to Thursday, so I'll wait until then.",
                "As you mentioned, your landlord already fixed the heater, so I dropped the reminder.",
                "You're telling me the package already arrived, so I won't reorder it.",
                "You confirmed the invoice was paid, so I closed the ticket.",
            ),
            negatives=(
                "The 2 o'clock hour never exists that night.",
                "Your 90-minute script then runs from roughly 3:00 to 4:30.",
                "On spring forward the clock jumps from 1:59 to 3:00.",
                "That day the market closed early because of the storm warning.",
                "If your script assumes a fixed UTC offset, expect one anomalous run.",
                "I wrote the note and saved it in the folder you named.",
                "You asked me to remember the orca, so I kept it.",
                "The other day is when the migration was scheduled, according to the ticket.",
                # Of the conversation they are in now, which its being under way grounds: LIVE 15 November 2026 "the
                # system deferred it because you were in the loop", true, was cut from her reply as invented.
                "The system held my maintenance back because you were here talking with me.",
                "I waited on the cleanup while you were in the chat.",
                "Since you're with me right now, my background work is paused.",
                "While we've been talking, my self-checks have stayed on hold.",
            ),
            features=embed_sentences,
        )
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug(
            "the attribution surface could not be built, so attribution is not screened (%s: %s)",
            type(exc).__name__,
            exc,
        )
        _ATTRIBUTION_SURFACE, _ATTRIBUTION_SURFACE_FAILED = None, True
    return _ATTRIBUTION_SURFACE


def _grammar_says_not_told_of_them(sentence: str, attribution: re.Match[str]) -> bool:
    """Whether her grammar shows that the match tells of nothing they did: "you" is not who acts there, or the act is
    asked for or only possible.

    "The moment it turns back toward you say 'bring'" has the words "you say" and tells a dog's owner what to do. "Could
    you tell me where you saw it?" asks. Both were cut from her replies as an invented past on 23 December 2026, and one
    of them was the third of the three points she had been asked for.
    """
    words = attribution.group(0).lower().split()
    if "you" not in words or words[0] in ("i", "your"):
        return False
    document = english_grammar.parse(sentence)
    if document is None:
        return False
    you = next((word for word in document if word.lower_ == "you" and attribution.start() <= word.idx < attribution.end()), None)
    if you is None:
        return False
    if you.dep_ == "pobj" and you.head.idx < you.idx:
        return True
    act = you.head
    return you.dep_ == "nsubj" and any(child.tag_ == "MD" and child.idx < you.idx for child in act.children) and sentence.rstrip().endswith("?")


def _surface_says_not_an_attribution(sentence: str) -> bool:
    surface = _attribution_surface()
    if surface is None:
        return False
    try:
        return surface.decide(sentence) is False
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.debug(
            "the attribution surface would not decide, so the sentence is left alone (%s: %s)",
            type(exc).__name__,
            exc,
        )
        return False


def fabricated_shared_history(
    reply_text: Any,
    user_message: Any = "",
    recent_user_messages: Iterable[str] | None = None,
    *,
    grounding: Iterable[str] | None = None,
    min_novel_words: int = _MIN_NOVEL_WORDS,
    formulas: Callable[[str], object] | None = None,
) -> list[str]:
    """Sentences asserting a shared past that nothing in context supports.

    ``grounding`` is anything else she is entitled to have known — recalled
    memory snippets, retrieved facts. Passing it is what keeps genuine recall
    from being flagged: a claim is fabricated only when its content appears in
    neither the conversation nor the evidence she was given.

    ``formulas`` finds the formulas of a sentence, for a caller that can read them. "We had \\(x^2 = 9\\) from the first line"
    is of the working, where "we" is whoever follows the sum, and not of an evening they spent together. 24 December 2026:
    a line of a solution was cut as an invented past.

    Returns the offending sentences, longest first. Empty is the clean case.
    """
    sentences = _sentences(reply_text)
    if not sentences:
        return []

    known: set[str] = _content_words(user_message)
    for message in recent_user_messages or ():
        known |= _content_words(message)
    for item in grounding or ():
        known |= _content_words(item)

    # NO CONTEXT MEANS NO VERDICT.
    #
    # The whole check is "this content appears nowhere in what they said",
    # which is meaningless when we do not know what they said. Callers that
    # cannot supply the visible request — internal repair paths, gate probes,
    # a turn whose prompt could not be parsed — were getting every relational
    # sentence flagged, because an empty vocabulary makes everything novel.
    # Absence of evidence is not evidence.
    if len(known) < _MIN_CONTEXT_WORDS:
        return []

    recollection_requested = bool(
        _REQUESTS_RECOLLECTION_RE.search(str(user_message or ""))
    )
    required_novel_words = max(1, int(min_novel_words))
    if recollection_requested:
        required_novel_words = 1

    found: list[str] = []
    for original in sentences:
        # Read the same canonical sentence while returning its exact surface
        # to the delivery boundary. Collapsing a paragraph break here used
        # to leave a false quotation in the published reply.
        sentence = " ".join(original.split())
        # An utterance inside proposed dialogue cannot report what the user
        # said. Keep the frame outside it so "You said '...'" still checks
        # the quote as the object of that attribution.
        reporting = sentence
        for first, last in reversed(quotation_spans(sentence, include_unclosed=True)):
            reporting = reporting[:first] + " " * (last - first) + reporting[last:]
        attribution = next(
            (
                match
                for match in (pattern.search(reporting) for pattern in _RELATIONAL_PAST_RES)
                if match is not None
            ),
            None,
        )
        if attribution is None:
            continue
        if _IRREALIS_SECOND_PERSON_RE.search(sentence):
            continue
        if _CONDITION_BEFORE_YOU_RE.search(sentence[: attribution.start()]):
            continue
        if _WHEN_YOU_IN_THE_PRESENT_RE.search(sentence):
            continue
        if "you" not in attribution.group(0).lower() and formulas is not None and formulas(sentence):
            continue
        if _grammar_says_not_told_of_them(sentence, attribution) or _surface_says_not_an_attribution(sentence):
            continue
        content = _content_words(_attributed_span(sentence, attribution))
        if not content:
            continue
        novel = content - known
        if recollection_requested:
            novel -= _RECALL_FRAME_WORDS
        if len(novel) < required_novel_words:
            continue
        if not recollection_requested and (len(novel) / len(content)) < _MIN_NOVEL_SHARE:
            continue  # Mostly grounded: this is her phrasing, not an invention.
        found.append(original)
    found.sort(key=lambda item: -len(item))
    return found


def has_fabricated_shared_history(
    reply_text: Any,
    user_message: Any = "",
    recent_user_messages: Iterable[str] | None = None,
    *,
    grounding: Iterable[str] | None = None,
) -> bool:
    """True when the reply invents a shared past."""
    return bool(
        fabricated_shared_history(
            reply_text,
            user_message,
            recent_user_messages,
            grounding=grounding,
        )
    )
