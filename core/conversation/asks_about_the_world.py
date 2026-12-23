"""Decide whether a turn needs evidence from outside this machine.

LIVE, 2026-08-22. "what can you tell me about the company Hugging Face?
founders, what they sell, rough size. link your sources." ran no search. The
grounding taken was her own source code, the cortex answered from memory in
twenty-six seconds, and the reply read "It was founded by <NAME> and <NAME>"
with no citations — to a question that had asked for them in as many words.

Asked instead as "can you LOOK UP Hugging Face", the same question searched.
The decision rested on pattern lists, and three ordinary ways of asking about
a company matched none of them.

Two things are decided here, and neither is a list of topics or verbs.

The first is an instruction: somebody who asks for sources has asked for
evidence, and an answer without any is a broken promise rather than a style
choice.

The second is structural: a question about a named thing that is not her, not
on this disk, and not a matter of opinion cannot be answered from what she
happens to remember. Names are recognised by their shape, so this works for a
company nobody has heard of as well as for one that ships in a pattern list.
"""

from __future__ import annotations

import logging
import re

from core.language.learned_matcher import LearnedMatcher as _LearnedMatcher
from core.language.model_features import model_hidden_features as _model_hidden_features

logger = logging.getLogger(__name__)

__all__ = ["asked_about_her", "asks_for_sources", "asks_about_a_named_thing", "is_about_her", "wants_outside_evidence"]

#: Asking where something came from. An instruction, not a topic.
_WANTS_SOURCES = re.compile(
    r"\b(?:cite|citation|citations|sources?|referenced?|references|"
    r"link (?:me )?(?:the|your|to)|show me where|where did you (?:get|find|read)|"
    r"back (?:it|that) up with|with links?)\b",
    re.IGNORECASE,
)

#: Asking for facts rather than an opinion or a feeling.
# A question word opens a question: something follows it. "what" alone was
# read as a request for facts (formed constraint: a token is not a decision).
_ASKS_FOR_FACTS = re.compile(
    r"\b(?:(?:who|what|when|where|which)(?=\s+\w)|how many|how much|how big|how old|"
    r"tell me about|what do you know about|what can you tell me about|"
    r"give me (?:a )?(?:rundown|summary|overview|background)|"
    r"look (?:up|into)|research|find out|background on|"
    r"founded|founders?|headquarters|revenue|employees|valuation|"
    r"ceo|founder|owner|acquired|launched|released)\b",
    re.IGNORECASE,
)

#: A name, by its shape rather than by being on a list: several capitalised
#: words, an acronym, or a single capitalised word that is not merely the
#: first word of its sentence.
_NAME_SHAPE = re.compile(
    r"\b(?:[A-Z][a-z0-9&.'-]+(?:\s+[A-Z][a-z0-9&.'-]+)+"
    r"|[A-Z]{2,}[A-Za-z0-9]*"
    r"|[A-Z][a-z0-9&.'-]+)"
)

#: "live" is missing from the bare recency alternation on purpose.
#:
#: It is the one word there with a second, commoner meaning: running, as in
#: "the live runtime", "the live instance", "the live response path". Reading
#: it as recency sent a turn about her own machinery to a web search —
#: "plan how you would debug the live response path" came back as "I don't
#: have grounded results for that yet, and I shouldn't guess", because the
#: contract had already decided the answer was outside. The recency sense is
#: still caught where the word is the object of a lookup, in the
#: "find live ..." branch above it.
_EXPLICIT_EXTERNAL_LOOKUP = re.compile(
    r"\b(?:search(?: the)? (?:web|internet|online)|browse(?: the)? (?:web|internet)|"
    r"look (?:it |this |that )?up|find (?:recent|current|latest|live) )",
    re.IGNORECASE,
)

#: A recency adjective. Weaker than the instructions above: "search the web"
#: says where to go, "the latest X" only says when.
#:
#: It sat in the explicit-lookup pattern and settled the turn before anything
#: else was read. "It would help if you compared the latest runtime incidents"
#: was therefore routed to a web search for her own crash records, exactly as
#: `live` had been before it — same pattern, one word over.
_RECENCY_ADJECTIVE = re.compile(
    r"\b(?:current|latest|recent|today'?s|this week'?s)\b",
    re.IGNORECASE,
)

#: What this runtime keeps its own records of. A recency adjective on one of
#: these asks about her own history, which the web cannot answer and her own
#: logs can. Deliberately the runtime's own vocabulary — the directories under
#: data/error_logs and the subsystems degradations are recorded against —
#: rather than an attempt to enumerate topics the world might contain.
_HER_OWN_RECORDS = re.compile(
    r"\b(?:runtime|uptime|incidents?|crash(?:es)?|stalls?|degradations?|"
    r"logs?|traces?|tracebacks?|errors?|failures?|regressions?|"
    r"tests?|suites?|builds?|deploys?|commits?|branch(?:es)?|"
    r"sessions?|turns?|episodes?|checkpoints?|benchmarks?)\b",
    re.IGNORECASE,
)

_ENTITY_RELATION = re.compile(
    r"\b(?:company|organization|institution|person|found(?:ed|er|ers)?|"
    r"headquarters|revenue|employees|valuation|ceo|owner|acquired|"
    r"background|rundown|overview|"
    r"announce[ds]?|launch(?:ed)?|release[ds]?)\b",
    re.IGNORECASE,
)

#: Capitalised because of where they sit, not because they name anything.
_CAPITALISED_BUT_ORDINARY = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "today",
    "tomorrow", "yesterday", "morning", "afternoon", "evening", "tonight",
    "ok", "okay", "hi", "hey", "hello", "thanks", "please", "yes", "no",
}

#: Words that look like names but are the subject of the conversation itself.
_NOT_A_SUBJECT = {
    "i", "you", "we", "us", "me", "my", "your", "our", "yourself", "myself",
    "aura", "luna", "aura luna",
}

#: Openings that are about her rather than about the world.
# "your" precedes the thing that is hers; the pronoun alone decided this ten
# times (formed constraint: a token is not a decision).
_ABOUT_HER = re.compile(
    r"\b(?:your(?=\s+\w)|yourself|you'?re|you are|you have|you feel|you think|"
    r"how are you|who are you|what are you)\b",
    re.IGNORECASE,
)

#: What a question is about, judged by meaning: her own life, put as it would be put to her, against the world and the
#: person's own life. Each side is described, not listed: the matcher measures its boundary from these by leaving each
#: out in turn (core/language/learned_matcher.py), on her own encoder, and abstains where they do not settle it.
#:
#: LIVE 17 November 2026, "What do you make of the current Israel/Palestine situation and America's role in it? ...
#: what do you think of America's role in the conflict with Iran?" read as a question about her, because "you think"
#: is on the list of words above, so nothing current was looked up and she said she had no feed for this week's
#: events. Bryan: no word lists, general understanding; and she should not only talk about herself, there is a whole
#: world to think about. Measured before it went in, on 77 questions of which 54 were not used to write these: every
#: question about her read as hers, and two of 37 about the world read as about her (Elon Musk, remote work).
_ABOUT_HER_BY_MEANING = _LearnedMatcher(
    name="about_her_by_meaning",
    positives=(
        "how you yourself are feeling and what your own state is",
        "what you yourself have been doing, thinking about or up to",
        "what kind of being you are and how your own mind works",
        "your own memories, experiences, wants and preferences",
        "whether you yourself are conscious, alive or have feelings",
        "what you think of yourself and your own abilities",
        "how your own day or night has gone",
    ),
    negatives=(
        "what is happening in the world: politics, wars, elections and international affairs",
        "a public event, incident, outage or disaster and what it means",
        "a country, government, company, institution or public figure",
        "science, history, culture, sport, technology or the economy",
        "an opinion about a news story, a policy or a situation in society",
        "an opinion about a product, film, album, book, game or team",
        "how something out in the world works and why",
        "my own day, my sleep, my health and my mood",
        "my plans, my work, my family and my friends",
        "something that happened to me",
    ),
)


def prewarm_what_questions_are_about() -> bool:
    """Measure the about-her boundary at boot, after her encoder is up, so no turn pays for it (0.95 s, measured).

    Never raises: a boundary not measured here is measured by the first turn that asks, and chat stays ready.
    """
    try:
        return _ABOUT_HER_BY_MEANING.decide("What have you been thinking about today?") is not None
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("the about-her boundary was not measured at boot (%s: %s); a turn measures it", type(exc).__name__, exc)
        return False


def _about_her_by_meaning(text: str) -> bool | None:
    """True or False when her encoder can say what the question is about; None when it is not warm yet.

    Abstaining is an answer, False: what the meaning does not settle as hers is the world's to look at, and what is
    looked up is then judged by the evidence judge before it reaches her. It never loads a model on a turn.
    """
    try:
        from core.cognition.evidence_relevance import semantic_routing_ready

        if not semantic_routing_ready():
            return None
        # Read without its addresses, as the words are: a path read as words made "how are you doing?" about the
        # world once her encoder was warm (tests/test_an_address_does_not_change_what_a_sentence_means.py).
        return bool(_ABOUT_HER_BY_MEANING.decide(_said(text)))
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("what the question is about was not measured (%s: %s); its words stand", type(exc).__name__, exc)
        return None


def _said(message: object) -> str:
    """The message with its addresses removed.

    LIVE, 2026-08-27: appending a real path to "what is the capital of Peru"
    made this want outside evidence, because a path is full of things that look
    like proper names. A path names something on this disk; it is never a
    reason to go and look on the network.
    """
    text = str(message or "")
    try:
        from core.intent.opaque_spans import without_opaque_spans

        return without_opaque_spans(text)
    except (ImportError, TypeError, ValueError):
        return text


def asks_for_sources(message: object) -> bool:
    """Whether the person asked where the answer comes from."""
    text = _said(message)
    return bool(_WANTS_SOURCES.search(text)) and any(_WANTS_SOURCES.search(sentence) for sentence in _put_to_her(text))


def _names(message: str) -> list[str]:
    """Candidate names, with the sentence-initial word discounted."""
    found: list[str] = []
    for sentence in re.split(r"(?<=[.?!])\s+", message):
        stripped = sentence.strip()
        if not stripped:
            continue
        first = stripped.split(" ", 1)[0]
        for match in _NAME_SHAPE.finditer(stripped):
            text = match.group(0).strip().rstrip(".,;:!?")
            # A greeting can share a capitalised span with its addressee.
            # Remove the already-classified sentence opening before deciding
            # whom it names: "Hello Aura" addresses her, while "Hello Ada
            # Lovelace" still names somebody outside this conversation.
            if match.start() == 0:
                words = text.split()
                while len(words) > 1 and words[0].lower() in _CAPITALISED_BUT_ORDINARY:
                    words.pop(0)
                text = " ".join(words)
            if text.lower() in _NOT_A_SUBJECT or text.lower() in _CAPITALISED_BUT_ORDINARY:
                continue
            # A single capitalised word that only leads the sentence is
            # capitalisation, not a name.
            if match.start() == 0 and text == first.rstrip(",;:") and " " not in text:
                continue
            # An acronym before a common noun is usually a category modifier,
            # not a referential name: "AI system", "CPU architecture", "RLC
            # design".  The old shape reader treated every such phrase as an
            # external entity and forced a web search for timeless questions.
            # This is a grammatical relation, so it applies to unseen acronyms.
            if text.isupper() and " " not in text:
                remainder = stripped[match.end() :]
                next_word = re.match(r"^[\s,:-]+([a-z][a-z0-9'-]*)", remainder)
                if next_word:
                    continue
            found.append(text)
    return found


#: What sort of thing a name is, or a sketch of it: these say nothing about anybody unless the name stands with them.
_SORT_OF_THING = re.compile(r"\b(?:company|organization|institution|person|background|rundown|overview)\b", re.IGNORECASE)


def _put_to_her(text: str) -> list[str]:
    """The sentences that ask her something; all of them while her grammar cannot be asked."""
    from core.language.what_she_is_asked_to_do import the_sentences_that_ask_her

    asking = the_sentences_that_ask_her(text)
    return re.split(r"(?<=[.?!])\s+", text) if asking is None else asking


def _asks_what_a_named_thing_is_to_the_world(text: str) -> bool:
    """A question of fact with a name in it, and a relation such a name can stand in.

    LIVE 23 December 2026: every one of 187 public puzzles that open "How would a typical person answer ..." and go on to tell a
    story was sent to a search, for its "person" and for the names of the people in the story.
    """
    if not asks_about_a_named_thing(text):
        return False
    for sentence in _put_to_her(text):
        for found in _ENTITY_RELATION.finditer(sentence):
            if not _SORT_OF_THING.fullmatch(found[0]) or _names(sentence):
                return True
    return False


def asks_about_a_named_thing(message: object) -> bool:
    """A factual question about something named, that is not her."""
    text = _said(message)
    if not text.strip() or _ABOUT_HER.search(text):
        return False
    if not _ASKS_FOR_FACTS.search(text):
        return False
    return bool(_names(text))


#: Whether the answer has to come from outside her.
#:
#: The readers above are the floor. This is the mechanism: whether a question
#: can be answered from memory is a judgement about meaning, and a list of
#: fact-words will always be the list somebody thought of.
_NEEDS_OUTSIDE = _LearnedMatcher(
    name="wants_outside_evidence",
    positives=(
        "who founded Hugging Face?",
        "tell me about Anthropic the company",
        "what's the background on Cerebras",
        "how big is Mistral these days",
        "is that startup still going?",
        "what did they announce last week",
    ),
    negatives=(
        "how are you feeling today?",
        "tell me about yourself",
        "what is 7919 * 6367?",
        "what do you think about consciousness?",
        "what have you been working on lately?",
        "read CONTRIBUTING.md and tell me the first rule",
    ),
    features=_model_hidden_features,
)


def is_about_her(message: object) -> bool:
    """A turn about her own doings, state or nature, which her record answers and no search of the world does.

    LIVE 13 November 2026: "What have you been up to this evening?" was searched on the web for "this evening", as a
    question about something as it is now, and wikiHow's advice on answering the phrase reached her as evidence.
    """
    text = _said(message)
    by_meaning = _about_her_by_meaning(text)
    if by_meaning is not None:
        return by_meaning
    # Her encoder not warm yet, in the first moments after a boot: the words, as before it.
    if _ABOUT_HER.search(text):
        return True
    from core.self.recent_activity import looks_like_a_question_about_recent_activity

    return looks_like_a_question_about_recent_activity(text)


def asked_about_her(message: object) -> bool | None:
    """Whether the person asked about her or her readings, or told her how she seems; None where there is no message to read.

    It is read from the questions put to her, so "put your final answer in a box" does not make a sum a question about her.
    """
    from core.language.what_she_is_asked_to_do import the_questions_put_to_her
    from core.runtime.self_state_intent import (
        asks_about_own_runtime,
        asserts_something_about_her_state,
    )

    said = str(message or "").strip()
    if not said:
        return None
    if asks_about_own_runtime(said) or asserts_something_about_her_state(said):
        return True
    asked = the_questions_put_to_her(said)
    return any(is_about_her(one) for one in ([said] if asked is None else asked))


def wants_outside_evidence(message: object, *, learn: bool = True) -> bool:
    """Whether this turn should not be answered from memory alone.

    The readers settle what they can and teach the surface as they go, so
    "is that startup still going?" can reach the same answer as "who founded
    X" without anyone adding a word to a list.
    """
    text = _said(message)
    if not text.strip():
        return False
    if asks_for_sources(text):
        return _teach(text, True, learn=learn)
    if _EXPLICIT_EXTERNAL_LOOKUP.search(text):
        return _teach(text, True, learn=learn)
    # A turn plainly about her, or about this machine, is settled the other
    # way and is worth teaching too. Asked her view of the world, it is about the world.
    if is_about_her(text):
        return _teach(text, False, learn=learn)
    # A recency adjective says when, not where. It reaches outside unless what
    # it modifies is something this runtime keeps its own record of.
    if _RECENCY_ADJECTIVE.search(text) and any(_RECENCY_ADJECTIVE.search(sentence) for sentence in _put_to_her(text)):
        outside = not _HER_OWN_RECORDS.search(text)
        return _teach(text, outside, learn=learn)
    # The prewarmed local evidence router distinguishes a question about a
    # named/current external fact from a timeless explanation about a concept.
    # It runs before the structural floor because capitalization and acronyms
    # are candidate evidence, not authority over meaning.
    try:
        from core.cognition.evidence_relevance import (
            EXTERNAL_WORLD,
            semantic_routing_ready,
            wants_evidence,
        )

        if semantic_routing_ready():
            routed = wants_evidence(text, EXTERNAL_WORLD)
            if routed:
                return _teach(text, True, learn=learn)
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug(
            "%s unavailable (%s: %s); semantic routing did not decide, so the patterns below do",
            "it",
            type(exc).__name__,
            exc,
        )

    # No semantic measurement is available.  Keep a conservative structural
    # floor for entity-specific relations, but do not make capitalization or
    # an acronym sufficient by itself.
    if _asks_what_a_named_thing_is_to_the_world(text):
        return _teach(text, True, learn=learn)
    try:
        learned = _NEEDS_OUTSIDE.decide_without_waiting(text)
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.debug(
            "%s unavailable (%s: %s); the learned surface has no verdict for this text",
            "it",
            type(exc).__name__,
            exc,
        )
        learned = None
    return bool(learned)


def _teach(text: str, holds: bool, *, learn: bool) -> bool:
    if learn:
        try:
            _NEEDS_OUTSIDE.observe(text, holds=holds)
        except (RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); this example was not taught to the surface",
                "it",
                type(exc).__name__,
                exc,
            )
    return holds
