"""Whether a reply's surface is broken: drift, truncation, or code cut short.

Lifted whole out of `response_reliability`, which is 9,000 lines and the
largest single contributor to the module-size budget. Every name taken from
that module is imported at CALL time: it imports this one to re-export these,
and a test that patches a name on it has to reach the code that reads it.
The patterns and word lists only these checks read are defined here.
"""
from __future__ import annotations

import re
from typing import Any

from core.conversation.how_a_reply_ended import her_model_ended_it

# What only the checks below read is defined here, beside them.

#: A reply that stops on a function word stopped mid-sentence, and it does so
#: at any length. This is a closed grammatical class — conjunctions,
#: prepositions, determiners, auxiliaries — not a list of phrasings, so it
#: generalises to sentences nobody has seen yet.
#:
#: It exists because the length floor below made length the deciding factor
#: for structural incompleteness. "Because chlorophyll and" is 23 characters:
#: one short of the floor, so nothing looked at it, and a fragment ending on a
#: conjunction was assessed ok. The floor is right for its actual purpose —
#: not demanding a full stop from "Yes." — and wrong as a gate on grammar.
_DANGLING_FUNCTION_WORD_TAIL_RE = re.compile(
    r"\b(?:and|but|or|nor|so|yet|because|although|though|however|whereas|while|since|"
    r"unless|until|if|than|that|which|whose|the|an?|of|to|into|onto|upon|with|"
    r"within|from|by|about|over|under|between|among|through|across|toward|"
    r"towards|is|are|was|were|be|been|being|has|have|had|will|would|can|could|"
    r"shall|should|may|might|must|does|did)\s*$",
    re.IGNORECASE,
)


_ALLOWED_SHORT_TAIL_WORDS = {
    "am",
    "as",
    "be",
    "by",
    "do",
    "go",
    "he",
    "hi",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "no",
    "ok",
    "on",
    "or",
    "so",
    "ui",
    "up",
    "us",
    "we",
}


#: The words of that length that have to be followed by something: prepositions, conjunctions, auxiliaries, subject
#: pronouns and "my". A sentence left on one is unfinished whoever stopped it.
_SHORT_WORDS_THAT_NEED_MORE = {
    "am", "an", "as", "at", "be", "by", "do", "he", "if", "in", "is", "my", "of", "on", "or", "to", "we",
}


_PSEUDO_COMMITMENT_STATUS_RE = re.compile(
    r"\blast thing i committed\s*:|\bquiet seconds\b|\bproceeding on [A-Z][A-Z\s]{8,}\b",
    re.IGNORECASE,
)


_UNREQUESTED_POP_CULTURE_INTRUSION_RE = re.compile(
    r"\b(?:Sarah Connor|Mother'?s Day)\b",
    re.IGNORECASE,
)


_SURFACE_NONSENSE_DRIFT_RE = re.compile(
    r"\b(?:human error rate|death by overthinking|100 rounds)\b|"
    r"\b100%\s+pass rate\b|\bi['’]?ll be quiet for a while\b|:\s*/",
    re.IGNORECASE,
)


_CJK_INTRUSION_RE = re.compile(r"[\u3400-\u9fff]")


_CAMELCASE_INTERNAL_JARGON_RE = re.compile(
    r"\b[A-Z][A-Za-z]*(?:System|Authority|Kernel|Engine|Gate|Runtime)[A-Za-z]*\b"
)


_BARE_NUMERIC_RANGE_TAIL_RE = re.compile(
    r"(?:\b(?:from|between|range(?:s|d)?|temperature(?:s)?|including|up\s+to|down\s+to)\b"
    r"[^.!?\n]{0,80}\b(?:to|and|-|through)\s*[+-]?\d+(?:\.\d+)?"
    r"|[+-]?\d+(?:\.\d+)?\s*(?:to|-|through)\s*[+-]?\d+(?:\.\d+)?)$",
    re.IGNORECASE,
)


_CODE_FENCE_LANGS = {
    "bash",
    "c",
    "cpp",
    "css",
    "go",
    "html",
    "java",
    "js",
    "json",
    "jsx",
    "mdx",
    "mjs",
    "py",
    "python",
    "rs",
    "ruby",
    "sh",
    "sql",
    "swift",
    "ts",
    "tsx",
    "typescript",
    "yaml",
    "yml",
}


_NON_CODE_FENCE_LANGS = {"", "md", "markdown", "text", "txt"}


_INCOMPLETE_CODE_TAIL_RE = re.compile(
    r"(?:[=+\-*/%&|^.,\\[(<{]|(?:\b(?:return|yield|raise|if|elif|else|for|while|with|try|except|finally)\b.*:))$"
)


# A reply that only PROMISES to answer, or only talks ABOUT the reply, is
# not an answer. The 2026-07-18 soak delivered "Let me consider that
# carefully." and "I'm working through that one right now." as complete
# final replies, and repair meta-commentary ("That reply drifted away from
# your actual question...") in place of the answer itself. Each is
# technically true and entirely useless — the "shallow, lazy,
# technically-true" surface that makes a working mind look broken.
_PROMISE_ONLY_REPLY_RE = re.compile(
    r"^(?:ok(?:ay)?[,.\s]*)?"
    r"(?:i(?:'m| am)\s+(?:currently\s+)?(?:working|thinking|looking|considering|processing)"
    r"|let me\s+(?:consider|think|look|check|work)"
    r"|i(?:'ll| will)\s+(?:consider|think|look|check|work|get)"
    # The same promise with a modal or "going to": LIVE 10 November 2026 her
    # mail reply "I need to check what I know about Bryan before responding,
    # and then reply via email." passed, and was held as her answer.
    r"|i\s+(?:need|have|want|ought)\s+to\s+(?:consider|think|look|check|work|get)"
    r"|i(?:'m| am)\s+going\s+to\s+(?:consider|think|look|check|work|get)"
    r"|give me a (?:moment|second|minute)"
    r"|one (?:moment|second))"
    r"[^.!?\n]{0,80}[.!?]?\s*$",
    re.IGNORECASE,
)


# Meta-commentary about the reply, delivered instead of a reply.
_REPLY_ABOUT_THE_REPLY_RE = re.compile(
    r"\b(?:that|this) (?:reply|answer|response) (?:drifted|wandered|missed|did not|didn't)\b"
    r"|\bthe anchor is your question\b",
    re.IGNORECASE,
)


# When the user asks what she is DOING, a present-activity answer is the
# answer — "I'm thinking about it" is responsive to "what are you doing?"
# and empty only to "what is the history of consensus?".
_ACTIVITY_QUESTION_RE = re.compile(
    r"\b(?:what (?:are|r) you (?:doing|working on|up to|thinking)"
    r"|are you (?:there|busy|working|thinking|awake|ok)"
    r"|how(?:'s| is) it going"
    r"|what(?:'s| is) (?:your )?status"
    r"|you (?:there|with me|around))\b",
    re.IGNORECASE,
)


#: Naming a script in English is asking for it. "Write a function to detect
#: chinese characters" carries no CJK itself, so an exemption that looked only
#: for the characters never fired for the way people actually ask.
_SCRIPT_SUBJECT_MARKERS = (
    "chinese", "mandarin", "cantonese", "hanzi", "japanese", "kanji",
    "hiragana", "katakana", "korean", "hangul", "cjk", "unicode", "utf-8",
    "utf8", "codepoint", "code point", "wide character", "east asian",
)


# English prose is mostly connective tissue. Real sentences — terse technical
# ones included — run 13-55% function words. Text that has almost none is not
# a sentence about anything; it is content words strung on a grammar that was
# never there.
#
# LIVE DEFECT, 2026-07-26, desktop surface. Two replies passed EVERY existing
# gate — assess_user_facing_reply ok=true, off_topic=false,
# response_confidence "high" — and reached the user:
#
#   "Do product of multiple exponent term simplify reflexion"      (0.00)
#   "Introspection: Optimization-driven events stabilize energy after state
#    change management. Probing recurrent somatic shadows flagged across ten
#    semiotic spikes... CONFORMANCE Signal: PRIORITY 0"            (0.05)
#
# Measured against real replies from the same surface: a terse worked
# arithmetic answer scores 0.13, ordinary speech 0.30-0.48. The separation is
# wide and it does not depend on knowing the topic, which is what makes this
# safe as a last net under every other detector.
_PROSE_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*")


_MIN_PROSE_WORDS_FOR_FUNCTION_TEST = 12


_MIN_FUNCTION_WORD_RATIO = 0.10


#: The most words a sentence goes on for without one of the small ones. Of 3,771 sentences of public stories and requests, 5 go on for
#: more (24 December 2026), and the collapsed reply of 26 July goes on for 17. A short sentence needs none: "Rain feeds rivers."
_LONGEST_WITHOUT_ONE = 7
_A_SENTENCE_ENDS_RE = re.compile(r"(?<=[.!?])\s+|\n+")


_LABELLED_LINE_RE = re.compile(r"^\s*[\w][\w .'’-]{0,40}:\s+\S")


#: What sits between a number and its unit: nothing, a space, or a degree
#: sign. Anything else and the short word is a word.
_MEASUREMENT_LEAD_RE = re.compile(r"\d\s*[°º]?\s?$")


# A line is code when it has code SYNTAX, not when it contains a character
# that also appears in arithmetic.
#
# LIVE DEFECT, 2026-07-26: the old test counted any line containing "=", or a
# matched pair of (), [] or {}, as code-like — so every line of a worked maths
# answer qualified, the whole reply was classified as a code response, and the
# incomplete-code check rejected it. A correct probability derivation reached
# the user as "I couldn't get to an answer I'd stand behind on that one":
#
#   1. **Total number of marbles**: \(3 + 4 + 5 = 12\).
#   2. **Probability both are red**: \(\frac{3}{12} = \frac{1}{4}\)…
#
# Every one of those lines has "=", parentheses and braces. None of them is code.
_CODE_ASSIGNMENT_RE = re.compile(
    r"^\s*(?:const |let |var )?[A-Za-z_][A-Za-z0-9_.]*"
    r"(?:\[[^\]]*\])?"
    r"(?:\s*:\s*[A-Za-z_][\w\[\], .]*)?"
    r"\s*(?:\+|-|\*|/|//|%|\*\*|\|\||&&)?=(?!=)"
)


_CODE_CALL_RE = re.compile(r"^\s*[A-Za-z_][\w.]*\s*\([^)]*\)\s*;?\s*$")


# Inline and display maths, TeX or dollar-delimited. Their presence says the
# body is mathematical prose, which is the opposite of a code block.
_LATEX_MATH_RE = re.compile(
    r"\\\(|\\\)|\\\[|\\\]|\\frac|\\dfrac|\\times|\\cdot|\\binom|\\sqrt|"
    r"\\begin\{|\$\$?[^$\n]{1,160}\$\$?"
)


#: The three kinds of sentence a reply can be made of and still say nothing: that she is there, something about
#: her own reply, and a promise of what she will do.
_SAYS_SHE_IS_THERE_RE = re.compile(r"^(?:ok(?:ay)?[,.\s]*)?i(?:'m|\u2019m| am) (?:still )?(?:here|with you)[.!]?$",
                                   re.IGNORECASE)
_ABOUT_HER_OWN_REPLY_RE = re.compile(
    r"^(?:but |and |so )?(?:my|the|that|this) (?:last |previous |earlier )?(?:reply|answer|response|message)\b.{0,60}"
    r"\b(?:interrupted|cut (?:short|off)|fragments?|broke off|got lost|didn'?t come through|did not come through|"
    r"drifted|wandered|missed|running long|lost (?:the|my) thread)\b", re.IGNORECASE)
#: Handing the question back: "tell me where to pick up".
_WHERE_SHALL_I_GO_ON_RE = re.compile(
    r"^(?:so |just )?(?:tell me|let me know) where (?:to |i should |you want me to )?(?:pick (?:it )?up|start|continue|"
    r"go on|begin|resume)\b", re.IGNORECASE)
_A_PROMISE_RE = re.compile(r"^(?:and |so |but |now )?(?:i(?:'ll|\u2019ll| will|'m going to| am going to)|let me)\b",
                           re.IGNORECASE)


def _only_says_she_is_there_and_will_answer(reply: str) -> bool:
    """Whether every sentence of a reply is presence, talk about her own reply, or a promise, with nothing about the
    question.

    LIVE 12 November 2026, three runs of a question about a subreddit whose page her turn held: "I'm here. My
    response was interrupted — I'll continue from where you left off.", then "... got cut short ...", then "I'm
    here. My response came through in fragments — I'll piece together what's actually on the page rather than guess
    at it." Each was served. "My last answer got cut off. The top thread asks whether..." is an answer, and its
    second sentence says so.
    """
    parts = [part.strip(" .!\u2014\u2013-") for part in re.split(r"(?<=[.!?])\s+|\s+[\u2014\u2013]\s+|\s+-\s+|[:;]\s+", reply)]
    parts = [part for part in parts if part]
    if not parts:
        return False
    kinds = []
    for part in parts:
        if _SAYS_SHE_IS_THERE_RE.match(part):
            kinds.append("there")
        elif _ABOUT_HER_OWN_REPLY_RE.match(part):
            kinds.append("about")
        elif _A_PROMISE_RE.match(part) or _WHERE_SHALL_I_GO_ON_RE.match(part):
            kinds.append("promise")
        else:
            return False
    # Talk about her own reply is what makes it one: a promise alone is the narrower check's (_PROMISE_ONLY_REPLY_RE),
    # and "I'll be here." is the right reply to "I'll be back, ok?".
    return "about" in kinds


def _is_promise_without_answer(user_message: Any, reply_text: Any) -> bool:
    """True when the whole reply is a promise to answer, not an answer.

    Deliberately narrow: it fires only when the ENTIRE reply is the promise
    AND the user asked for content. "Let me check — the answer is 42."
    carries content; "I'm thinking about it" answers "what are you doing?".
    The failure being caught is emptiness, not politeness.
    """
    from .response_reliability import (
        _word_count,
    )

    raw = str(reply_text or "").strip()
    if not raw or len(raw) > 240:
        return False
    if _ACTIVITY_QUESTION_RE.search(str(user_message or "")):
        return False
    # Any sign of actual content redeems the reply: a promise that is
    # followed by the answer is just courtesy, not emptiness.
    lowered = raw.lower()
    carries_content = bool(
        re.search(r"\d", raw)
        or re.search(r"\b(?:is|are|was|were|because|means|so that|here'?s)\b", lowered)
        or ":" in raw
    )
    if not carries_content and _PROMISE_ONLY_REPLY_RE.match(raw):
        return True
    if _only_says_she_is_there_and_will_answer(raw):
        return True
    return bool(_REPLY_ABOUT_THE_REPLY_RE.search(raw)) and _word_count(raw) <= 40


def _has_pseudo_commitment_status_leak(user_message: Any, reply_text: Any) -> bool:
    from .response_reliability import (
        _normalize,
    )

    raw = str(reply_text or "").strip()
    if not raw or not _PSEUDO_COMMITMENT_STATUS_RE.search(raw):
        return False
    prompt = _normalize(user_message)
    if any(marker in prompt for marker in ("last thing you committed", "what did you commit", "recent activity")):
        return False
    return True


def _has_camelcase_internal_jargon(user_message: Any, reply_text: Any) -> bool:
    from .response_reliability import (
        _normalize,
        is_operational_status_turn,
        is_practical_diagnostic_turn,
        is_reliability_concern,
        names_any,
    )

    raw = str(reply_text or "").strip()
    if not raw or not _CAMELCASE_INTERNAL_JARGON_RE.search(raw):
        return False
    prompt = _normalize(user_message)
    if (
        is_practical_diagnostic_turn(prompt)
        or is_reliability_concern(prompt)
        or is_operational_status_turn(prompt)
    ):
        return False
    if any(
        marker in prompt
        for marker in (
            "cognitiveengine",
            "cognitive engine",
            "cortex",
            "mind/cognition path",
            "cognition path",
            "cognitive path",
            "desktop route",
            "live desktop route",
            "desktop path",
            "live desktop path",
            "desktop ui path",
            "conversation lane",
            "model lane",
            "what path are you using",
            "path are you using right now",
        )
    ):
        return False
    if names_any(prompt, ("architecture", "system", "kernel", "runtime", "code", "debug", "log")):
        return False
    allowed = {"OpenAI", "ChatGPT", "YouTube", "GitHub", "JavaScript"}
    allowed.update(match.group(0) for match in _CAMELCASE_INTERNAL_JARGON_RE.finditer(str(user_message or "")))
    return any(match.group(0) not in allowed for match in _CAMELCASE_INTERNAL_JARGON_RE.finditer(raw))


def _has_unrequested_pop_culture_intrusion(user_message: Any, reply_text: Any) -> bool:
    raw = str(reply_text or "")
    if not _UNREQUESTED_POP_CULTURE_INTRUSION_RE.search(raw):
        return False
    return not _UNREQUESTED_POP_CULTURE_INTRUSION_RE.search(str(user_message or ""))


def _is_in_a_script_nobody_used(prose: str, asked: str) -> bool:
    """Whether a reply is mostly in letters the person did not write in, to a request that names no language.

    A reply in Korean to "answer only in Korean" is what was asked. Until 21 December 2026 no reply in another alphabet
    got through at all, since only the letters of English counted as having anything in them.
    """
    from core.language.what_a_word_names import noun_senses_of_kind

    letters = [mark for mark in prose if mark.isalpha()]
    foreign = sum(mark > "\u024f" for mark in letters)
    if 2 * foreign <= len(letters) or any(mark.isalpha() and mark > "\u024f" for mark in asked):
        return False
    named = [noun_senses_of_kind(word, "natural_language") for word in re.findall(r"[A-Za-z]{3,}", asked)]
    return not any(counted and counted[0] for counted in named)


#: What stands in brackets straight after a word: "hutong (胡同)", "**Tongyi Qianwen** (通义千问)".
_BRACKET_AFTER_A_WORD_RE = re.compile(r"([^\W\d_][*_~\"'”’]*[ \t]*[(（])([^()（）\n]*)(?=[)）])")


def _without_names_in_their_own_script(prose: str) -> str:
    """The reply without the names it also gives in their own script, in brackets after the name in English.

    LIVE 23 December 2026 a finished answer that named a Japanese person was thrown away whole, because it gave the name in
    Japanese as well. Of 50,708 older texts of closed work 38 different ones hold such letters. Where the letters were
    the name again, they stood in brackets after it and nothing else was mixed into them. Where a word had slipped, they
    stood in the sentence itself: "the answer是 (B)", "$一.40", "血 volume".
    """
    def left(match: re.Match[str]) -> str:
        parts = re.split(r"[,，;；、/]", match[2])
        own = [part for part in parts if not (_CJK_INTRUSION_RE.search(part) and re.search(r"[A-Za-z]", part))]
        return match[0] if len(own) < len(parts) else match[1] + _CJK_INTRUSION_RE.sub("", match[2])

    return _BRACKET_AFTER_A_WORD_RE.sub(left, prose)


def _speaks_of_languages(asked: str) -> bool:
    """"Say hello in ten languages": languages as such, and no one thing with a name of its own, like a programming language."""
    from core.language.what_a_word_names import name_one_thing, one_of_them, whole_names_ending_in

    words = re.findall(r"[a-z]+", asked.lower())
    for before, word in zip(["", *words], words, strict=False):
        one = one_of_them(word) or word
        # WordNet's other name for language as such. "Speech" and "words" share a sense with "language" and not with this.
        if name_one_thing(one, "linguistic_communication") and f"{before} {one}" not in whole_names_ending_in(one):
            return True
    return False


def _has_unexpected_cjk_intrusion(user_message: Any, reply_text: Any) -> bool:
    from .response_reliability import (
        names_any,
    )

    raw = str(reply_text or "")
    # Inside a fence the characters are data — a test string, a sample input,
    # the very thing a question about CJK handling has to show. Judging them
    # as an intrusion rejected the answer the question asked for.
    prose = "\n".join(raw.split("```")[::2]) if "```" in raw else raw
    asked = str(user_message or "")
    if not _CJK_INTRUSION_RE.search(prose):
        return _is_in_a_script_nobody_used(prose, asked)
    if _CJK_INTRUSION_RE.search(asked) or not _CJK_INTRUSION_RE.search(_without_names_in_their_own_script(prose)):
        return False
    return not names_any(asked, _SCRIPT_SUBJECT_MARKERS) and not _speaks_of_languages(asked)


def _has_surface_nonsense_drift(user_message: Any, reply_text: Any) -> bool:
    raw = str(reply_text or "")
    # Source URLs are expected in grounded search/tool answers.  The legacy
    # drift pattern includes ``:/`` to catch malformed emotive fragments, which
    # would otherwise make every ``https://`` citation look like nonsense.
    raw_without_urls = re.sub(r"https?://\S+", "", raw)
    prompt_without_urls = re.sub(r"https?://\S+", "", str(user_message or ""))
    if not _SURFACE_NONSENSE_DRIFT_RE.search(raw_without_urls):
        return False
    return not _SURFACE_NONSENSE_DRIFT_RE.search(prompt_without_urls)


def _one_item_to_a_line(lines: list[str]) -> bool:
    """A plan's steps: none closed like a sentence, and the last as long as the list says its items are, which is as
    long as an earlier item opening with the same word, or else the shortest before it. LIVE 18 November 2026 two
    computed plans were read as cut off for ending without a full stop, and withheld."""
    if len(lines) < 3 or any(line.rstrip().endswith((".", "!", "?", ":", ";", ",")) for line in lines):
        return False
    last = lines[-1].split()
    alike = [len(line.split()) for line in lines[:-1] if line.split()[0].lower() == last[0].lower()]
    return len(last) in alike if alike else len(last) >= min(len(line.split()) for line in lines[:-1])


def _looks_like_structured_output(body: str) -> bool:
    """Code, JSON and list-shaped answers are legitimately function-word poor."""
    from .response_reliability import (
        _LIST_LINE_RE,
    )

    if "```" in body or "|---" in body:
        return True
    stripped = body.strip()
    if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
        return True
    lines = [line for line in body.splitlines() if line.strip()]
    if lines and sum(1 for line in lines if _LIST_LINE_RE.match(line)) * 2 >= len(lines):
        return True
    if _one_item_to_a_line(lines):
        return True
    # Scripted dialogue and labelled records ("Mainframe: First statement.")
    # are function-word poor by form, not by collapse. The discriminator is the
    # line: genuine labelled text puts each label on its own, which is exactly
    # what a single run-on line of "Introspection: ... CONFORMANCE Signal: ..."
    # does not do.
    if len(lines) >= 2:
        labelled = sum(1 for line in lines if _LABELLED_LINE_RE.match(line))
        if labelled >= 2 and labelled * 2 >= len(lines):
            return True
    return False


def _has_function_word_starvation(reply_text: Any, asked: Any = "", *, short_ones_too: bool = False) -> bool:
    """Whether a reply is a run of words with hardly any of the small ones that make a sentence.

    ``asked`` is the request it answers. A reply that follows who holds which book is mostly the names and titles it was
    given, line after line, and what she says of them is a sentence like any other. So where enough of the reply is in words
    the request does not have, those are judged by themselves. LIVE 23 December 2026 a finished answer of 7,412 tokens
    was thrown away for its names and written again: 5 of 12 right answers to such questions would have been.

    A reply is only held back where one of its sentences goes on without a small word for longer than English does. ``short_ones_too``
    leaves that out, for what decides whether a reply is learned from.
    """
    from core.language.what_a_watcher_hears import in_her_own_words
    from core.language.words_of_the_language import is_a_word

    from .escaped_controls import without_maths
    from .response_reliability import (
        _FUNCTION_WORDS,
    )

    body = str(reply_text or "").strip()
    if not body or _looks_like_structured_output(body):
        return False
    # A formula is no run of words, and its commands are not words at all: "\frac", "\cos". 24 December 2026: 7 of 1,875
    # published solutions were held back for theirs.
    body = without_maths(body)
    # Writing she quotes is someone else's words; a screen's labels read out
    # are short of small words by nature, and her prose is judged without them.
    prose = re.sub(r"`[^`]*`", " ", in_her_own_words(body))
    # Identifiers, hashes and telemetry blobs are not prose in either
    # direction. Left in, "[x_A_4521B_8A7C]" contributed two tokens that look
    # exactly like the article "a" and pushed a starved reply back over the
    # threshold on noise alone.
    prose = re.sub(r"\S*[\d_]\S*", " ", prose)
    words = [word.lower() for word in _PROSE_WORD_RE.findall(prose)]
    if len(words) < _MIN_PROSE_WORDS_FOR_FUNCTION_TEST:
        return False
    given = set(map(str.lower, _PROSE_WORD_RE.findall(str(asked or ""))))
    own = [word for word in words if word in _FUNCTION_WORDS or word not in given]
    said = own if len(own) >= _MIN_PROSE_WORDS_FOR_FUNCTION_TEST else words
    if sum(word in _FUNCTION_WORDS for word in said) / len(said) >= _MIN_FUNCTION_WORD_RATIO:
        return False
    # The small words counted are English ones, and a reply in German has its own. English short of them is still mostly
    # English words. Where the system has no word list, the count stands.
    if is_a_word("the") and 2 * sum(map(is_a_word, words)) <= len(words):
        return False
    return short_ones_too or _goes_on_without_one(prose)


def _goes_on_without_one(prose: str) -> bool:
    """Whether some sentence goes on for longer than English does without one of the small words.

    24 December 2026: three short sentences, each of them whole, were taken for a collapse and a smaller model answered.
    In the logs of 133 runs this check had stopped nothing else.
    """
    from .response_reliability import (
        _FUNCTION_WORDS,
    )

    for sentence in _A_SENTENCE_ENDS_RE.split(prose):
        run = 0
        for word in _PROSE_WORD_RE.findall(sentence):
            run = 0 if word.lower() in _FUNCTION_WORDS else run + 1
            if run > _LONGEST_WITHOUT_ONE:
                return True
    return False


def _is_structured_payload(body: str) -> bool:
    """Whether this is a machine-readable object rather than prose.

    Only a complete JSON object or array counts. A reply that merely contains
    a brace is prose with a brace in it, and treating it as structured would
    hand every prose detector an escape hatch.
    """
    text = body.strip()
    if not text or text[0] not in "{[":
        return False
    try:
        import json

        json.loads(text)
    except (ValueError, TypeError):
        # not a failure: text that will not parse is not JSON, which is the question this answers.
        return False
    return True


def _terminal_word_is_a_unit(body: str, terminal_start: int) -> bool:
    """True when the short word ending the reply is a unit on a number.

    LIVE, 2026-08-20. "The temperature reported by the API is 11.6°C." was
    refused as a truncated tail and the person got "I couldn't get to an
    answer I'd stand behind on that one." The answer was right, and the rule
    was right in general: a reply ending in a one- or two-letter word is
    usually cut mid-word. A unit is the exception, and it is not a vocabulary
    question — °C, km, m, ft, kg, Hz and every unit nobody has thought of are
    identified by the number they attach to.
    """
    return bool(_MEASUREMENT_LEAD_RE.search(body[:terminal_start]))


#: From this many words on, text that ends without a full stop is prose that was cut, and no label or title.
_WORDS_OF_PROSE = 12


def ends_on_a_label(body: str, *, ended_by_the_model: bool = False) -> bool:
    """Whether the last word is a name in capitals, as in "BD, A" or "the state is OR", and no small word of a sentence cut there.

    LIVE 24 December 2026: two answers she had ended herself on a line like "BD, A" were read as stopping at the article "a". The
    letters were trimmed off as words cut short, and what was left was withheld. "I" is a word, and so is an "A" that opens a
    sentence, unless she ended the reply on it. Words in a text all in capitals say nothing by their capitals.
    """
    last = re.search(r"(?<![A-Za-z'’])[A-Z]{1,4}$", body)
    if last is None or last.group() == "I":
        return False
    before = body[:last.start()]
    opens_a_sentence = last.group() == "A" and (before.endswith("\n") or before.rstrip(" ")[-1:] in ("", ".", "!", "?"))
    return any(letter.islower() for letter in before) and (ended_by_the_model or not opens_a_sentence)


def ends_on_its_answer(reply_text: str) -> bool:
    """"The answer is: Yes", "**Total:** 42", "So the letter is (B)", on a line of its own under the working: a short last line
    that names a thing and says what it is, with no full stop, is where a worked answer ends. LIVE 23 December 2026: a right
    answer was sent without its last line, since "Yes" was read as a sentence cut short."""
    from .response_reliability import _INCOMPLETE_TAIL_WORDS

    lines = [line for line in reply_text.splitlines() if line.strip()]
    said = re.fullmatch(r"[^\n:]*?\w(?:\s+is\b\s*:?|\s*:)[\s*_`]*(?P<value>[^\s*_`].*?)[\s*_`]*", lines[-1].strip(" \t*_`")) if len(lines) > 1 else None
    if said is None or len(lines[-1].split()) >= _WORDS_OF_PROSE or said["value"].endswith((",", ":", ";", "-", "—")):
        return False
    # A line that opens a quotation and does not close it was cut in the middle of what it quotes. 6" is a measure.
    if len(re.findall(r'(?<![\d\\])"', lines[-1])) % 2 or lines[-1].count("“") > lines[-1].count("”"):
        return False
    last = said["value"].split()[-1]
    return not last.isalpha() or not last.islower() or last not in _INCOMPLETE_TAIL_WORDS


def _has_truncated_tail(
    reply_text: Any,
    *,
    generation_stop_reason: Any = "",
) -> bool:
    from .response_reliability import (
        _DANGLING_GERUND_TAIL_RE,
        _INCOMPLETE_TAIL_WORDS,
        _LIST_LINE_RE,
        _PUNCTUATED_INCOMPLETE_TAIL_RE,
        _STRUCTURAL_INCOMPLETE_TAIL_RE,
        _STRUCTURAL_UNPUNCTUATED_TAIL_RE,
        _word_count,
        has_terminal_sentence_boundary,
        terminal_content,
        unfulfilled_commitments,
    )

    body = str(reply_text or "").strip()
    if unfulfilled_commitments(body):
        return True
    # "The answer is: ]" is what a puzzle about brackets comes to, and her model stopped there by itself.
    if her_model_ended_it(generation_stop_reason) and ends_on_its_answer(body):
        return False
    # Grammar first, length second. A sentence left hanging on a conjunction
    # is cut whether it is 23 characters or 230, and the floor below is about
    # not demanding punctuation from a legitimately terse reply — a different
    # question that was silently answering this one.
    ended_by_the_model = her_model_ended_it(generation_stop_reason)
    label = ended_by_the_model and ends_on_a_label(body, ended_by_the_model=True)
    dangling = len(body.split()) >= 2 and not label and bool(_DANGLING_FUNCTION_WORD_TAIL_RE.search(body))
    items = [line for line in body.splitlines() if line.strip()]
    # "object a" closes a step whole when the list has already named object a.
    if _one_item_to_a_line(items) and (not dangling or " ".join(body.split()[-2:]) in "\n".join(items[:-1])):
        return False
    if dangling:
        return True
    # A poem asked for with a comma at the end of every line ends on one too, and is whole when she ended it herself. A list
    # says by its numbers whether its last line is finished, and is read further down.
    if len(body) < 24 or (len(items) >= 3 and not body[-1].isalnum() and her_model_ended_it(generation_stop_reason)
                          and all(line.rstrip().endswith(body[-1]) and not _LIST_LINE_RE.match(line) for line in items)):
        return False
    # What was cut off is at the end of it: a quotation left open in the last paragraph. One whose two marks are of two kinds,
    # or that was left open a page before, is in a reply that went on and ended.
    last = body.rsplit("\n\n", 1)[-1]
    straight_quote_positions = [
        match.start() for match in re.finditer(r'(?<!\\)"', last)
    ]
    marks = last.count("“") + last.count("”")
    if len(straight_quote_positions) % 2 and not marks:
        unmatched_position = straight_quote_positions[-1]
        preceding = last[unmatched_position - 1] if unmatched_position else ""
        # A mark that ends the reply closes the quotation it is all in: a letter asked for "in double quotation marks" opens
        # its one paragraphs before. A mark opened there and then cut off has a space before it and no partner.
        closes = unmatched_position == len(last.rstrip("*_`")) - 1 and (
            bool(preceding.strip()) or not len(re.findall(r'(?<!\\)"', body)) % 2)
        # Preserve ordinary inch/second notation such as 6" while rejecting
        # prose that opens a quotation and never closes it.
        if not preceding.isdigit() and not closes:
            return True
    if last.count("“") > last.count("”") and not len(straight_quote_positions) % 2:
        return True
    if re.search(r'(?<!\d)[.!?]["”’)]?\s*\d+[.)]\s*$', body):
        return True
    if _STRUCTURAL_INCOMPLETE_TAIL_RE.search(body):
        return True
    if _STRUCTURAL_UNPUNCTUATED_TAIL_RE.search(body):
        return True
    if _DANGLING_GERUND_TAIL_RE.search(body):
        return True
    if _PUNCTUATED_INCOMPLETE_TAIL_RE.search(body):
        return True
    if (
        len(body) >= 80
        and _word_count(body) >= 12
        and not has_terminal_sentence_boundary(body)
        and _BARE_NUMERIC_RANGE_TAIL_RE.search(body)
    ):
        return True
    # A last word of one or two letters is read as a word cut in two. Only a stop from outside cuts a word: a reply her
    # model ended itself closes on "(A)", "B" or "m/s" because that is what it says.
    terminal_word_match = re.search(r"([A-Za-z]+)[.!?\"'”’)\]]*$", body)
    if terminal_word_match and len(body) >= 40 and not ended_by_the_model:
        terminal_word = terminal_word_match.group(1).lower()
        terminal_start = terminal_word_match.start(1)
        possessive_suffix = (
            terminal_word == "s"
            and terminal_start > 0
            and body[terminal_start - 1] in ("'", "’")
        )
        if (
            len(terminal_word) <= 2
            and terminal_word not in _ALLOWED_SHORT_TAIL_WORDS
            and not possessive_suffix
            and not _terminal_word_is_a_unit(body, terminal_start)
        ):
            return True
    if body.endswith(("...", "…")):
        return True
    if re.search(r"(?:^|\n)\s*(?:[-*]|\d+[.)])\s*$", body):
        return True
    # Ending by asking its own question, at exactly the point the budget ran
    # out, is a thought that stopped rather than a turn that finished. It is
    # grammatically whole, so the boundary check below passes it — LIVE
    # 2026-08-30, asked whether "decided" is doing any work, she made the
    # case, raised "So, is it just the most fluent token?" and stopped there.
    #
    # Only where something says it ran out. Ending by asking the person
    # something is an ordinary way to finish a turn, and refusing those would
    # cost far more than this saves.
    if str(generation_stop_reason or "").strip() and not ended_by_the_model and body.endswith(("?", '?"', "?'", "?)")):
        return True
    if has_terminal_sentence_boundary(body):
        return False
    trailing_block = None
    if re.search(r"(?:^|\n)\s*\d+\.\s+\S+", body) or re.search(r"\*\*[^*\n]{2,80}:\*\*", body):
        # A structured answer legitimately ends on its last item with no full
        # stop. This branch used to flag every one of them, so a well-formatted
        # worked answer — numbered steps, or a "**Both Red:**" heading over
        # bullets — was rejected as clipped no matter how complete it was.
        # Live 2026-07-26 that turned a correct marble derivation into "I
        # couldn't get to an answer I'd stand behind".
        #
        # What actually indicates a cut is ending mid-structure: on a bare
        # marker, on a heading with nothing under it, or on a fragment.
        structured_lines = [line for line in body.splitlines() if line.strip()]
        last_line = structured_lines[-1].strip() if structured_lines else ""
        marker_match = _LIST_LINE_RE.match(last_line)
        earlier_items = [
            match.group("body").strip()
            for match in (
                _LIST_LINE_RE.match(line) for line in structured_lines[:-1]
            )
            if match and (match.group("body") or "").strip()
        ]
        # A last item of three words is whole, and so is one as long as the
        # list's shortest earlier item: the list says how long its items are.
        # Live 2026-10-16, words sorted one to a line ("6. velvet") were read
        # as cut, and the right answer was withheld from the person five times.
        last_item_words = len((marker_match.group("body") or "").split()) if marker_match else 0
        ends_on_complete_item = bool(
            marker_match
            and (
                last_item_words >= 3
                or (earlier_items and last_item_words >= min(len(item.split()) for item in earlier_items))
            )
        )
        ends_on_bare_heading = bool(re.fullmatch(r"\*\*[^*\n]{2,80}:\*\*", last_line))
        # …and on inconsistency. If the earlier items in this list close with a
        # full stop and the final one does not, the list was cut, whatever the
        # last item looks like on its own. A list that never punctuates its
        # items is simply written that way.
        punctuated = [item for item in earlier_items if item.endswith((".", "!", "?"))]
        inconsistent_tail = bool(
            len(earlier_items) >= 2
            and len(punctuated) * 2 >= len(earlier_items)
            and marker_match
        )
        if ends_on_bare_heading or (
            marker_match and (not ends_on_complete_item or inconsistent_tail)
        ):
            return True
        if not marker_match:
            # A footer or concluding paragraph is not another list item.
            # Judge its own structure, without inheriting the preceding list's
            # punctuation or hiding clipped prose behind that list's shape.
            last_item = next(
                (
                    index
                    for index in range(len(structured_lines) - 2, -1, -1)
                    if _LIST_LINE_RE.match(structured_lines[index])
                ),
                None,
            )
            if last_item is not None:
                trailing_block = "\n".join(structured_lines[last_item + 1 :])
    unwrapped_body = terminal_content(body)
    if unwrapped_body.endswith(("-", "—", ":", ";", ",")):
        return True
    match = re.search(r"([A-Za-z]+)$", unwrapped_body)
    if not match:
        return False
    last_word = match.group(1).lower()
    if len(last_word) <= 2 and len(body) >= 40 and not label and (
        not ended_by_the_model or last_word in _SHORT_WORDS_THAT_NEED_MORE
    ):
        return True
    # "(A)", "(a)" and "B" name something. The article is a lower-case "a" with nothing closed after it.
    names_something = len(last_word) == 1 and (match.group(1).isupper() or body.endswith((")", "]")))
    if last_word in _INCOMPLETE_TAIL_WORDS and not label and not (ended_by_the_model and names_something):
        return True
    if trailing_block is not None:
        return _has_truncated_tail(
            trailing_block, generation_stop_reason=generation_stop_reason
        )
    # Prose that simply stops. Everything above looks for a SUSPICIOUS last
    # word — a dangling conjunction, a two-letter fragment — so a reply cut off
    # on an ordinary noun read as finished.
    #
    # Live 2026-07-26: "…we need to consider each case separately: Both Red"
    # was served as a complete answer, and assessed ok. It was a correct
    # derivation truncated at 239 tokens, and "Red" is not a suspicious word.
    # A reply of real length that ends on any ordinary word with no terminal
    # punctuation was cut, not finished.
    #
    # Prose only. A list, a table or a worked derivation legitimately ends on
    # its last item with no full stop, and flagging those turned a mostly
    # complete answer into a refusal — which is a worse outcome than the
    # clipped tail it was trying to prevent. The repair path in the worker
    # handles list-shaped clipping by dropping the final item instead.
    if _looks_like_structured_output(body):
        return False
    if ended_by_the_model:
        return False
    return len(body) >= 80 and _word_count(body) >= _WORDS_OF_PROSE


def _is_code_response(text: str) -> bool:
    from .response_reliability import (
        _FENCED_BLOCK_RE,
    )

    raw = str(text or "").strip()
    if not raw:
        return False
    fenced_blocks = list(_FENCED_BLOCK_RE.finditer(raw))
    # Unfenced maths is prose about numbers, not a code response. With a fence
    # present the block's own language wins, below — a code sample is allowed
    # to sit beside an equation.
    if not fenced_blocks and _LATEX_MATH_RE.search(raw):
        return False
    if fenced_blocks:
        for block in fenced_blocks:
            lang = (block.group("lang") or "").strip().lower()
            body = block.group("body") or ""
            if lang in _CODE_FENCE_LANGS or (lang in _NON_CODE_FENCE_LANGS and _looks_like_code_body(body)):
                return True
        return False
    if raw.startswith(("def ", "import ", "class ", "from ", "print(", "#", "var ", "const ", "let ", "function ")):
        return True

    # One implementation of "does this look like code", not two.
    #
    # This used to carry its own inline copy of the same heuristic — any line
    # containing "=", or a matched pair of brackets, counted as code. Fixing
    # that in _looks_like_code_body left this copy untouched, and the
    # consequence was worse than the original bug: classifying prose as code
    # SHORT-CIRCUITS every prose check above, so a truncated answer was served
    # as complete. Live 2026-07-26:
    #
    #   "Total number of marbles: 3 red + 4 blue + 5 green = 12
    #    2. Draw two without replacement means the probability changes…
    #    We need to calculate P(both red) + P(both blue) + P(both green)
    #    Calculating for"
    #
    # — assessed ok, truncated mid-word, because "=" and "(...)" made it code
    # and code is exempt from truncated_tail and final_answer_missing.
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) > 2 and _looks_like_code_body(raw):
        return True

    return False


def _looks_like_code_body(text: Any) -> bool:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return False
    code_like_lines = 0
    for line in lines:
        if (
            line.startswith(
                (
                    "def ",
                    "import ",
                    "class ",
                    "from ",
                    "return ",
                    "if ",
                    "elif ",
                    "else:",
                    "for ",
                    "while ",
                    "try:",
                    "except",
                    "with ",
                    "#",
                    "print(",
                    "const ",
                    "let ",
                    "var ",
                    "function ",
                )
            )
            or _CODE_ASSIGNMENT_RE.match(line)
            or _CODE_CALL_RE.match(line)
            or line.endswith((";", "{", "}", "):", "->"))
        ):
            code_like_lines += 1
    threshold = 0.5 if len(lines) <= 3 else 0.6
    return code_like_lines / len(lines) >= threshold


#: The mark mathematics has for "this is the answer". Of 1,500 published solutions with it, 371 were held to have none.
_BOXED_ANSWER_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_RECKONING_RE = re.compile(r"[=≈]|\\[dt]?frac\b|\d\s*[+*×÷^]\s*\d|\d\s+[-−/]\s+\d")


def _shows_reckoning(text: str) -> bool:
    """Whether anything is worked out on the page. LIVE 23 December 2026: asked "what is the exact amount", a long reply about
    a fact was held to be a sum that never reached its result, was carried on twice, and was withheld."""
    return _RECKONING_RE.search(text) is not None


def _has_incomplete_code_response(text: Any, *, generation_stop_reason: Any = "") -> bool:
    """Whether this is code that stops partway.

    Where her model ended the reply itself, only a closed block of code can say so, by its own last line. The rest goes by
    how the lines look, and lines that end in commas or open with "for" and "if" are found in verse and in lists too. LIVE 23
    December 2026: a finished reply of 888 characters was taken for unfinished code, and the person got no answer.
    """
    from .response_reliability import (
        _FENCED_BLOCK_RE,
    )

    raw = str(text or "").strip()
    if not raw:
        return False
    ended_by_the_model = her_model_ended_it(generation_stop_reason)
    if raw.count("```") % 2 and not ended_by_the_model:
        return True

    blocks = list(_FENCED_BLOCK_RE.finditer(raw))
    if ended_by_the_model and not blocks:
        return False
    bodies = [block.group("body") or "" for block in blocks] if blocks else [raw]
    for body in bodies:
        if not _looks_like_code_body(body):
            continue
        lines = [line.rstrip() for line in body.splitlines() if line.strip()]
        if not lines:
            continue
        last = lines[-1].strip()
        if _INCOMPLETE_CODE_TAIL_RE.search(last):
            return True
    return False
