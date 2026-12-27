"""Check explicit historical quotations against the speakers of observed turns.

The transcript is supplied by the caller's existing evidence custody. A
literal quotation is a stronger claim than a conversational paraphrase. Keep
wrong-speaker evidence, a reversed address, and an unverified quotation with
related evidence distinct. An incomplete transcript cannot prove that a
sentence was never said.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from core.conversation.interlocutor_identity import is_relayed_message
from core.conversation.request_coverage import markdown_fences
from core.dialogue.referents import AURA, OWNER, speaker_of
from core.dialogue.shared_history import _content_words
from core.language.typography import fold_typography, quotation_spans

_REPORT = re.compile(
    r"\b(?P<person>i|you)(?:['’]ve\s+|\s+(?:(?:had|have)\s+)?)"
    r"(?:(?:just|already|actually|earlier|previously|originally|explicitly|literally)\s+)?"
    r"(?:said|wrote|stated|asked|remarked|mentioned|told\s+(?:me|you))"
    r"(?:\s+(?:earlier|previously|before|then|yesterday|just now|verbatim))?\s*[:,]?\s*\**\s*$",
    re.IGNORECASE,
)
_CONDITIONAL_REPORT = re.compile(
    r"\b(?:if|whether|unless|suppose|assuming|assume|imagine|consider|maybe|perhaps|pretend|"
    r"hypothetically|supposing|think|believe|guess|suspect|doubt|denied|deny|"
    r"never\s+(?:claimed|thought|said))"
    r"\s+(?:that\s+)?$",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.!?…](?:[\"'”’])?(?=\s|$)|\n\s*\n")
_LITERAL = re.compile(r"(`+)(?!`)[^\n]*?\1(?!`)|(?m:^[ \t]*>[^\n]*)")
_FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself"})
_SECOND_PERSON = frozenset({"you", "your", "yours", "yourself"})
_REVERSE_PERSON = {
    "i": "you", "me": "you", "my": "your", "mine": "yours", "myself": "yourself",
    "you": "i", "your": "my", "yours": "mine", "yourself": "myself",
}
_CONTRACTIONS = {"m": "am", "re": "are", "ve": "have", "ll": "will"}
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


@dataclass(frozen=True, slots=True)
class QuotedSpeechConflict:
    start: int
    end: int
    sentence_start: int
    sentence_end: int
    sentence: str
    quote: str
    claimed_speaker: str
    reason: Literal["other_speaker", "opposite_perspective", "unverified_direct_quote"]
    evidence_role: str
    evidence: str

    @property
    def contradicted(self) -> bool:
        return self.reason in {"other_speaker", "opposite_perspective"}


def _masked(text: str, spans: Iterable[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        chars[start:end] = ["\n" if char == "\n" else " " for char in chars[start:end]]
    return "".join(chars)


def _visible(text: str) -> str:
    text = _masked(text, ((fence.start, fence.end) for fence in markdown_fences(text)))
    return _masked(text, (match.span() for match in _LITERAL.finditer(text)))


def speaker_framing(text: str) -> str:
    """Keep speaker context outside quotations and code at its original offsets."""
    outside = _visible(text)
    return _masked(outside, quotation_spans(outside, include_unclosed=True))


def _sentence_spans(text: str, quotes: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    spans = []
    start = 0
    for boundary in _SENTENCE_END.finditer(text):
        low, high = boundary.span()
        if any(a < low < b and (high < b or text[high:].lstrip()[:1].islower()) for a, b in quotes):
            continue
        spans.append((start, high))
        start = high
    spans.append((start, len(text)))
    return tuple((a, b) for a, b in spans if text[a:b].strip())


def _words(text: str) -> tuple[str, ...]:
    words = []
    for token in _WORD.findall(fold_typography(text).lower()):
        person, _, suffix = token.partition("'")
        if person in _FIRST_PERSON | _SECOND_PERSON and suffix in _CONTRACTIONS:
            words.extend((person, _CONTRACTIONS[suffix]))
        else:
            words.append(token)
    return tuple(words)


def _address(words: tuple[str, ...], *, reverse: bool = False) -> tuple[str, ...]:
    # Keep tense while removing the agreement change imposed by I/you.
    addressed = []
    for index, word in enumerate(words):
        if index and words[index - 1] in {"i", "you"}:
            if word in {"am", "are"}:
                word = "am/are"
            elif word in {"was", "were"}:
                word = "was/were"
        addressed.append(_REVERSE_PERSON.get(word, word) if reverse else word)
    return tuple(addressed)


def _contains(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    return any(haystack[index:index + len(needle)] == needle
               for index in range(len(haystack) - len(needle) + 1))


@lru_cache(maxsize=256)
def _quoted_report_agent(before: str, after: str) -> str | None:
    """Bind the speaker of a direct report with the quote on either side."""
    from core.epistemics.what_a_sentence_says import acts_in, child_of, is_past
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import an_act_of

    before, after = before.strip(), after.strip()
    if len(before) + len(after) > 280 or "quotation" in _words(f"{before} {after}"):
        return None
    candidates = [f"{before.rstrip(',: ')} the quotation {after}".strip()]
    if not before and after:
        tail = after.lstrip(",").strip()
        detached = parse(tail)
        if detached is not None and len(sentences := tuple(detached.sents)) == 1:
            root = sentences[0].root
            if root.pos_ == "VERB":
                at = root.idx + len(root.text)
                candidates.append(f"{tail[:at]} the quotation{tail[at:]}")
    speakers = set()
    for words in candidates:
        if not words or words.rstrip().endswith("?"):
            continue
        document = parse(words)
        if document is None or len(sentences := tuple(document.sents)) != 1:
            continue
        root = sentences[0].root
        for event in acts_in(document):
            if (event.act != root or event.denied or not is_past(event) or event.of is None
                    or event.to is None or event.to.lower_ != "quotation"):
                continue
            if event.of.lower_ not in {"i", "me", "you"} or event.of.pos_ != "PRON":
                continue
            bound = {root, event.of, event.to, child_of(root, "agent"), child_of(event.to, "det")}
            bound.update(word for word in root.children if word.dep_ in {"aux", "auxpass"})
            if any(word not in bound and not word.is_punct for word in document):
                continue
            if an_act_of(root.lemma_, usually=True, most=8, communicate=0, write=0, say=0, speak=0, utter=0):
                speakers.add(OWNER if event.of.lower_ == "you" else AURA)
    return speakers.pop() if len(speakers) == 1 else None


def _requested_literal(reply: str, user_message: str, *, partial: bool = False) -> bool:
    if not user_message:
        return False
    from core.conversation.response_reliability_requests import requested_exact_reply_target
    from core.conversation.unbacked_work_claims import requests_authored_dialogue

    if requests_authored_dialogue(user_message):
        return True
    target = requested_exact_reply_target(user_message)
    return bool(target and (target.startswith(reply.strip()) if partial else target == reply.strip()))


def unfinished_quoted_speech_attribution(reply: str, *, user_message: str = "") -> bool:
    """A streaming snapshot ends inside an explicitly claimed historical quote."""
    visible = _visible(reply)
    completed = quotation_spans(visible)
    spans = quotation_spans(visible, include_unclosed=True)
    if completed == spans:
        return False
    first, _ = spans[-1]
    prefix = _masked(visible[:first], completed)
    report = _REPORT.search(prefix)
    return (report is not None and not _CONDITIONAL_REPORT.search(prefix[:report.start()])
            and not _requested_literal(reply, user_message, partial=True))


def quoted_speech_attribution_conflicts(
    reply: str, dialogue: Iterable[Mapping[str, str]], *, user_message: str = "",
) -> tuple[QuotedSpeechConflict, ...]:
    """Return bounded, role-bearing evidence relevant to explicit quote claims.

    Hypothetical speech, ambiguous short quotations and embedded examples are
    left alone. A quotation elsewhere in the claimed speaker's transcript
    makes authorship ambiguous and prevents an adverse attribution verdict.
    Only unquoted source material can establish conflicting provenance.
    """
    if '"' not in reply and "'" not in reply and "“" not in reply and "‘" not in reply:
        return ()
    visible = _visible(reply)
    quotes = quotation_spans(visible)
    if not quotes:
        return ()
    sentences = _sentence_spans(visible, quotes)
    outside_quotes = _masked(visible, quotes)
    candidates = []
    for first, last in quotes:
        sentence = next(((a, b) for a, b in sentences if a <= first < last <= b), None)
        if sentence is None:
            continue
        start, end = sentence
        prefix = outside_quotes[start:first]
        report = _REPORT.search(prefix)
        if outside_quotes[start:end].rstrip().endswith("?"):
            continue
        if report is None:
            claimed = _quoted_report_agent(prefix, outside_quotes[last:end])
            if claimed is None:
                continue
            at, stop = start + len(prefix) - len(prefix.lstrip()), end
        else:
            if _CONDITIONAL_REPORT.search(prefix[:report.start()]):
                continue
            claimed = AURA if report["person"].lower() == "i" else OWNER
            at, stop = start + report.start(), last
        quote = reply[first + 1:last - 1]
        words = _words(quote)
        if len(words) < 4 or len(_content_words(" ".join(words))) < 2 or not set(words) & (_FIRST_PERSON | _SECOND_PERSON):
            continue
        candidates.append((sentence, at, stop, quote, words, claimed))
    if not candidates or _requested_literal(reply, user_message):
        return ()

    sources, all_words = _role_sources(dialogue, user_message)
    found = []
    for sentence, at, stop, quote, words, claimed in candidates:
        start, end = sentence
        if any(_contains(source, words) for source in all_words[claimed]):
            continue
        evidence = _find_conflict(claimed, words, sources)
        if evidence is None:
            continue
        reason, role, passage = evidence
        while start < end and reply[start].isspace():
            start += 1
        while end > start and reply[end - 1].isspace():
            end -= 1
        found.append(QuotedSpeechConflict(
            at, stop, start, end, reply[start:end], quote,
            claimed, reason, role, passage,
        ))
    return tuple(found)


def _role_sources(
    dialogue: Iterable[Mapping[str, str]], user_message: str,
) -> tuple[list[tuple[str, str, tuple[str, ...]]], dict[str, list[tuple[str, ...]]]]:
    sources: list[tuple[str, str, tuple[str, ...]]] = []
    all_words: dict[str, list[tuple[str, ...]]] = {AURA: [], OWNER: []}
    for row in (*dialogue, {"role": "user", "content": user_message}):
        role = speaker_of({"role": row.get("role")})
        if role not in all_words:
            continue
        content = str(row.get("content") or "")
        if is_relayed_message(content):
            continue
        text = _visible(content)
        quotes = quotation_spans(text, include_unclosed=True)
        visible = _masked(text, quotes)
        sentences = _sentence_spans(text, quotes)
        # A reported quotation names a prior utterance. Repeating the
        # attribution cannot make it evidence of the claimed original.
        at = 0
        for first, last in quotes:
            all_words[role].append(_words(text[at:first]))
            containing = next(((a, b) for a, b in sentences if a <= first < last <= b), None)
            structural = (containing is not None
                          and _quoted_report_agent(visible[containing[0]:first], visible[last:containing[1]]))
            if _REPORT.search(visible[:first]) is None and not structural:
                all_words[role].append(_words(text[first + 1:last - 1]))
            at = last
        all_words[role].append(_words(text[at:]))
        for start, end in sentences:
            for part in re.split(r"\s{2,}|\n", visible[start:end]):
                if words := _words(part):
                    sources.append((role, part.strip(), words))
    return sources, all_words


def _find_conflict(
    claimed: str, words: tuple[str, ...], sources: list[tuple[str, str, tuple[str, ...]]],
) -> tuple[Literal["other_speaker", "opposite_perspective", "unverified_direct_quote"], str, str] | None:
    """Find a contradicting source or a role-specific reason to leave it open."""
    for role, text, prior in sources:
        if role != claimed and _contains(prior, words):
            return "other_speaker", role, text
    first_person = bool(set(words) & _FIRST_PERSON)
    if not first_person:
        return None
    reversed_words = _address(words, reverse=True)
    for role, text, prior in sources:
        if role == claimed and _contains(_address(prior), reversed_words):
            return "opposite_perspective", role, text
    # A non-verbatim synthesis can turn a prior description of the addressee
    # into a self-quotation. Shared vocabulary cannot prove that transformation
    # happened. Flag only the quotation as unverified when multiple anchors
    # occur in descriptions explicitly addressed to the other person.
    wanted = _content_words(" ".join(words))
    related: set[str] = set()
    passages = []
    for role, text, prior in sources:
        if role != claimed or not set(prior) & _SECOND_PERSON or set(prior) & _FIRST_PERSON:
            continue
        anchors = wanted & _content_words(" ".join(prior))
        if anchors - related:
            related.update(anchors)
            passages.append(text)
    if len(related) >= 2:
        return "unverified_direct_quote", claimed, "\n".join(passages)[:1200]
    return None
