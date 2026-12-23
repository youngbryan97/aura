"""Local ellipsis as a relation between spans in the person's current turn.

The fragment is what was said. Replacing a parallel constituent gives one
possible reading for conversation, never a new request or an action argument.
A bare continuation of a statement could also rename what was just mentioned.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from core.conversation.quoted_speech_attribution import speaker_framing
from core.language.english_grammar import parse

_LIMIT = 4096
_FOLLOWING_PHRASE = re.compile(r"[.?!]\s+[^.!?\n]{1,90}(?:[.?!]|$)")
_NOMINAL = {"NOUN", "PROPN"}
_POSITIONS = {
    "attr": _NOMINAL,
    "obj": _NOMINAL,
    "dobj": _NOMINAL,
    "acomp": {"ADJ"},
    "prep": {"ADP"},
}


@dataclass(frozen=True, slots=True)
class Reading:
    antecedent: tuple[int, int]
    replaced: tuple[int, int]
    fragment: tuple[int, int]
    role: str
    possible_relation: str
    possible_reading: str


def may_have_fragments(text: str) -> bool:
    return len(text) <= _LIMIT and bool(_FOLLOWING_PHRASE.search(text))


def _candidate(source: str, basis: Any, phrase: Any) -> Reading | None:
    """Only the final direct complement, with no competing parallel slot."""
    words = [w for w in phrase if not w.is_punct and not w.is_space]
    if not words or len(words) > 12 or any(w.pos_ in {"VERB", "AUX"} for w in words):
        return None
    asking = basis.text.rstrip().endswith("?")
    if asking != phrase.text.rstrip().endswith("?"):
        return None
    # A correction can supersede the preceding value. Folding it into
    # an additive reading would reverse its meaning.
    if words[0].pos_ == "INTJ" or words[0].lower_ in {"no", "actually", "instead", "rather"}:
        return None
    connector = words[0].lower_ if words[0].pos_ == "CCONJ" else ""
    if connector:
        words = words[1:]
    if not words or connector not in {"", "and", "or"}:
        return None
    slots = [w for w in basis if phrase.root.pos_ in _POSITIONS.get(w.dep_, ())]
    if len(slots) != 1:
        return None
    head = slots[0]
    if any(w.dep_ in {"conj", "neg", "relcl", "advcl", "csubj", "parataxis"} for w in basis):
        return None
    if head.dep_ == "prep" and head.head != basis.root and head.head.dep_ != "nsubj":
        return None
    subtree = [w for w in head.subtree if not w.is_punct and not w.is_space]
    if not subtree or subtree[-1] != [w for w in basis if not w.is_punct and not w.is_space][-1]:
        return None
    if any(w.lemma_ in {"no", "neither", "none"} for w in subtree):
        return None
    start, end = subtree[0].idx, subtree[-1].idx + len(subtree[-1])
    if start <= basis.start_char or source[start - 1] not in " \t":
        return None
    tail = source[words[0].idx:words[-1].idx + len(words[-1])]
    if words[0].pos_ not in {"PROPN", "NOUN"} and (not words[0].is_upper or words[0].pos_ == "DET"):
        tail = tail[:1].lower() + tail[1:]
    if not asking and not connector and not any(w.lower_ in {"too", "also"} for w in words):
        relation = "restatement_or_addition"
    else:
        relation = "alternative" if connector == "or" else ("follow_up" if asking else "addition")
    return Reading(
        (basis.start_char, basis.end_char), (start, end), (phrase.start_char, phrase.end_char),
        head.dep_, relation, source[basis.start_char:start] + tail + ("?" if asking else "."),
    )


def fragment_readings(text: str) -> tuple[Reading, ...]:
    if not may_have_fragments(text):
        return ()
    visible = speaker_framing(text)
    document = parse(visible)
    if document is None:
        return ()
    found = []
    basis = None
    for span in document.sents:
        start, end = span.start, span.end
        while start < end and document[start].is_space:
            start += 1
        while start < end and document[end - 1].is_space:
            end -= 1
        if start == end:
            continue
        sentence = document[start:end]
        if basis is not None and "\n\n" in text[basis.start_char:sentence.end_char]:
            basis = None
        if text[sentence.start_char:sentence.end_char] != sentence.text or not sentence.text.strip():
            basis = None
            continue
        if any(w.pos_ in {"AUX", "VERB"} for w in sentence):
            subject = any(w.dep_ in {"nsubj", "nsubjpass"} and w.head == sentence.root for w in sentence)
            basis = sentence if subject and len(sentence.text) <= 240 else None
            continue
        if basis is None:
            continue
        if visible[basis.end_char:sentence.start_char] != text[basis.end_char:sentence.start_char]:
            basis = None
            continue
        candidate = _candidate(text, basis, sentence)
        if candidate is None:
            basis = None
        else:
            found.append(candidate)
    return tuple(found)


def may_be_a_question_fragment(text: str) -> bool:
    """A short opening question can borrow an uninterrupted earlier frame."""
    return len(text) <= _LIMIT and bool(re.match(r"[^.!?\r\n]{1,89}\?", text.lstrip()))


def _read_across_turns(text: str) -> list[dict[str, Any]]:
    from core.conversation.rolling_dialogue import MAX_PAIRS, current_dialogue

    window = current_dialogue()
    if window is None or not may_be_a_question_fragment(text):
        return []
    previous = []
    for distance in range(1, min(MAX_PAIRS, len(window.messages) // 2) + 1):
        opening = len(window.messages) - 2 * distance
        (speaker, said, _), (reply_speaker, _, _) = window.messages[opening:opening + 2]
        if ((speaker, reply_speaker) != ("user", "assistant") or opening + 1 in window.nonclosing_replies
                or len(said) > 240 or not said.endswith("?") or said.count("?") != 1):
            break
        previous.insert(0, said)
        prefix = " ".join(previous) + " "
        anchor = (0, len(said))
        links = [reading for reading in fragment_readings(prefix + text) if reading.antecedent == anchor]
        # An intervening question must itself carry this frame. Never skip
        # an unanswered, quoted or unrelated turn to mine an older topic.
        start = len(said) + 1
        intervals = {link.fragment for link in links}
        for carried in previous[1:]:
            if (start, start + len(carried)) not in intervals:
                break
            start += len(carried) + 1
        else:
            readings = []
            for link in links:
                if link.fragment[0] < len(prefix):
                    continue
                readings.append({
                    **asdict(link),
                    "fragment": tuple(bound - len(prefix) for bound in link.fragment),
                    "antecedent_source": "previous_user_message",
                    "prior_exchange_distance": distance,
                })
            if readings:
                return readings
    return []


def conversation_readings(text: str) -> str:
    """Structured alternatives for the reply paths alone, bounded at whole records."""
    borrowed = _read_across_turns(text)
    local = [asdict(item) for item in fragment_readings(text)]
    if not borrowed and not local:
        return ""
    if borrowed:
        for reading in local:
            reading["antecedent_source"] = "current_user_message"
    return json.dumps({
        "source": "current_user_message_and_delivered_dialogue" if borrowed else "current_user_message",
        "kind": "possible_fragment_readings",
        "authority": "interpretation_only",
        "alternatives": (borrowed + local)[:5],
    }, ensure_ascii=False)
