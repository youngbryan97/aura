"""Find evidence for an ironic reading in an attributed exchange."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from core.language.contextual_usage import UsageEvent, UsageRelation
from core.language.pragmatic_evidence import compare_echoed_claims

_NAME = r"[^\W\d_][\w-]*(?: [^\W\d_][\w-]*){0,3}?"
_QUOTE = re.compile(
    rf'\s*(?P<speaker>{_NAME}) (?:(?:told|said to) (?P<audience>{_NAME})|said|replied|answered),?\s*'
    r'(?:"(?P<straight>[^"\n]+)"|“(?P<curly>[^”\n]+)”)'
    r"\.?(?=\s|$)", re.I,
)
_OBSERVED = re.compile(
    rf"\s*(?P<observer>{_NAME}) (?:saw|observed|checked and saw) that (?P<claim>[^.?!;\n]+)\.", re.I,
)
_ASKED = re.compile(
    rf"(?:(?:was (?P<person>{_NAME}) being (?:ironic|sarcastic))|"
    rf"(?:what (?:supports|suggests) (?:an ironic|a sarcastic) reading of (?P<owner>{_NAME})['’]s reply))\?",
    re.I,
)
_STATE = re.compile(
    rf"(?P<subject>{_NAME}) (?:is|was|are|were) (?P<denied>not )?(?P<state>[^\W\d_][\w-]*)",
    re.I,
)
_NONFACTUAL = re.compile(
    r"\b(?:i|me|my|mine|we|us|our|you|your|he|she|it|they|their|his|her|its|here|there|"
    r"if|can|would|might|perhaps|maybe|almost|always|usually|never|still|no|"
    r"today|yesterday|tomorrow|now|then)\b",
    re.I,
)


@dataclass(frozen=True, slots=True)
class DialogueContrast:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str
    resolved: bool


def _relation(words: str, source: str, ordinal: int, kind: str) -> UsageRelation | None:
    text = " ".join(words.rstrip(".! ").casefold().split())
    state = _STATE.fullmatch(text)
    if not state or _NONFACTUAL.search(text) or state["state"] == "not":
        return None
    return UsageRelation(
        state["subject"].removeprefix("the "), "state", state["state"], "supplied_exchange",
        kind, source, ordinal, polarity=not state["denied"],
    )


def _episode(body: str) -> tuple[list[dict[str, Any]], list[str], str] | None:
    seen, excerpts, recipient_by_source = [], {}, {}
    at = 0
    while at < len(body) and body[at:].strip():
        if len(seen) >= 24:
            return None
        spoken = _QUOTE.match(body, at)
        observed = _OBSERVED.match(body, at) if not spoken else None
        if spoken:
            excerpt = spoken["straight"] or spoken["curly"]
            author, who_heard, kind = spoken["speaker"], spoken["audience"], "claim"
            stop = spoken.end()
        elif observed:
            excerpt = observed["claim"]
            author = who_heard = observed["observer"]
            kind, stop = "observation", observed.end()
        else:
            return None
        source = f"passage-{len(seen) + 1}"
        ordinal = len(seen) + 1
        relation = _relation(excerpt, source, ordinal, kind)
        if relation is None:
            return None
        excerpts[source] = excerpt.rstrip(".! ")
        recipient_by_source[source] = who_heard.casefold() if who_heard else None
        seen.append(UsageEvent.from_text(source, "supplied_exchange", excerpt, speaker=author,
                                         observed_at=ordinal, relations=(relation,)))
        at = stop
    if not seen or seen[-1].relations[0].kind != "claim":
        return None
    focal = seen[-1]
    heard = [(event, event.observed_at) for event in seen[:-1]
             if recipient_by_source[event.source_id] == focal.speaker.casefold()]
    contrasts = compare_echoed_claims(focal, heard, as_of=focal.observed_at)
    contradicted = [excerpts[source] for contrast in contrasts for source in contrast["contradicting_observations"]]
    return list(contrasts), contradicted, focal.speaker


def asked_about_dialogue_contrast(text: str) -> DialogueContrast | None:
    """Ground a reading in what the speaker heard and saw in the supplied scene."""
    if not 0 < len(text) <= 4096 or text.count("?") != 1:
        return None
    boundary = re.search(r"(?:[.”\"]\s+|\n+)(?=(?:Was|What)\b)", text, re.I)
    if boundary is None or not (asked := _ASKED.fullmatch(text[boundary.end():].strip())):
        return None
    # Keep the period on the last observation and the closing quote on the last speech.
    body = text[:boundary.end()].rstrip()
    try:
        episode = _episode(body)
    except ValueError:
        return None
    if episode is None:
        return None
    contrasts, counterevidence, speaker = episode
    if (asked["person"] or asked["owner"]).casefold() != speaker.casefold():
        return None
    if any(contrast["status"] == "disputed" for contrast in contrasts):
        answer = f"The scene gives {speaker} conflicting evidence about the echoed statement."
        how = "The passage leaves the speaker’s intent open."
    elif contrasts:
        observed = " and ".join(f"“{part}”" for part in dict.fromkeys(counterevidence))
        answer = f"An ironic reading is plausible. {speaker} echoes a statement they heard. Their observation was {observed}."
        how = "The passage shows the contrast and leaves the speaker’s intent open."
    else:
        answer = f"The passage leaves open whether {speaker} was being sarcastic."
        how = "It establishes no echo contradicted by an observation available to that speaker."
    span = boundary.end(), len(text.rstrip())
    return DialogueContrast(((span, answer),), how, resolved=asked["owner"] is not None)
