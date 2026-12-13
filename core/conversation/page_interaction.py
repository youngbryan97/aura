"""A page can be READ, or it can be WORKED. They are different requests.

MEASURED live 2026-08-18. "go take it for real:
https://www.16personalities.com/free-personality-test — work through the whole
thing, answer every question as yourself" was classified as a search, because
`has_url` alone forces `requires_search`. The page was fetched, synthesis
produced nothing usable for "take the test", and the person got "I couldn't get
to an answer I'd stand behind on that one."

Search was never going to serve that request. A questionnaire's second screen
does not exist until you answer the first, so there is nothing to fetch and
nothing to summarise — the answer has to be produced by acting.

The distinction is one this runtime already draws one layer down, in
BrowserAuthority: a read needs no lease, while a click "changes state on the far
side and needs a lease". This is that same line, applied where the request is
classified rather than where it is executed.

Retrieval phrasings stay with search, which serves them better. What this
recovers is only the case search cannot serve at all.
"""

from __future__ import annotations

import functools
import logging
import re
from typing import Any

from core.runtime.what_this_turn_asks import asked_by, licensed, was_not_read

logger = logging.getLogger(__name__)

__all__ = ["page_interaction_target", "asks_to_act_on_a_page"]

#: A page named outright. Callers need where it starts, not merely that it is
#: present, because that is the page to open.
_EXPLICIT_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)

#: A site named as a place, without a link: "on openpsychometrics.org", "at
#: www.example.co.uk", "go to example.com". Named that way it is where the
#: request is to be done, and she can find the rest from its front page. The
#: preposition is what makes it a place: "setup.py" alone is a file, and
#: "run setup.py" names nothing to open.
_NAMED_SITE_RE = re.compile(
    r"\b(?:on|at|from|via|visit|to|open)\s+((?:www\.)?(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"([a-z]{2,24}))\b(?![./-]\w)",
    re.IGNORECASE,
)

#: Endings that name a file far more often than a country: a place given as
#: one of these is left alone.
_FILE_ENDINGS = frozenset(
    "py js ts md txt json csv pdf png jpg jpeg gif html htm yaml yml toml sh rb "
    "rs go java kt swift cpp log zip doc docx xls xlsx ppt pptx".split()
)

#: Verbs that change something on the far side of a page rather than read it.
#:
#: Deliberately about the ACT, not about any site or task. "Take a personality
#: test" is not a category here; "take", "complete", "submit" and "answer" are
#: things one does to a page, and a checkout, a survey, a signup wizard and a
#: booking flow are all the same request wearing different nouns.
_INTERACTION_VERB_RE = re.compile(
    r"\b(?:take|complete|finish|fill(?:\s+(?:in|out))?|answer|submit|apply|"
    r"sign\s*(?:up|in)|log\s*in|register|book|order|buy|checkout|check\s+out|"
    r"vote|rate|review|post|comment|subscribe|unsubscribe|click|select|choose|"
    r"toggle|enable|disable|configure|set\s+up|walk\s+through|work\s+through|"
    r"go\s+through|play|solve|do\s+it|do\s+the)\b",
    re.IGNORECASE,
)

#: What comes before an interaction word when it is not an instruction to her:
#: an infinitive inside a question about whether to act ("whether to sign up"),
#: somebody else's action ("before I buy it"), or a determiner, which makes the
#: word a noun and not a verb at all ("the checkout page", "your order").
#: "you" is not here, because "you should take it" is an instruction.
_NOT_TOLD_TO_HER_RE = re.compile(
    r"(?:\bto|\bi|\bwe|\bthey|\bhe|\bshe|\bsomeone|\bpeople"
    r"|\bthe|\ba|\ban|\bthis|\bthat|\bmy|\byour|\btheir|\bits|\bno|\bany)"
    r"\s+$",
    re.IGNORECASE,
)

#: Phrasings that are unambiguously about getting the page's CONTENT back. When
#: one of these is present the request is retrieval even if an action verb also
#: appears — "read it and tell me whether to sign up" is a reading.
_RETRIEVAL_RE = re.compile(
    r"\b(?:summari[sz]e|summary of|what does .{0,20}say|tell me about|"
    r"read (?:me |out )?(?:it|the|this|that)|look up|find out|research|"
    r"what'?s on|quote)\b",
    re.IGNORECASE,
)


def front_page_named(text: Any) -> str:
    """The front page of a site the text names by name, or of the one the conversation was at that it goes on with;
    "" when it names none (core/intent/asks_to_go_online.py)."""
    from core.intent.asks_to_go_online import site_named

    return site_named(text) or the_conversations_place(text)


def _their_earlier_requests(_text: str) -> list[str]:
    """Read earlier user speech inside the admitted conversation."""
    from core.conversation.delivered_history import VISIBLE_CONVERSATION_EXCHANGES
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.persistence import get_persistence
    from core.conversation.session_scope import (
        LOCAL_OWNER_CONVERSATION_ID,
        current_conversation_session,
    )

    scope = current_shared_past_scope()
    session = current_conversation_session()
    if scope is not None:
        if not scope.session_id or not scope.principal_id or not scope.principal_surface:
            return []
        if session and session != scope.session_id:
            return []
        session = scope.session_id
        principal, surface, before = scope.principal_id, scope.principal_surface, scope.admitted_at
    elif session == LOCAL_OWNER_CONVERSATION_ID:
        principal, surface, before = LOCAL_OWNER_CONVERSATION_ID, "owner", None
    else:
        return []
    try:
        turns = get_persistence().get_session_history(
            session, limit=VISIBLE_CONVERSATION_EXCHANGES, principal_id=principal,
            principal_surface=surface, before=before, role="user", include_work_notices=False, for_recall=True,
        )
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        from core.runtime.errors import record_degradation

        record_degradation("page_interaction", exc, severity="info", action="read the request without the conversation")
        return []
    return [content for turn in turns if (content := str(turn.get("content") or "").strip())]


def the_conversations_place(text: Any) -> str:
    """The page a request that names none means, from the conversation: the latest place an earlier message named, when
    what this request asks for is done there, read by meaning (core/epistemics/where_a_request_is_done.py).

    LIVE 23 November 2026, "Open En Croissant and play a game of chess against Stockfish" went to gmail.com, lichess.org
    and linkedin.com: a résumé pasted earlier held an address at gmail.com and a link at linkedin.com, and both it and
    the request held a word from one list ("game", "play"). A request naming a program on this machine is that
    program's, and one that names no place goes on with a page only where the reader says it is done there.
    """
    from core.epistemics.where_a_request_is_done import continues_there, program_it_names
    from core.intent.asks_to_go_online import place_named

    body = str(text or "")
    if not body.strip() or place_named(body) or program_it_names(body):
        return ""
    place, said = _the_latest_place_named(_their_earlier_requests(body))
    if not place or not _asked_to_act(body):
        return ""
    return place if continues_there(said, body, place) else ""


def _the_latest_place_named(earlier: list[str]) -> tuple[str, str]:
    """The front page of the latest place a message in ``earlier`` (oldest first) names, and that message; ("", "")."""
    from core.intent.asks_to_go_online import place_named

    for said in reversed(earlier):
        place = place_named(said)
        if place:
            return place, said
    return "", ""


def _asked_to_act(body: str) -> bool:
    """Whether the request asks her to do something, by her reading of the turn where there is one
    (core/runtime/what_this_turn_asks.py), and by its grammar where there is not."""
    if was_not_read(body):
        return False
    read = asked_by(body)
    if read is not None:
        return read.acts
    return _she_is_asked_to_do_it(body)


def _she_is_asked_to_do_it(body: str) -> bool:
    """Whether the request tells her to do something, rather than asking about what was done: "did you like that
    video?" names a video and asks her to go nowhere."""
    if _told_to_do_it(body):
        return True
    try:
        from core.conversation.request_mood import (
            RequestMood,
            assess_request_mood,
            shaped_as_an_order,
        )

        verdict = assess_request_mood(body)
        return verdict.mood is RequestMood.DIRECTIVE or any(map(shaped_as_an_order, verdict.ambiguous_clauses))
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.warning("Whether she is asked to do it could not be read, so she is not: %s", exc)
        return False


def page_interaction_target(text: Any) -> str:
    """The page this request wants ACTED ON, or "" when it wants reading.

    Both halves are required. A URL with no action verb is a page to read; an
    action verb with no URL names no page to open and belongs to whatever other
    routing the turn would have had. A site named as a place counts as its
    front page, and a request naming no place that goes on with what the
    conversation was doing on a page means that page's site.
    """
    # A turn read as asking for something no page is worked for (a program, a document read, a search of its own, talk)
    # has no page to work, whatever its words name. LIVE 23 November 2026 a request for jobs with a resume beside it
    # opened gmail.com, because the resume holds an address, and 378 s there was marked as done.
    if licensed(text, "on_machine", "sent", "known", "kept") is False:
        return ""
    return _the_page_it_names(text) or the_conversations_place(text)


def _the_page_it_names(text: Any) -> str:
    """The page this request, read by itself, wants acted on; ""."""
    body = str(text or "")
    match = _EXPLICIT_URL_RE.search(body)
    if match:
        page = match.group(0).rstrip(".,;:!?")
    else:
        # A site named without its link. Where on it the thing is, she finds
        # from its front page: "take the X test on a-site.org" named the site
        # and the test and no address, and was answered in conversation
        # instead of being done (live, 26 Sep).
        page = ""
        for named in _NAMED_SITE_RE.finditer(body):
            if named.group(2).lower() not in _FILE_ENDINGS:
                page = "https://" + named.group(1).rstrip(".").lower()
                break
        if not page:
            # Or named as people name it, "Go to YouTube": its front page.
            from core.intent.asks_to_go_online import site_named

            page = site_named(body)
        if not page:
            return ""
    # An interaction word she was not told to act on is not a request to act.
    # A bare match let "what does the sign up flow on example.com look like" —
    # a question about a page, with "sign up" as a noun in it — name a page to
    # be worked.
    if _told_to_do_it(body) or _asked_to_use_it(body):
        return page
    return ""


#: What a request that wants a page USED says, as a sentence her reader can test
#: a request against. One sentence for every kind of page work, so nothing here
#: names a verb, a site or a task.
_USE_IT = "The speaker wants the listener to do something on the website."

#: Asking only for what a page already says. Kept narrow on purpose: "find out"
#: is not here, because "find out your type on a-site.org" is a test to take.
_READS_ONLY_RE = re.compile(
    r"\b(?:summari[sz]e|summary of|what does .{0,20}say|tell me about|"
    r"read (?:me |out )?(?:it|the|this|that|what)|look up|research|what'?s on|quote)\b",
    re.IGNORECASE,
)

#: A question that opens like one: about a page rather than an instruction,
#: unless its mood says it asks her to act ("can you do the test on ...?").
_OPENS_AS_A_QUESTION_RE = re.compile(
    r"^\s*(?:what|who|whom|whose|which|where|when|why|how|is|are|was|were|does|do|"
    r"did|should|would|could|can|will|has|have)\b",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=256)
def _asked_to_use_it(body: str) -> bool:
    """Whether the request, read for what it means, asks her to use the page.

    The verbs above are one way of saying it and people have a hundred. Measured
    2 October 2026 on requests that name a site: the verb list sent 22 of 35
    held-out requests the right way, and missed "go to openpsychometrics.org and
    find out your type", "head over and work your way through the test",
    "try out the quiz", "see what type you get" — each answered in conversation
    instead of done. Read by meaning, with the narrow reading veto below, 33 of
    35 went the right way.

    Sending a reading to the lane that acts costs time; sending a task to the
    lane that reads loses the task. So the reader decides only what the words
    leave open, and a request that only asks what a page says, or a question
    that is not asking her to act, stays a reading.
    """
    if _READS_ONLY_RE.search(body):
        return False
    try:
        from core.conversation.request_mood import RequestMood, assess_request_mood

        directive = assess_request_mood(body).mood is RequestMood.DIRECTIVE
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.warning("The request's mood could not be read, so it is not taken as an order: %s", exc)
        directive = False
    if not directive and (body.strip().endswith("?") or _OPENS_AS_A_QUESTION_RE.match(body)):
        return False
    try:
        from core.self.how_her_words_stand import chance_it_follows

        chance = chance_it_follows(body, _USE_IT)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.warning("Whether the request follows from using it could not be read, so it does not: %s", exc)
        return False
    # More likely than not, which is the only line that needs no choosing.
    return chance is not None and chance > 0.5


def _told_to_do_it(body: str) -> bool:
    """Whether an interaction verb here is an instruction given to HER.

    The retrieval veto above exists so that asking about a page is not sent to
    the lane that acts on one, and "read it and tell me whether to sign up" is
    the case it was written for: the reading is the request and the signing up
    is what she is being asked about.

    It vetoed the opposite case just as hard. LIVE 2026-09-29: "Take the Open
    Extended Jungian Type Scales personality test on openpsychometrics.org …
    When you get your result, read it and tell me whether you think it is
    accurate about you." The same request without its last sentence routed to
    the lane that can work a page; with it, two words — "read it" — sent the
    whole thing to retrieval, and she answered in prose that she could not take
    a test she had not walked through. The more completely the request was
    described, the less of it was recognised.

    A result does not exist until the work is done, so reading one cannot be
    served by fetching. What separates the two is not which clause comes first
    but whether she is being TOLD to do the thing: an imperative, or "you" and a
    verb. An infinitive in a question about whether to act is not, and neither is
    something the person says they will do themselves.
    """
    for found in _INTERACTION_VERB_RE.finditer(body):
        if not _NOT_TOLD_TO_HER_RE.search(body[: found.start()]):
            return True
    return False


def asks_to_act_on_a_page(text: Any) -> bool:
    """Whether this turn is an interaction with a page rather than a lookup."""
    return bool(page_interaction_target(text))
