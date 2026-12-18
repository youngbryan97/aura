"""Reading a goal that has to be watched out of what somebody asked for.

Most requests name an action: open this, write that, move the other. Some
name a condition instead — keep going until, wait for it to finish, step
through until it says done — and those cannot be satisfied by any single
action. The desktop planner had no way to express one, so it planned the
first action it recognised and reported the objective complete.

What separates the two is structural, not a matter of phrasing. A watched
goal carries something to keep doing and a condition that ends it. Both have
to be present: "open Chrome until it opens" is one action, and "keep going"
with no end is a request nobody can accept. When either is missing this
returns nothing and the ordinary planner handles the request.

The condition is what the screen will say when the goal is reached, which is
the only kind of finishing test a watching loop can check. Pulling it out of
the request means a person never has to phrase it as one.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.conversation.request_mood import assess_request_mood
from core.conversation.word_markers import names_any
from core.runtime.errors import record_degradation

logger = logging.getLogger(__name__)

#: Cues that something is to be kept up rather than done once.
#:
#: Patterns rather than phrases, because the same continuation arrives in any
#: number of shapes: keep going, keep playing, keep refreshing, keep waiting.
#: A literal list of those missed "keep waiting until" and "play 2048 in
#: Chrome until" on the first try, which is the failure mode of every fixed
#: phrase list — it recognises the example it was written from.
_RESUMING = re.compile(r"\b(?:resume|continue|pick\s+up\s+where\s+you\s+left\s+off)\b", re.IGNORECASE)
CONTINUING: tuple[str, ...] = (
    r"\bkeep\s+(?:\w+ing|at\s+it|going)\b",
    r"\bkeeps?\s+on\b",
    r"\bplay(?:ing|s)?\b",
    r"\bstep(?:ping)?\s+through\b",
    r"\b(?:watch|wait)(?:ing|es)?\s+(?:for|until|till)\b",
    r"\bmonitor(?:ing|s)?\b",
    r"\bstick\s+with\b",
    r"\bcarry\s+on\b",
    # For as long as something lasts, not "as long as it is under ten minutes", which says which one: LIVE 8 November
    # 2026, rehearsal 10, "Pick whichever short you want, as long as it is under ten minutes" was kept at as a game, 200
    # key presses into her own window.
    r"\bas\s+long\s+as\s+(?:possible|(?:you|we|i|she|he|they)\s+(?:can|could|like|want|need|are\s+able)|"
    r"(?:it|that|this|they)\s+(?:takes?|lasts?|runs?|keeps?\s+going|goes\s+on|plays?))\b",
    r"\b(?:over\s+and\s+over|repeatedly|again\s+and\s+again)\b",
    r"\buntil\s+you\s+(?:get|reach|hit|see)\b",
)
_CONTINUING_RE = tuple(re.compile(pattern, re.IGNORECASE) for pattern in CONTINUING)

#: Words that introduce the condition which ends the watching, by saying WHEN.
UNTIL = ("until", "till", "til", "up to", "as soon as", "once you", "when you", "when it", "once it")

#: Words that introduce it by naming what is being AIMED AT.
#:
#: A finish can be said either way and they mean the same thing: "play until
#: you get a 256 tile" and "play it and get to a 256 tile" are one request.
#: LIVE 2026-08-26: the second was not recognised as a goal to keep at, so it
#: never reached the lane that plays anything — it was answered with a web
#: search while the board sat untouched. The capability was there; the
#: phrasing could not reach it.
AIMING_AT = (
    "get to", "gets to", "getting to", "get me to", "reach", "reaches", "reaching",
    "get a", "get an", "get the", "make a", "make an", "make the", "hit a", "hit an",
    "hit the", "score a", "score an", "score the", "up to a", "to a", "to an",
)
#: A browser's own furniture repeats page words in the tab strip and the
#: address bar, so a condition matched anywhere on screen can be satisfied by
#: the title before anything happens. Content starts below the chrome.
CHROME_BAND_TOP = 0.12
BROWSERS = ("chrome", "safari", "firefox", "edge", "arc", "brave", "opera")
#: Keys a task is about when it is played rather than filled in.
BOARD_KEYS = ("up", "down", "left", "right")
FORM_KEYS = ("tab", "return")
#: How long a watched goal runs before it stops itself.
#:
#: One number, read by everything that has to agree about it: the pursuit
#: that bounds itself, the action that wraps it, and the task that waits for
#: the action. When they disagreed the outermost one won, and a run that was
#: playing correctly was cancelled and reported as "Completed 0/0 steps".
PURSUIT_SECONDS = 600.0

#: The most anyone is asked to wait for one watched goal.
PURSUIT_CEILING_S = 3600.0

#: How many cycles a watched goal is allowed. This is the real bound on the
#: work: seconds are only how long that many cycles take.
PURSUIT_CYCLES = 200

#: The most cycles a goal with a named end is given: the most a pursuit
#: accepts. What stops it sooner is the end being met, or no progress.
UNTIL_IT_IS_MET_CYCLES = 2000

#: What one cycle of a pursuit has been measured taking on this machine.
_A_CYCLE: dict[str, float] = {"seconds": 0.0}
_CYCLE_MEASUREMENT = "completed_action_cycle"

#: What one move of a game played within a pursuit has been measured taking: her turn and the other side's answer.
#: A game is played inside one cycle of its pursuit and is not counted among them (a_cycle_took); its moves are its
#: own cycles, and what it may take to come to its end is that many of them.
_A_MOVE: dict[str, float] = {"seconds": 0.0}
_MOVE_KEPT_AS = "a_move_of_a_game"


#: Where what a cycle costs is kept between runs.
#:
#: Held in a process only, this is forgotten at every restart, so the first
#: watched goal after one always asks for the budget written down rather than
#: the one measured — and the first is usually the one somebody is watching.
#: Set to send it somewhere else. Left alone in the live runtime; a test
#: that wants its own file names one here.
_MEASURED_AT: Path | None = None


def _measured_at() -> Path:
    if _MEASURED_AT is not None:
        return _MEASURED_AT
    from core.runtime.state_ownership import state_root

    return state_root() / "state" / "pursuit_cycle_seconds.json"


def a_cycle_took(seconds: float) -> None:
    """Record the measured cost of a completed outer action cycle."""
    spent = float(seconds or 0.0)
    if not math.isfinite(spent) or spent <= 0.0:
        return
    before = _remembered()
    _A_CYCLE["seconds"] = spent if before <= 0.0 else before * 0.7 + spent * 0.3
    _write_down()


def a_move_of_a_game_took(seconds: float) -> None:
    """Record what a move of a game took, her turn and their answer together, as measured over a stretch of play."""
    spent = float(seconds or 0.0)
    if not math.isfinite(spent) or spent <= 0.0:
        return
    before = seconds_a_move_of_a_game()
    _A_MOVE["seconds"] = spent if before <= 0.0 else before * 0.7 + spent * 0.3
    _write_down()


def a_stretch_of_play_took(seconds: float, moves: int) -> None:
    """Record what a move of a game took over a stretch of it: her turns and their answers together, shared over the
    moves she made in it. What a game may take to come to its own end is counted in its moves (time_until_met)."""
    if moves > 0:
        a_move_of_a_game_took(float(seconds) / moves)


def _held() -> dict[str, Any]:
    """What was kept by this run or the last one, or nothing."""
    try:
        held = json.loads(_measured_at().read_text())
    # not a failure: nothing measured yet, in this process or the last one.
    except (OSError, ValueError, TypeError):
        return {}
    return held if isinstance(held, dict) else {}


def _kept(held: dict[str, Any], key: str) -> float:
    try:
        kept = float(held.get(key) or 0.0)
    # not a failure: a value that is not a number was never a measurement, and 0.0 says nothing was measured.
    except (TypeError, ValueError):
        return 0.0
    return kept if math.isfinite(kept) and kept > 0.0 else 0.0


def _remembered() -> float:
    """What a cycle cost, from this process or from the last one."""
    if _A_CYCLE["seconds"] > 0.0:
        return _A_CYCLE["seconds"]
    held = _held()
    if held.get("measurement") == _CYCLE_MEASUREMENT:
        _A_CYCLE["seconds"] = _kept(held, "seconds")
    return _A_CYCLE["seconds"]


def seconds_a_move_of_a_game() -> float:
    """What a move of a game took, as measured, from this process or the last one; 0.0 where never measured."""
    if _A_MOVE["seconds"] <= 0.0:
        _A_MOVE["seconds"] = _kept(_held(), _MOVE_KEPT_AS)
    return _A_MOVE["seconds"]


def _write_down() -> None:
    """Keep both measurements where the next run can read them."""
    cycle, move = _remembered(), seconds_a_move_of_a_game()
    try:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        with local_internal_governed_scope(
            "watched_goal.cycle_cost",
            domain="state_mutation",
            constraints={"path": str(_measured_at())},
        ):
            get_file_write_gateway().ensure_directory(
                _measured_at().parent, source="watched_goal"
            )
            get_file_write_gateway().write_text(
                _measured_at(),
                json.dumps({"measurement": _CYCLE_MEASUREMENT, "seconds": cycle, _MOVE_KEPT_AS: move}),
                source="watched_goal.cycle_cost",
            )
    except Exception as exc:  # noqa: BLE001 - measuring is not the task
        record_degradation(
            "watched_goal", exc, severity="info", action="kept a cycle cost in memory only"
        )


def seconds_a_cycle() -> float:
    """How long one cycle takes, as measured, or nothing if never measured."""
    return _remembered()


def time_for(cycles: int = PURSUIT_CYCLES) -> float:
    """Long enough to make the moves she is allowed to make.

    The flat number was chosen when a cycle was a keystroke and a glance. A
    cycle now reads the screen, grades the last prediction, and often thinks
    in words, and measured live 2026-08-26 it takes about fourteen seconds —
    so the same budget bought a sixth of the play it was written for, and a
    run that was building a 128 into the corner was stopped at move 43 of a
    game that needs a hundred and fifty.

    What bounds the work is the cycle count. Seconds are only how long that
    many cycles take, and she now knows how long that is.
    """
    measured = seconds_a_cycle()
    if measured <= 0.0:
        return PURSUIT_SECONDS
    return max(PURSUIT_SECONDS, min(PURSUIT_CEILING_S, float(cycles) * measured))


def time_for_a_game() -> float:
    """How long a game against another side is paced over: the most anyone is asked to wait for one watched goal.

    A game's turns are not a pursuit's cycles, and how long she thinks on each is what decides it. LIVE 13 and 14
    December 2026 against Stockfish at full strength, her games were paced over this hour, through a cycle written
    down as 875 s that reached the ceiling: about 60 s a move, 29 to 39 plies deep by her eleventh to fortieth moves,
    and four draws in five games. From 18:29 on 14 December that cycle was no longer read, the pace fell to the 600 s
    a pursuit is given with none measured, 9.1 s a move and 21 to 26 plies deep, and she lost all five games.
    """
    return PURSUIT_CEILING_S


def time_until_met() -> float:
    """How long a goal that names its own end may run: as long as its cycles take.

    The ceiling is the most anyone is asked to wait for a budget that IS the
    end. A goal with an end of its own is bounded by that end, by her cycles
    and by her stopping getting anywhere; an hour on top of those is a fourth
    bound nobody chose for it. LIVE 2026-09-24: "play until you get the 2048
    tile" ended out of time an hour in, 794 moves and two new games later,
    while every move was landing. A game that reaches 2048 is about a
    thousand moves, which at her pace is more than an hour on its own.

    A game played within a pursuit counts its moves as its cycles, and the
    longer of the two measured is what a cycle is taken to cost. LIVE 17
    December 2026 a game against Stockfish at full strength ran with no
    cycle measured, so its end was an hour away; her turns were shared out
    of what was left of that hour, fell from 45 s to 0.3 s, and the move
    that lost the game was made on one second.
    """
    measured = max(seconds_a_cycle(), seconds_a_move_of_a_game())
    if measured <= 0.0:
        return PURSUIT_CEILING_S
    return max(PURSUIT_CEILING_S, float(UNTIL_IT_IS_MET_CYCLES) * measured)


@dataclass(frozen=True)
class WatchedGoal:
    """A goal to keep at, and the thing on screen that means it is finished."""

    goal: str
    success_when: str
    target_app: str = ""
    move_keys: tuple[str, ...] = BOARD_KEYS
    region_top: float = 0.0
    region_bottom: float = 1.0
    unblock_with: str = ""
    #: Where the task happens: a URL if the request named one, otherwise the
    #: thing itself, which she has to find. Empty when the task is about
    #: whatever is already in front of her.
    where: str = ""
    max_seconds: float = field(default_factory=time_for)
    max_cycles: int = PURSUIT_CYCLES
    detail: dict[str, Any] = field(default_factory=dict)
    resume: bool = False
    resume_window: tuple[int, int] | None = None
    #: How long something she began within ``max_seconds`` may take to come to its own end. The budget is when she
    #: stops beginning things; a game she began is played out, and what ends it is its own end or its stalling.
    #: LIVE 5 December 2026, 17:10 UTC: "Play a game against Stockfish" named no end, so it had the hour, and the game
    #: was left at move 101 with every move landing.
    finishing_seconds: float = field(default_factory=time_until_met)

    def as_target(self) -> dict[str, Any]:
        """The payload the pursuit action takes."""
        payload = {
            "goal": self.goal,
            "success_when": self.success_when,
            "move_keys": list(self.move_keys),
            "region_top": self.region_top,
            "region_bottom": self.region_bottom,
            "max_seconds": self.max_seconds,
            "max_cycles": self.max_cycles,
            "finishing_seconds": max(self.max_seconds, self.finishing_seconds),
        }
        if self.target_app:
            payload["target_app"] = self.target_app
        if self.unblock_with:
            payload["unblock_with"] = self.unblock_with
        if self.where:
            payload["open_page"] = self.where
        if self.resume:
            payload["resume"] = True
            if self.resume_window is not None:
                payload["resume_window"] = list(self.resume_window)
        return payload


#: Going somewhere in a world is a small closed class of words: a verb of
#: moving and "to", or "approach". What follows, up to the next clause, is the
#: thing to go to.
_A_TRIP = re.compile(
    r"\b(?:(?:go|walk|run|head|move|get|travel|navigate|make\s+your\s+way)"
    r"\s+(?:over\s+|up\s+|down\s+|across\s+|back\s+)?to|approach)\s+"
    r"(?:the|a|an|that|this)\s+(?P<thing>[a-z0-9][a-z0-9' -]*?)"
    r"(?=\s+(?:and|then|in|on|inside|within|using|with|until)\b|[,.;!?]|$)",
    re.IGNORECASE,
)

#: Places on a computer rather than in a world. Going to one of these is
#: navigation, which the desktop already does, and not a walk.
_COMPUTER_PLACES = frozenset({
    "page", "site", "website", "web", "tab", "url", "link", "folder", "file", "directory",
    "app", "application", "window", "desktop", "settings", "preferences", "home screen",
})


def a_trip_asked_for(text: str) -> str:
    """The thing a request asks her to walk to, in a world seen through a camera. Empty when it asks none.

    "Walk to the red door and open it" asks for the red door. "Go to the
    downloads folder" and "go to google.com" are about places on a computer,
    which the desktop already reaches, so they are not trips. Without an
    article, going to something is usually an idiom — to sleep, to work —
    so a thing to go to is one named with "the", "a" or "this".
    """
    said = str(text or "")
    found = _A_TRIP.search(said)
    if not found:
        return ""
    thing = " ".join(found.group("thing").lower().split())
    # A name that runs on into a dot and more letters is an address.
    if not thing or re.match(r"\.[a-z0-9]", said[found.end("thing"):], re.IGNORECASE):
        return ""
    if set(thing.split()) & _COMPUTER_PLACES or thing in _COMPUTER_PLACES:
        return ""
    return thing


def _continuation(text: str) -> str:
    for pattern in _CONTINUING_RE:
        found = pattern.search(text)
        if found:
            return found.group(0).strip().lower()
    return ""


#: Where one clause of a request ends and the next begins: the end of a
#: sentence, or a comma or semicolon before the next thing being asked.
_CLAUSE_ENDS = re.compile(r"[.?!;]\s|[.?!;]$|,\s", re.IGNORECASE)

#: Words for the task's own end, which name no thing on screen to wait for.
#: "Until you win" and "beat it" ask for whatever finishing is in the place
#: being worked in, and the place usually says what that is.
ITS_OWN_END = ("win", "wins", "won", "beat", "beats", "finish", "finishes", "complete", "completes", "clear", "clears", "solve", "solves")


def asks_for_its_own_end(text: str) -> bool:
    """Whether the request asks for the task to be won, beaten or finished."""
    return bool(re.search(rf"\b(?:{'|'.join(ITS_OWN_END)})\b", str(text or ""), re.IGNORECASE))


def _condition_clauses(text: str) -> list[str]:
    """Every part of the request that could be saying when to stop, in order.

    More than one, because a request usually carries more than one candidate
    and the last is not always the right one. LIVE 2026-08-26: "Find 2048
    online, play it, and get to a 256 tile. Say what you are about to do
    before each move, and tell me here when you have it." — the rider on the
    end reads as a condition ("when you ... have it") and, taken as the
    latest, it stole the finish from the tile that was actually being played
    for.
    """
    found: list[tuple[int, str]] = []
    for word in (*UNTIL, *AIMING_AT):
        # As WORDS, not as letters that happen to be there.
        #
        # Matched anywhere at all, "til" sits inside "tiles" and "to a" inside
        # "onto a", so a request that merely mentions tiles gets its finishing
        # condition sliced out of the middle of a word. LIVE 2026-08-27: "the
        # classic one with numbered tiles" cut at "numbered ti|les", and what
        # she was left waiting for was the word "are".
        for at in re.finditer(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE):
            # A condition ends where its own clause does. Run on to the end of
            # the request, "play until you win, and narrate each move" waited
            # for the word "move" — the rider's last word, not the finish.
            clause = _CLAUSE_ENDS.split(text[at.end() :], maxsplit=1)[0].strip(" ,.—-")
            if clause:
                found.append((at.start(), clause))
    found.sort(key=lambda pair: pair[0])
    return [clause for _at, clause in found]


def _condition_clause(text: str) -> str:
    """The single part of the request that says when to stop, best first."""
    clauses = _condition_clauses(text)
    return clauses[-1] if clauses else ""


def _finishing_test(clause: str) -> str:
    """What the screen will say when the goal is reached.

    A number is the strongest signal a screen can be matched on and needs no
    interpretation. Quoted text is the person naming the words themselves.
    Otherwise the last plain word of the clause carries it, which is where the
    thing being waited for sits in English.
    """
    if not clause:
        return ""
    quoted = re.search(r"[\"'“”‘’]([^\"'“”‘’]{1,60})[\"'“”‘’]", clause)
    if quoted:
        return quoted.group(1).strip()
    number = re.search(r"\b(\d[\d,]{0,9})\b", clause)
    if number:
        return number.group(1).replace(",", "")
    # "Until you win" names no thing on the screen, and the last plain word of
    # whatever follows it is not one either: "play until you win, narrate
    # every move" was a run waiting for the word "move". What finishing looks
    # like here is for the place to say.
    if asks_for_its_own_end(clause):
        return ""
    words = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", clause)
    skip = {
        "the", "a", "an", "you", "it", "its", "get", "gets", "got", "reach", "reaches",
        "reached", "make", "makes", "made", "see", "sees", "seen", "say", "says", "said",
        "shows", "show", "shown", "appear", "appears", "tile", "and", "then", "that",
        "this", "there", "your", "have", "has", "hit", "hits", "one", "for", "with",
        "something", "anything", "finished", "done",
    }
    plain = [word for word in words if word.lower() not in skip]
    if plain:
        return plain[-1]
    # "until it is done" or "until finished" is a real condition even though
    # every word in it is ordinary.
    for word in reversed(words):
        if word.lower() in {"done", "finished", "complete", "passed", "failed", "ready"}:
            return word
    return ""


def _best_finishing_test(text: str) -> str:
    """The strongest finish the request names.

    A number or a quoted phrase is a thing the screen can be matched against
    and needs no interpretation, so one of those beats a clause that names
    nothing in particular however late it appears. Without this, a closing
    "tell me when you have it" outranked the tile being played for.
    """
    # A grid written into the request is the finish, whole. Read clause by
    # clause, "until it reads 1 2 3 / 4 5 6 / 7 8 _" finished at "1".
    from core.utils.written_layout import written_layout

    layout = written_layout(text)
    if layout:
        return layout
    clauses = _condition_clauses(text)
    named: list[str] = []
    for clause in clauses:
        test = _finishing_test(clause)
        if not test:
            continue
        if re.fullmatch(r"\d[\d,]*", test) or f'"{test}"' in text or f"'{test}'" in text:
            return test
        named.append(test)
    if named:
        return named[-1]
    # No clause named it, so the request names it some other way.
    #
    # People say a target in more ways than any list of verbs will hold: "I
    # want to see a 1024 tile", "show me a 512", "I'd like a 2048 out of
    # this". The continuation cue has already established that this is a
    # thing to keep at, and in a thing to keep at, a value named in it is
    # what finishing looks like. Listing the verbs instead would leave the
    # next phrasing outside the capability again.
    #
    # Two values are not targets: a duration says how long rather than what,
    # and the name of the thing being worked in is not a state of it.
    return _value_named_in(text, skipping=_where_it_happens(text))


#: Units that make a number a duration or a count of tries rather than a
#: state the screen will show.
NOT_A_TARGET = (
    "second", "seconds", "sec", "secs", "minute", "minutes", "min", "mins",
    "hour", "hours", "day", "days", "time", "times", "move", "moves", "round",
    "rounds", "turn", "turns", "try", "tries", "attempt", "attempts", "game", "games",
)


def _value_named_in(text: str, *, skipping: str = "") -> str:
    """The value this request is aiming at, when no clause introduced one.

    One value in a request that names a thing is that thing's name: "play
    2048" is not a request to reach 2048, and "keep playing 2048 for 30
    moves" says how long rather than what. It takes a second value for one of
    them to be a target — "keep playing 2048, I want to see a 1024 tile" —
    and the target is the later one, because the thing is named before the
    state it should reach.
    """
    body = str(text or "")
    excluded = {word.replace(",", "") for word in re.findall(r"\d[\d,]*", str(skipping or ""))}
    candidates: list[str] = []
    for found in re.finditer(r"\b(\d[\d,]{0,9})\b", body):
        value = found.group(1).replace(",", "")
        after = body[found.end() : found.end() + 24].strip().lower()
        if any(re.match(rf"{unit}\b", after) for unit in NOT_A_TARGET):
            # How long, or how many tries. Neither is a state of the screen.
            continue
        candidates.append(value)
    distinct = list(dict.fromkeys(candidates))
    remaining = [value for value in distinct if value not in excluded]
    if excluded and remaining:
        return remaining[-1]
    if len(distinct) < 2:
        return ""
    return distinct[-1]


def _named_app(text: str) -> str:
    installed = _installed_destination(text)
    if installed:
        return installed
    for browser in BROWSERS:
        if names_any(text, (browser,)):
            return {
                "chrome": "Google Chrome",
                "safari": "Safari",
                "firefox": "Firefox",
                "edge": "Microsoft Edge",
                "arc": "Arc",
                "brave": "Brave Browser",
                "opera": "Opera",
            }[browser]
    named = re.search(r"\bin\s+([A-Z][\w.]*(?:\s+[A-Z][\w.]*)?)", text)
    return named.group(1).strip() if named else ""


#: A question opens with a wh-word, or with an auxiliary in front of its
#: subject. Both are closed classes of English, which is what makes testing
#: for them different in kind from the list of doing-verbs this replaces:
#: nobody invents a new way to start a question.
_ASKS_RE = re.compile(
    r"^\s*(?:what|when|where|which|who|whose|why|how)\b"
    r"|^\s*(?:am|are|is|was|were|do|does|did|have|has|had|can|could|would|"
    r"will|should)\s+(?:you|i|we|they|it|he|she|there|that|this)\b",
    re.IGNORECASE,
)

#: "Can you play 2048" is somebody asking for it to be played, not somebody
#: wondering whether it can be. The question mark on the end of a politely
#: worded instruction does not make it a question.
_ASKS_POLITELY_RE = re.compile(
    r"^\s*(?:please\s+)?(?:can|could|would|will)\s+you\b", re.IGNORECASE
)


#: Asking her to SAY something is asking, whatever punctuation it carries.
#:
#: "Tell me about the history of tile games" wants an answer, and it is an
#: imperative with a full stop — so nothing about its shape says question.
#: What makes it one is that the thing requested is an utterance: these are
#: the verbs of saying, addressed to the person asking, and that is a closed
#: class in the same way the wh-words are. A request to DO something to a
#: thing and a request to be TOLD about it read alike and are not alike.
_ASKS_TO_BE_TOLD_RE = re.compile(
    r"^\s*(?:please\s+)?(?:tell|show|remind)\s+(?:me|us)\b"
    r"|^\s*(?:please\s+)?(?:explain|describe|summari[sz]e)\b",
    re.IGNORECASE,
)

#: A medium named BEFORE the thing is what she is being asked to work in.
#:
#: "Search the web for 2048 strategy guides" and "find 2048 online" name the
#: same two things in opposite orders, and the order is the whole difference:
#: in the first the web is what she is to search and the game is what she is
#: looking for words about; in the second the game is what she is to find and
#: the web is where it is. So this is not a list of lookup verbs — it is
#: which of the two the sentence puts first.
#: The same media named as things rather than as places. "On the web" says
#: where something is; "the web" is a thing that can be searched, and which
#: of the two she was handed is what the order decides.
_A_MEDIUM = re.compile(
    r"\b(?:the\s+(?:web|internet|net)|google|the\s+browser|online)\b",
    re.IGNORECASE,
)


def _the_medium_comes_first(text: str, thing: str) -> bool:
    """Whether the request is to search a medium rather than to act on a thing."""
    said = str(text or "")
    medium = _A_MEDIUM.search(said)
    if medium is None or not str(thing or "").strip():
        return False
    named = re.search(re.escape(str(thing).split()[0]), said, re.IGNORECASE)
    return named is not None and medium.start() < named.start()


def _is_asking(text: str) -> bool:
    """Whether the turn is a question rather than something to be done."""
    said = str(text or "").strip()
    if _ASKS_POLITELY_RE.match(said):
        return False
    if _ASKS_TO_BE_TOLD_RE.match(said):
        return True
    return said.endswith("?") or bool(_ASKS_RE.match(said))


#: What was on the machine, and what the folders looked like when it was read.
_INSTALLED: dict[bool, tuple[Any, tuple[Any, ...]]] = {}


def _folders(only_chosen: bool) -> list[Any]:
    from pathlib import Path as _Path

    folders = [_Path("/Applications"), _Path.home() / "Applications"]
    if not only_chosen:
        folders.append(_Path("/System/Applications"))
    return folders


def _installed_here(only_chosen: bool = False) -> list[Any]:
    """Every application bundle on this machine.

    ``only_chosen`` leaves out what came with it. Half of Apple's own
    applications are named after ordinary words — Mail, Notes, Music, Maps,
    Messages, Home, Clock — so a whole sentence looked up against all of them
    reads "help me find my keys" as a request to open Find My. What somebody
    installed themselves carries no such risk, and which is which is where the
    bundle sits rather than a list anybody has to keep.
    """
    folders = _folders(only_chosen)
    try:
        when = tuple(one.stat().st_mtime_ns for one in folders if one.is_dir())
    except OSError:
        # not a failure: a folder that will not say when it changed is read
        # again, which is slower and never wrong.
        when = None
    kept = _INSTALLED.get(only_chosen)
    if when is not None and kept is not None and kept[0] == when:
        return list(kept[1])
    found = tuple(
        one for folder in folders for one in (folder.glob("*.app") if folder.is_dir() else ())
    )
    _INSTALLED[only_chosen] = (when, found)
    return list(found)


#: What each bundle answers to, against the folders as they were when read.
_NAMES: dict[Any, dict[str, str]] = {}


def _what_they_answer_to(here: list[Any]) -> dict[str, str]:
    """Every name each of these bundles goes by, worked out once.

    Kept, because working it out reads a property list per application and
    this is asked on every turn somebody takes. Seventy applications came to
    eighteen milliseconds of every ordinary sentence anybody said, which is a
    thing to pay when somebody names a game and not a thing to pay for saying
    good morning.
    """
    stamp = tuple(sorted(str(one) for one in here))
    kept = _NAMES.get(stamp)
    if kept is not None:
        return kept
    by_name: dict[str, str] = {}
    for one in here:
        called = _what_the_window_system_calls(one)
        by_name.setdefault(one.stem.lower(), called)
        by_name.setdefault(called.lower(), called)
    _NAMES.clear()
    _NAMES[stamp] = by_name
    return by_name


def _says_it_is_a_game(bundle: Any) -> bool:
    """Whether the bundle declares itself a game.

    Applications say what they are: 2048.app carries
    ``public.app-category.games`` and Chess carries ``board-games``. That is
    Apple's own taxonomy, written by whoever shipped the thing, and it is a
    fact about the machine rather than a judgement anybody here has to make.
    """
    from plistlib import load as _read_plist

    try:
        with (bundle / "Contents" / "Info.plist").open("rb") as handle:
            said = _read_plist(handle)
    except (OSError, ValueError):
        # not a failure: a bundle that will not say what it is has not said
        # that it is a game.
        return False
    return "game" in str(said.get("LSApplicationCategoryType") or "").lower()


#: The games on the machine, and what the folders looked like when that was
#: worked out.
_GAMES_HERE: dict[str, Any] = {"when": None, "found": ()}


def _games_installed() -> tuple[tuple[str, str], ...]:
    """Every installed game, as the names it answers to.

    Read once and kept, against the folders' own timestamps. This is asked on
    every turn somebody takes, and reading seventy bundles' worth of property
    lists to find out took eighteen milliseconds of every ordinary sentence
    anybody said. What is installed changes when something is installed, and
    the folder it went into says when that was.
    """
    folders = _folders(only_chosen=False)
    try:
        when = tuple(one.stat().st_mtime_ns for one in folders if one.is_dir())
    except OSError:
        # not a failure: a folder that will not say when it changed is read
        # again, which is slower and never wrong.
        when = None
    if when is not None and _GAMES_HERE["when"] == when:
        return _GAMES_HERE["found"]
    found = tuple(
        (bundle.stem.lower(), _what_the_window_system_calls(bundle))
        for bundle in _installed_here()
        if _says_it_is_a_game(bundle)
    )
    _GAMES_HERE.update({"when": when, "found": found})
    return found


def _a_game_here(said: str) -> str:
    """The installed game this names, if it names one.

    Every application is looked at and not only what somebody installed
    themselves, because saying it is a game is what makes the name safe to
    match: Chess is Apple's and is a game, Mail is Apple's and is not.

    The name has to appear whole. Matching a beginning is useful when the
    words are already known to be a name and dangerous when they are a whole
    sentence — "have a go at 2048" was answered with Google Chrome, on "go".
    """
    words = [one.lower() for one in re.split(r"[^\w.+-]+", str(said or "")) if one]
    if not words:
        return ""
    runs = {
        " ".join(words[at : at + take])
        for take in range(1, min(4, len(words)) + 1)
        for at in range(0, len(words) - take + 1)
    }
    for stem, called in _games_installed():
        if {stem, called.lower()} & runs:
            return called
    return ""


def _letters_of(name: str) -> str:
    """A name as its letters and digits, lower case: what stays the same however it is spaced, hyphenated or
    capitalised."""
    return re.sub(r"[^a-z0-9]+", "", str(name or "").lower())


def _an_application_here(said: str, *, only_chosen: bool = False, at_start: bool = False) -> str:
    """The installed application this names, or nothing.

    Asked of the machine rather than of a list. A phrase may carry words
    around the name — "the 2048 Game app", "2048 Game" — so the longest run
    of its words that matches something installed is what it names.
    """
    spoken = str(said or "")
    #: Whether the request called it an application at all. A prefix match is
    #: how "the 2048 Game app" resolves from the word "2048", and it is also
    #: how the ordinary noun in "keep refreshing the page until the build goes
    #: green" resolved to the Pages application — "page" is a prefix of
    #: "pages", exactly one installed thing starts with it, and a build watcher
    #: became a word-processor goal. A prefix may only claim an application
    #: when the sentence said it was one; an exact match still stands on its
    #: own.
    called_it_an_app = bool(
        re.search(r"\b(?:app|application|game)\b", spoken, re.IGNORECASE)
    )
    words = [word for word in re.split(r"[^\w.+-]+", spoken) if word]
    if at_start:
        if words and words[0].lower() in {"the", "a", "an"}:
            words = words[1:]
    else:
        words = [
            word for word in words
            if word.lower() not in {"the", "a", "an", "app", "application", "game"}
        ]
    if not words:
        return ""
    here = _installed_here(only_chosen)
    if not here:
        return ""
    # By the name the window system uses, which is not always the filename.
    #
    # 2048.app runs as a process called "2048 Game". Answering "2048" meant
    # window_bounds matched nothing, so the reading was never cropped to the
    # window — and she read a Finder window and her own panels alongside the
    # board. LIVE 2026-08-31. The bundle declares its own name; asking it is
    # the fix, and it works for every application without knowing any of them.
    by_name = _what_they_answer_to(here)
    # And by its letters and digits alone, as the launcher reads a name (core/capabilities/host_automation.py): LIVE
    # 20 November 2026 "Open En Croissant and play" was planned as a web page because the application is called
    # "en-croissant", and "en croissant" is not that until the hyphen and the capital stop counting.
    by_letters = {_letters_of(name): called for name, called in by_name.items() if _letters_of(name)}
    for take in range(len(words), 0, -1):
        starts_at = range(1) if at_start else range(len(words) - take + 1)
        for at in starts_at:
            tried = " ".join(words[at : at + take]).lower()
            if tried in by_name:
                return by_name[tried]
            if _letters_of(tried) in by_letters:
                return by_letters[_letters_of(tried)]
            if at_start or not called_it_an_app:
                continue
            starts = {
                name for lowered, name in by_name.items() if lowered.startswith(tried)
            }
            if len(starts) == 1:
                return next(iter(starts))
    return ""


def _installed_destination(text: str) -> str:
    """Resolve a named application immediately after the destination preposition."""
    if named_url(text) or _they_said_on_the_web(text):
        return ""
    for match in re.finditer(r"\bin\s+([^,;!?\n]+)", text, re.IGNORECASE):
        # A following sentence must not nominate a destination for this one.
        phrase = re.split(r"\.\s+", match.group(1), maxsplit=1)[0]
        installed = _an_application_here(phrase, at_start=True)
        if installed:
            return installed
    return ""


def _what_the_window_system_calls(bundle: Any) -> str:
    """The name a running application answers to, from the bundle itself."""
    from plistlib import load as _read_plist

    where = bundle / "Contents" / "Info.plist"
    try:
        with where.open("rb") as handle:
            said = _read_plist(handle)
    except (OSError, ValueError):
        # not a failure: a bundle without a readable plist still has a
        # filename, and that is the next best name for it.
        return bundle.stem
    for key in ("CFBundleName", "CFBundleExecutable", "CFBundleDisplayName"):
        named = str(said.get(key) or "").strip()
        if named:
            return named
    return bundle.stem


def apps_named_in(text: str) -> tuple[str, ...]:
    """Applications a phrase could be naming, likeliest first.

    A phrase is not an application name. "open it in the browser" is a
    sentence, and the application in it is the browser — but handed over whole
    it is looked up as though somebody had installed something called "it in
    the browser". LIVE 2026-08-27: exactly that, and the run stopped one step
    from the thing it was asked to do.

    "The browser" names no product, so every browser is a candidate and
    whichever is really installed answers. Nothing here decides that: this
    reads the words, and the caller finds out what is there.
    """
    said = str(text or "").strip()
    if not said:
        return ()
    named = _named_app(said)
    if named:
        return (named,)
    lowered = said.lower()
    if re.search(r"\bbrowsers?\b", lowered):
        # Whichever of these is actually here. Ordered by how common they are
        # on a Mac, not by preference.
        return ("Safari", "Google Chrome", "Firefox", "Microsoft Edge", "Arc", "Brave Browser")
    # A phrase with a preposition in it is a sentence about an app rather than
    # the name of one, and the name is what comes before the preposition.
    head = re.split(r"\b(?:in|on|at|with|using|from|into)\b", said, maxsplit=1)[0].strip(" .,'\"")
    if head and head.lower() not in _NOT_AN_APP and head.lower() != lowered:
        return (head,)
    return ()


#: Words that name no application, however they are dressed up.
_NOT_AN_APP = frozenset({
    "it", "this", "that", "them", "one", "the app", "the application", "the window",
    "the page", "the site", "the thing",
})


def _keys_for(text: str) -> tuple[str, ...]:
    lowered = text.lower()
    # Keys the request names are the keys. A game played with w, a, s and d
    # says so, and the arrows would press nothing it listens to.
    named = keys_named_in(lowered)
    if named:
        return named
    # Word boundaries: "form" sits inside "conformance" and "performance".
    if names_any(lowered, ("wizard", "form", "field", "installer", "setup", "next screen")):
        return FORM_KEYS
    return BOARD_KEYS


#: What sits next to keys a request names: "with w a s d", "the hjkl keys",
#: "press j and k".
_KEY_CUES = frozenset({"with", "using", "use", "keys", "key", "press", "pressing", "controls"})

#: Words that sit before "keys" and name a kind of key rather than the keys.
_NOT_KEYS = frozenset({
    "arrow", "arrows", "letter", "number", "cursor", "direction", "function",
    "the", "these", "those", "same", "other", "all", "any", "some", "special",
    "modifier", "space", "return", "enter", "tab", "escape", "my", "your", "its",
})


def keys_named_in(text: str) -> tuple[str, ...]:
    """Plain keys a request names for itself, in the order it names them. Empty when it names none.

    Two ways of naming them are read. One character at a time, beside a word
    that says keys are meant: "with w a s d", "press j, k and l". Or run
    together in front of the word "keys": "the wasd keys". A run of single
    letters with no such word beside it is left alone, because "a" and "i"
    are words.
    """
    words = [word.strip(".;:!?()\"'") for word in re.split(r"[\s,/]+", str(text or "").lower())]
    words = [word for word in words if word]
    best: list[str] = []
    index = 0
    while index < len(words):
        run: list[str] = []
        at = index
        while at < len(words) and (
            re.fullmatch(r"[a-z0-9]", words[at]) or (run and words[at] == "and")
        ):
            if words[at] != "and":
                run.append(words[at])
            at += 1
        if len(run) >= 2 and len(set(run)) == len(run):
            around = set(words[max(0, index - 3):index]) | set(words[at:at + 2])
            if around & _KEY_CUES and len(run) > len(best):
                best = run
        index = max(at, index + 1)
    if best:
        return tuple(best)
    for before, after in zip(words, words[1:], strict=False):
        if (
            after in ("keys",)
            and before not in _NOT_KEYS
            and re.fullmatch(r"[a-z]{2,8}", before)
            and len(set(before)) == len(before)
        ):
            return tuple(before)
    return ()



#: A URL written into a request. Lives here rather than beside the browser
#: work because reading one out of text is text analysis, and this module is
#: the one both the planner and the runtime's intent check can reach.
URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)


def named_url(text: str) -> str:
    """A URL written into the request, if there is one."""
    found = URL_RE.search(str(text or ""))
    return found.group(0).rstrip(".,);") if found else ""


def _where_it_happens(text: str) -> str:
    """The place a task needs her to be, when the request implies one.

    A URL written into the request is the place. Otherwise it is the thing
    itself — she has to find it, which is a search and then a decision about
    which result is really it.

    Two things are deliberately not done. A domain is never guessed from a
    name, because that is how a request for one site opens another. And a
    request that says the thing is already open names no place at all: "2048
    is open in Chrome" is a statement about the world, not an instruction to
    go somewhere, and reading it as one sends her off to find what is already
    in front of her.
    """
    url = named_url(text)
    if url:
        return url
    if _installed_destination(text):
        return ""
    for match in _SUBJECT_RE.finditer(text):
        before = str(match.group("before") or "").strip().lower()
        if before in _ALREADY_THERE:
            continue
        # Trimmed before the tail is looked for, because "online" at the end
        # of a name is only at the end once the space after it is gone.
        said = str(match.group("what") or "").strip()
        named = _LOCATION_TAIL.sub("", said).strip(" .,'\"")
        if not named or named.lower() in _NOT_A_PLACE:
            continue
        return named
    return ""


#: Words before the verb that mean it is describing a state rather than
#: asking for an action: "is open", "was already running".
_ALREADY_THERE = frozenset({"is", "are", "was", "were", "already", "still"})
#: Subjects that name nothing findable.
_NOT_A_PLACE = frozenset({"it", "this", "that", "the game", "game", "them", "one", "some", "any"})
#: Trailing words that describe where a thing lives rather than naming it.
_LOCATION_TAIL = re.compile(r"\s+(?:online|on\s+the\s+web|on\s+the\s+internet|in\s+my\s+browser)$", re.IGNORECASE)


def _they_said_on_the_web(text: str) -> bool:
    """Whether the request pinned the thing to the web rather than this machine.

    The same words the name is trimmed of, read as what they are: a routing
    fact, not noise. "2048 online" and "2048" name the same thing in different
    places, and only one of them is the application sitting in /Applications.

    LIVE 2026-09-01: "Find 2048 online, play it, and get to a 256 tile" had
    "online" stripped to get the name, the trimmed name matched an installed
    2048.app, the place was cleared in favour of that app — and the run then
    anchored to an application nobody launched while pursuing a job posting
    that happened to be in front of the browser. Zero moves in 176 seconds.

    Deliberately about where, not about what. A request that says nothing
    either way is unchanged: a local application is usually the better answer
    to a bare name, and this only declines to substitute one when the person
    said otherwise.
    """

    return bool(_ON_THE_WEB.search(str(text or "")))


#: "online", "on the web", "in the browser" — anywhere in the request, not
#: only at the end of the name. "Find a 2048 game online for me" says it after
#: the name; "open 2048 in my browser" says it after the verb.
_ON_THE_WEB = re.compile(
    r"\b(?:online|on\s+the\s+web|on\s+the\s+internet|in\s+(?:my\s+|the\s+)?browser|"
    r"in\s+(?:chrome|safari|firefox|edge|arc)|web\s+version|browser\s+version)\b",
    re.IGNORECASE,
)
#: Verbs that mean she is not there yet and has to get there.
#:
#: Deliberately wider than "open": a person says find, look up, pull up, go
#: to, or just names the thing they want played. The narrow list read "play
#: 2048" and missed "go find a 2048 game online", which is the same request
#: with more of the work spelled out.
_SUBJECT_RE = re.compile(
    r"(?P<before>\b\w+\s+)?"
    r"\b(?:go\s+to|go\s+find|navigate\s+to|head\s+to|find|search\s+for|look\s+up|"
    r"pull\s+up|bring\s+up|open|visit|load|play|use)\s+"
    r"(?:a\s+|an\s+|the\s+|some\s+)?"
    r"(?P<what>[A-Za-z0-9][^.\n,;:()\u2013\u2014]{0,40}?)"
    # Whatever sets an aside off ends the name, and a comma is not the only
    # thing that does. A dash, a semicolon, a colon and a bracket all close a
    # noun phrase in English. LIVE 2026-08-27: "Find a sliding puzzle online —
    # the classic one with numbered tiles" named no place at all, because the
    # aside ran past the forty characters the name is allowed and nothing in
    # it was a comma.
    r"(?=\s+(?:in|on|at|until|till|and|then)\b|[.,;:()\u2013\u2014\n]|\s+-\s|$)",
    re.IGNORECASE,
)


def _nothing_to_watch(text: str) -> bool:
    """True when the request has no screen for a watched goal to be watched on.

    Every field of this type is about a screen — the app, where it happens, the
    keys to press, the band of the display to check the finish against. A goal
    is pursued by looking at something and acting on it, and a request whose
    subject is a file on disk offers nothing to look at: the readers go
    straight at the bytes.

    LIVE, 2026-08-28: "step through /tmp/proj and tell me where it goes wrong"
    matched the "step through" continuation cue, which was written for stepping
    through a game, and became a watched goal with no finishing condition, no
    app and the four arrow keys. That routed a request to read code into the
    lane that drives the screen.

    Naming an app or a URL puts a screen back in the request, so "step through
    the code in /tmp/proj in VS Code" is a screen pursuit again.
    """

    try:
        from core.language.named_paths import named_paths
    except (ImportError, AttributeError) as exc:
        # False routes the request away from the screen lane, which is the
        # cautious direction, but it should not happen silently.
        logger.debug(
            "named paths unavailable (%s: %s); not treating this as a screen "
            "pursuit",
            type(exc).__name__,
            exc,
        )
        return False
    if not named_paths(text):
        return False
    if "://" in text:
        return False
    return not _named_app(text)


def read_named_continuation(objective: str) -> WatchedGoal | None:
    """Recognize the explicit continuation before a general work or conversation classifier claims it."""
    if not _RESUMING.search(objective):
        return None
    watched = read_watched_goal(objective)
    return watched if watched is not None and watched.resume and watched.target_app else None


def read_watched_goal(objective: str) -> WatchedGoal | None:
    """A watched goal, when the request is one. Otherwise nothing."""
    text = str(objective or "").strip()
    if not text:
        return None
    # A continuation cue must belong to a requested action. Looking anywhere
    # in the turn let "can other tasks keep running?" start desktop control.
    mood = assess_request_mood(text)
    cue = next(
        (cue for clause in mood.actionable_clauses if (cue := _continuation(clause))),
        "",
    )
    # Naming a game is enough, whatever verb was used for it.
    #
    # Whether a request was a thing to keep at was decided by a list of ways
    # of saying so — keep going, playing, stepping through, over and over.
    # "play 2048" was on it. "beat 2048" was not, nor "win at 2048", nor "try
    # to get 2048", nor "have a go at 2048", and none of those reached the
    # screen at all: this returning nothing is also what tells the classifier
    # the message is not about the desktop, so she would have answered in
    # conversation while the game sat there in front of her.
    #
    # A game is played over time by what it is, and the machine already knows
    # which of the things on it are games because each one says so in its own
    # bundle. Nothing here has to guess from the verb.
    #
    # Unless the sentence is asking rather than telling: "what is 2048 anyway"
    # names it and wants nothing done with it. Asking is a closed class of
    # words, which is what makes testing for it different in kind from the
    # list of doing-verbs it replaces — nobody invents a new way to start a
    # question.
    named_game = "" if _is_asking(text) else _a_game_here(text)
    if named_game and _the_medium_comes_first(text, named_game):
        named_game = ""
    resume_requested = any(_RESUMING.search(clause) for clause in mood.actionable_clauses)
    resume_app = _an_application_here(text, only_chosen=True) if resume_requested else ""
    resume = resume_requested and bool(named_game or _a_game_here(resume_app) or cue.startswith("play"))
    # Walking to something is kept at until she gets there, like any goal
    # with a condition; where it is going is in the request itself.
    trip = "" if _is_asking(text) else a_trip_asked_for(text)
    # And only in something on this machine the request names. "I want to go
    # to the store later" is about her day, and a walk with nowhere to take
    # it would have her acting on a sentence said in conversation.
    if trip and not (named_game or _named_app(text) or _an_application_here(text, only_chosen=True)):
        trip = ""
    if not cue and not named_game and not trip and not resume:
        return None
    if _nothing_to_watch(text):
        return None
    # A process that never says when to stop is still a process.
    #
    # Requiring a named finish made "find a sliding puzzle and work out how it
    # moves by playing it" structurally unplannable: no number, no quoted
    # phrase, nothing for a screen to be matched against — so it fell through
    # to the one-shot verbs and was answered "Done — opened Safari, and opened
    # Safari." LIVE 2026-08-27, which is the same shape of failure recorded
    # against this module on 2026-08-19 with a different phrasing.
    #
    # Every cue that gets this far is unambiguously about carrying on: keep
    # going, playing, stepping through, monitoring, over and over. None of
    # them can be true after one action. Not naming an end does not make a
    # request one-shot — it means the end is the budget, which is a thing the
    # pursuit already knows how to run to.
    condition = _best_finishing_test(text)

    app = (resume_app if resume else "") or _named_app(text).rstrip(".")
    where = _where_it_happens(text)
    # Somewhere to go is itself a browser: naming Chrome is how a person
    # mentions it, not a condition on needing one.
    # Browser names are short words that live inside longer ones: "edge" in
    # "acknowledge", "arc" in "search", "opera" in "cooperative". Matched as
    # substrings, an acknowledgement or a search became evidence that the goal
    # needs a browser.
    # A place that is an application on this machine is an application.
    #
    # Anything named as somewhere to go counted as a page, so "open the 2048
    # Game app and play it" was planned as a browser goal and stopped with
    # "the browser is on nothing, not 2048.app". The app was installed the
    # whole time. LIVE 2026-08-31.
    #
    # Nothing here holds a list of applications: it asks the machine what is
    # installed, which is a fact about the machine rather than something I can
    # keep up to date.
    # A local application only stands in for a named place when the request
    # left the choice open. Saying "online" is the person choosing.
    if where and not app and "://" not in text and not _they_said_on_the_web(text):
        installed = _an_application_here(where)
        if installed:
            app, where = installed, ""
    # And when no verb in the request happened to be one the reader knows, ask
    # the machine about the whole request. What settles whether a request has
    # a screen in it is not which verb it used; it is whether it names
    # something that is here.
    if not app and not where and "://" not in text and not _they_said_on_the_web(text):
        app = named_game or _an_application_here(text, only_chosen=True)
    in_browser = bool(where) or names_any(app, BROWSERS) or "://" in text
    # How much work the goal allows is set by the goal. "Until you get a 2048
    # tile" names its own end, and a game that reaches one takes about a
    # thousand moves: two hundred cycles stopped every such run a fifth of the
    # way there. With an end named, she keeps at it until it is met, until she
    # stops getting anywhere, or until the most anyone is asked to wait. With
    # none, the sized budget stands, because then the budget is the end.
    open_ended = not condition and not asks_for_its_own_end(text)
    if condition and condition.lower() in ITS_OWN_END:
        # "Until you win" names the end by its name and not by what shows it.
        # What shows it is read off the place when she gets there.
        condition = ""
    return WatchedGoal(
        where=where,
        goal=text[:400],
        success_when=condition,
        target_app=app,
        move_keys=_keys_for(text),
        # Below the tab strip and address bar, so a page title cannot satisfy
        # the condition before a single move is made.
        region_top=CHROME_BAND_TOP if in_browser else 0.0,
        region_bottom=1.0,
        max_seconds=time_for() if open_ended else time_until_met(),
        max_cycles=PURSUIT_CYCLES if open_ended else UNTIL_IT_IS_MET_CYCLES,
        detail={"continuation": cue, **({"trip": trip} if trip else {})},
        resume=resume,
    )
