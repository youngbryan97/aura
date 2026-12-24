"""Two parties doing something together: its talk, its common ground, and what both can see.

Bryan, 13 October 2026: "I can ask Aura 'hey, watch this youtube video for 10
minutes and comment on it as you watch.' and she'll do that. as a task. but
that's different from asking 'Hey do you want to watch this video with me?'
... all as a way of *being* you know? ... that's not a task or a job it's
real-time interaction."

A task is finished by producing what was asked for. Two people watching a
film are doing something nothing finishes: it is over when one of them
leaves. Goffman's name for the unit is a "with", and for its talk an open
state of talk: either may speak, neither has to, and a silence is not a
conversation that failed (Goffman 1963; 1981). Nothing in her held that
state. A message was a request and its reply closed it, and whatever she
said unprompted was weighed as an interruption of somebody alone
(core/agency/ambient_governor.py), which is right for somebody alone and
wrong for somebody who asked her to stay.

What a with holds:

    its talk            Who spoke and when, and so the silences between
                        turns. How long this pair usually leaves a silence
                        is read off the silences they have left, and is the
                        only clock the with has.
    its common ground   What each can take the other to know. A thing is
                        presented by one party and is grounded when the
                        other gives evidence of having taken it in: by
                        naming it back, or by going on with the next
                        relevant thing (Clark and Schaefer 1989; Clark
                        1996). What is in view of both is common ground
                        without being said (Clark and Brennan 1991).
    what is in view     The shared field over time, so "go back" and "that
                        thing a moment ago" have something to refer to.
    how she is taken    Whether her remarks are taken up. An infant who
                        points to share a thing is satisfied only when the
                        adult looks at it and answers with interest, and
                        stops pointing for an adult who does not
                        (Liszkowski, Carpenter and Tomasello 2007). Her
                        remarks are counted the same way.

Nothing here decides anything. core/together/when_to_say_something.py reads
it to decide whether to speak.
"""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from core.conversation.session_scope import current_conversation_session
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock

__all__ = ["HER", "IT", "THEM", "Grounded", "Shown", "Together", "Turn", "With", "get_together"]

HER, THEM = "her", "them"
#: The shared thing itself making sound: a film's dialogue, a video's voice.
IT = "it"

#: How many turns, silences and views a with keeps to read itself by; the
#: window her record reads her own history over.
_WINDOW = 256


@dataclass
class Turn:
    by: str
    at: float
    until: float | None = None
    about: tuple[str, ...] = ()


@dataclass
class Shown:
    """What Aura observed from a moment on, and how much it had changed."""

    at: float
    what: str
    where: tuple[float, float, float, float] | None = None
    change: float | None = None
    shared: bool = False
    on_display: str = ""


@dataclass
class Grounded:
    """One thing in common ground: who put it there, and what shows the other took it in."""

    by: str
    at: float
    #: "named" when the other said it back, "went on" when they took the next
    #: turn, "in view" when both could see it, "" while it is only presented.
    evidence: str = ""
    taken_at: float | None = None


def _share_below(values: Iterable[float], value: float) -> float | None:
    """How likely one more of ``values`` is to be no larger than ``value``: the count of them that are, read from
    knowing nothing before them (Laplace 1814), as ``With.welcome`` is; nothing to read from none.

    It was the bare share. From one earlier value that is 0 or 1, and LIVE 17 November 2026, 12:08 local, two looks
    into keeping Bryan company, a still screen after one that had moved read as attention held 0.000: the cost of a
    remark nobody wanted was nothing, and one worth 0.031 was made. With the cost at nothing, no count of remarks not
    taken up could ever have kept her quiet.
    """
    held = list(values)
    if not held:
        return None
    return (sum(1 for item in held if item <= value) + 1) / (len(held) + 2)


@dataclass
class With:
    """One standing shared activity with one other party."""

    who: str
    what: str
    proposed_by: str = THEM
    began: float = field(default_factory=lambda: time.time())
    ended: float | None = None
    left_by: str = ""
    turns: deque[Turn] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    silences: deque[float] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    ground: dict[str, Grounded] = field(default_factory=dict)
    field_of_view: deque[Shown] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    #: Her remarks nobody had asked for, and how many the other took up.
    remarks: int = 0
    taken_up: int = 0
    went_by: int = 0
    #: How many remarks the other asked for when it began ("think out loud while we watch"): counted as taken up in
    #: how welcome a remark is, until her own record outweighs them (core/intent/asks_for_remarks.py).
    invited: int = 0
    #: What she has already said her piece about.
    remarked_on: set[str] = field(default_factory=set)
    #: How much each look at the shared field interested her, the newest last.
    interests: deque[float] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    _waiting: Turn | None = None
    #: The words of the last screen reading the with saw, to measure change by.
    _screen_words: set[str] | None = None
    session_id: str = ""
    prior_silences: tuple[float, ...] = ()
    prior_settled: int = 0
    prior_taken_up: int = 0

    @property
    def open(self) -> bool:
        return self.ended is None

    # ── talk ──────────────────────────────────────────────────────────

    def said(
        self,
        by: str,
        at: float,
        *,
        about: Iterable[str] = (),
        until: float | None = None,
        unprompted: bool = False,
    ) -> Turn:
        """A turn of talk began. `about` is what it presented; `until` is when it ended, once known.

        `unprompted` marks a remark of hers that answered nothing.
        """
        about = tuple(dict.fromkeys(str(key) for key in about if str(key).strip()))
        # The shared medium is a separate sound source. A line of film
        # dialogue cannot end someone's turn, or erase a measured pause
        # between the people who are actually speaking with one another.
        last = next((turn for turn in reversed(self.turns) if (turn.by == IT) == (by == IT)), None)
        if last is not None:
            if last.until is None:
                # Nobody said when it ended, so it ended when the next began,
                # and that is no silence to learn from.
                last.until = max(at, last.at)
            elif at >= last.until and by != IT and last.by != IT and by != last.by:
                # A silence between two turns of one party is a lapse, not a pause the pair left each other. LIVE 7
                # November 2026, dress rehearsal: invited to think out loud and answered by nobody, the only silences
                # were the spaces between her own remarks, so each remark waited out the one before and took as long
                # again to compose: 48 s between the first two, then 139, 98, 93, 96, 185.
                self.silences.append(at - last.until)
        turn = Turn(by=by, at=at, until=until, about=about)
        self._settle_her_remark(turn)
        self._ground(turn)
        self.turns.append(turn)
        if by == HER:
            self.remarked_on.update(about)
            if unprompted:
                self.remarks += 1
                self._waiting = turn
        return turn

    def stopped_speaking(self, by: str, at: float) -> None:
        """The turn `by` was in the middle of ended."""
        for turn in reversed(self.turns):
            if turn.by == by:
                if turn.until is None or turn.until > at:
                    turn.until = at
                return

    def _settle_her_remark(self, turn: Turn) -> None:
        """Whether the remark she is waiting on was taken up, now that somebody has spoken."""
        waiting = self._waiting
        if waiting is None or turn.by == IT:
            return
        if turn.by == HER:
            # She spoke again first: the remark went by, neither taken up nor turned down. Counted as turned down,
            # her remarks while they watched in silence drove how welcome one is to 0.13, and an eventful video
            # outweighed every remark after six minutes (LIVE 20 October 2026). It leaves the count.
            self._waiting = None
            self.went_by += 1
            return
        named = bool(set(turn.about) & set(waiting.about))
        ended = waiting.until if waiting.until is not None else waiting.at
        usual = _share_below((*self.prior_silences, *self.silences)[-_WINDOW:], turn.at - ended)
        # Taken up when they name what she raised, or answer sooner than half
        # of the silences this pair leaves. With no silence yet to compare
        # with, answering at all is taking it up.
        if named or usual is None or usual <= 0.5:
            self.taken_up += 1
        self._waiting = None

    def _ground(self, turn: Turn) -> None:
        if turn.by == IT:
            return
        other = THEM if turn.by == HER else HER
        previous = next((t for t in reversed(self.turns) if t.by == other), None)
        if previous is not None:
            for key in previous.about:
                held = self.ground.get(key)
                if held is not None and held.by == other and not held.evidence:
                    held.evidence = "named" if key in turn.about else "went on"
                    held.taken_at = turn.at
        for key in turn.about:
            held = self.ground.get(key)
            if held is None:
                self.ground[key] = Grounded(by=turn.by, at=turn.at)
            elif held.by != turn.by and held.evidence != "named":
                held.evidence, held.taken_at = "named", turn.at

    def speaking(self, now: float) -> str:
        """Who has the floor at `now`, or nobody."""
        medium_speaking = False
        for turn in reversed(self.turns):
            if turn.at <= now and (turn.until is None or turn.until > now):
                if turn.by != IT:
                    return turn.by
                medium_speaking = True
        return IT if medium_speaking else ""

    def quiet(self, now: float) -> float:
        """How long nobody in the with has spoken; nothing while somebody is."""
        people = [turn for turn in self.turns if turn.by != IT and turn.at <= now]
        if not people:
            return max(0.0, now - self.began)
        if any(turn.until is None or turn.until > now for turn in people):
            return 0.0
        return max(0.0, now - max(turn.until for turn in people if turn.until is not None))

    def moment(self, now: float) -> float | None:
        """How far into one of this pair's usual silences `now` is, in [0, 1].

        The part of the silences they have left that were no longer than
        this one. Nothing to read before they have left a silence.
        """
        if self.speaking(now) in (HER, THEM):
            return 0.0
        if self.invited and not self.silences and not self.prior_silences:
            return 1.0  # asked to talk as it goes, and no pause of theirs to break
        return _share_below((*self.prior_silences, *self.silences)[-_WINDOW:], self.quiet(now))

    def welcome(self) -> float:
        """How likely a remark of hers is to be taken up, from how her remarks have been.

        The mean of what the counts leave possible, starting from knowing
        nothing (Laplace 1814).
        """
        settled = self.remarks - self.went_by - (1 if self._waiting is not None else 0)
        return (self.prior_taken_up + self.taken_up + self.invited + 1) / (self.prior_settled + settled + self.invited + 2)

    # ── common ground ─────────────────────────────────────────────────

    def in_common(self, key: str) -> bool:
        """Whether both can be taken to know of it: grounded in talk, or in view of both."""
        held = self.ground.get(key)
        return held is not None and held.evidence in {"named", "in view"}

    def she_has_said_her_piece(self, key: str) -> bool:
        return key in self.remarked_on

    # ── what is in view ───────────────────────────────────────────────

    def measure_view_change(self, words: set[str]) -> float | None:
        last = self._screen_words
        self._screen_words = words
        if last is None or not (words | last):
            return None
        return 1.0 - len(words & last) / len(words | last)

    def shown(
        self,
        what: str,
        at: float,
        *,
        where: tuple[float, float, float, float] | None = None,
        change: float | None = None,
        shared: bool = False,
        on_display: str = "",
    ) -> Shown:
        """Retain a view and ground it jointly only when its audience is known."""
        seen = Shown(at=at, what=str(what), where=where, change=change, shared=shared, on_display=on_display)
        self.field_of_view.append(seen)
        key = str(what).strip()
        if shared and key and not self.in_common(key):
            self.ground[key] = Grounded(by=IT, at=at, evidence="in view", taken_at=at)
        return seen

    def in_view(self, at: float) -> Shown | None:
        """Read the latest view by observation time, including delayed arrivals."""
        return max((seen for seen in reversed(self.field_of_view) if seen.at <= at),
                   key=lambda seen: seen.at, default=None)

    def before(self, at: float, *, steps: int = 1) -> Shown | None:
        """What was in view `steps` changes of the field before what was showing at `at`."""
        earlier = sorted((seen for seen in self.field_of_view if seen.at <= at), key=lambda seen: seen.at)
        return earlier[-1 - steps] if len(earlier) > steps else None

    def eventful(self) -> float | None:
        """How much the field is changing now against how much it has changed, in [0, 1]."""
        changes = [seen.change for seen in sorted(self.field_of_view, key=lambda seen: seen.at)
                   if seen.change is not None]
        if not changes:
            return None
        return _share_below(changes[:-1], changes[-1]) if len(changes) > 1 else None

    # ── ending ────────────────────────────────────────────────────────

    def leave(self, by: str, at: float) -> None:
        """One of them left. A with is ended by leaving and by nothing else."""
        if self.ended is None:
            self.ended, self.left_by = at, by

    def status(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        view = self.in_view(now)
        return {
            "who": self.who,
            "what": self.what,
            "proposed_by": self.proposed_by,
            "open": self.open,
            "for_s": round((self.ended or now) - self.began, 1),
            "turns": len(self.turns),
            "quiet_s": round(self.quiet(now), 1),
            "moment": self.moment(now),
            "welcome": round(self.welcome(), 3),
            "remarks": self.remarks,
            "taken_up": self.taken_up,
            "in_common": sorted(key for key in self.ground if self.in_common(key)),
            "in_view": view.what if view and view.shared else "",
        }


class Together:
    """The shared activities, identified by participant and conversation."""

    def __init__(self) -> None:
        self._lock = checked_lock("together.withs")
        self._withs: dict[tuple[str, str], With] = {}
        self._past: deque[With] = deque(maxlen=_WINDOW)

    def begin(self, who: str, what: str, *, proposed_by: str = THEM, at: float | None = None,
              session_id: str | None = None) -> With:
        """She and `who` are doing `what` together in this conversation."""
        at = time.time() if at is None else at
        session_id = current_conversation_session() if session_id is None else session_id
        key = session_id, who
        # Ambient perception repeatedly asks for an existing activity.
        # Its current clock does not require another history lookup.
        with self._lock:
            held = self._withs.get(key)
            if held is not None and held.open and held.what == what:
                return held
        left = None
        timing = _prior_timing(who, what, session_id) if session_id else {}
        with self._lock:
            held = self._withs.get(key)
            if held is not None and held.open:
                if held.what == what:
                    return held
                held.leave(HER, at)
                self._past.append(held)
                left = held
            new = self._withs[key] = With(
                who=who, what=what, proposed_by=proposed_by, began=at, session_id=session_id,
                prior_silences=timing.get("silences", ()), prior_settled=timing.get("settled", 0),
                prior_taken_up=timing.get("taken_up", 0),
            )
        if left is not None:
            # A with she left for another goes on her record as one ended does; it went nowhere before.
            _on_her_record(left)
        return new

    def current(self, who: str | None = None, *, session_id: str | None = None) -> With | None:
        """Find an activity in the given conversation."""
        session_id = current_conversation_session() if session_id is None else session_id
        with self._lock:
            if who is not None:
                held = self._withs.get((session_id, who))
                return held if held is not None and held.open else None
            open_now = [held for (scope, _), held in self._withs.items() if scope == session_id and held.open]
            return max(open_now, key=lambda held: held.began) if open_now else None

    def record_speech(
        self, expected: With, by: str, at: float, *, about: tuple[str, ...], unprompted: bool = False,
    ) -> bool:
        """Attach a completed reading to the same activity and conversation it observed."""
        if expected.session_id != current_conversation_session():
            return False
        with self._lock:
            held = self._withs.get((expected.session_id, expected.who))
            if held is not expected or not held.open or not held.began <= at:
                return False
            if any(turn.by != IT and turn.at > at for turn in held.turns):
                return False
            held.said(by, at, about=about, until=at, unprompted=unprompted)
            return True

    def pointed_view(self, expected: With, said: str, *, at: float) -> str:
        from core.conversation.our_shared_past import current_shared_past_scope
        from core.runtime.principal_context import current_relational_principal
        from core.together.pointing import pointing_references, reading

        references = pointing_references(said)
        if not references or not expected.session_id or expected.session_id != current_conversation_session():
            return ""
        with self._lock:
            held = self._withs.get((expected.session_id, expected.who))
            if held is not expected or not held.open or at < held.began:
                return ""
            views = tuple(held.field_of_view)
        scope = current_shared_past_scope()
        principal = current_relational_principal()
        if not principal or held.who != f"person:{principal}":
            return ""
        if scope and (scope.principal_id != principal or scope.session_id != held.session_id):
            return ""
        return reading(tuple(v for v in views if v.at >= held.began), at=at, references=references,
                       allow_display=bool(scope and scope.includes_local_watch_history))

    def record_view(self, expected: With, title: str, words: set[str], *, began: float, at: float) -> bool:
        """Attach the view only when no newer observation overlaps this capture."""
        if expected.session_id != current_conversation_session():
            return False
        with self._lock:
            held = self._withs.get((expected.session_id, expected.who))
            if held is not expected or not held.open or not held.began <= began <= at:
                return False
            if any(view.at >= began for view in held.field_of_view):
                return False
            held.shown(title, at, change=held.measure_view_change(words))
            return True

    def end(self, who: str, *, by: str, at: float | None = None,
            expected: With | None = None, session_id: str | None = None) -> With | None:
        at = time.time() if at is None else at
        session_id = current_conversation_session() if session_id is None else session_id
        key = session_id, who
        with self._lock:
            held = self._withs.get(key)
            if held is None or (expected is not None and held is not expected):
                return None
            del self._withs[key]
            held.leave(by, at)
            self._past.append(held)
        _on_her_record(held)
        return held

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "open": [held.status() for held in self._withs.values() if held.open],
                "past": len(self._past),
            }


def _prior_timing(who: str, what: str, session_id: str) -> dict[str, Any]:
    try:
        from core.conation.what_she_wants import get_what_she_wants

        return get_what_she_wants().shared_timing(who, what, session_id)
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("together", exc, severity="info", action="began the activity with its current observations")
        return {}


def _on_her_record(held: With) -> None:
    """A with that ended goes on her record: what it was, and her remarks in it.

    A with is held in memory and goes when the process does, so her
    interjections, the remarks nobody asked for, and whether they were taken
    up left nothing to read afterwards (Bryan, 21 October 2026).
    """
    try:
        from core.conation.what_she_wants import get_what_she_wants

        get_what_she_wants().note_with({
            "who": held.who, "what": held.what, "proposed_by": held.proposed_by,
            "began": held.began, "ended": held.ended, "left_by": held.left_by,
            "remarks": held.remarks, "taken_up": held.taken_up, "went_by": held.went_by,
            "invited": held.invited, "session_id": held.session_id,
            "silences": list(held.silences),
            "settled_remarks": held.remarks - held.went_by - int(held._waiting is not None),
        })
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("together", exc, severity="warning", action="a with that ended was not put on her record")


_TOGETHER: Together | None = None
_TOGETHER_LOCK = checked_lock("together.singleton")


def get_together() -> Together:
    global _TOGETHER
    with _TOGETHER_LOCK:
        if _TOGETHER is None:
            _TOGETHER = Together()
        return _TOGETHER
