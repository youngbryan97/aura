"""Read shared participation questions and keep observed joint activities in step.

An independent language reading can put a joint action to Aura's preference
record. Starting that activity belongs to the runtime that performs it.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from core.runtime.errors import record_degradation
from core.together.a_with import HER, THEM, Together, With, get_together
from core.together.her_answer import her_answer

if TYPE_CHECKING:
    from core.conversation.our_shared_past import SharedPastScope

logger = logging.getLogger("Aura.Together")

__all__ = ["TakingItUp", "begin_hearing", "get_taking_it_up", "install", "the_person_she_is_with"]

HEADER = "## WHAT WAS PROPOSED TO YOU AND WHAT YOUR RECORD SAYS YOU WANT"
SENSES_HEADER = "## WHAT YOU CAN SENSE AND REACH NOW"
SCREEN_HEADER = "## WHAT IS ON THE SCREEN"

#: The parts of hearing that are begun with the turn (core/runtime/begun_early.py).
SENSES, SCREEN, SUBJECTS = "her senses", "the screen", "what it is about"


class TakingItUp:
    def __init__(self, *, record: Any = None, together: Together | None = None) -> None:
        self._record = record
        self._together = together
        self._this: dict[str, Any] = {}
        self._turn_read: ContextVar[dict[str, Any] | None] = ContextVar("aura_together_turn_read", default=None)

    def _her_record(self) -> Any:
        if self._record is None:
            from core.conation.what_she_wants import get_what_she_wants

            self._record = get_what_she_wants()
        return self._record

    def _withs(self) -> Together:
        if self._together is None:
            self._together = get_together()
        return self._together

    def _activity_for_turn(self, who: str) -> With | None:
        from core.conversation.session_scope import current_conversation_session

        held = self._withs().current(who) if who else None
        return held if held is not None and held.session_id == current_conversation_session() else None

    def read(self, said: str, *, who: str, at: float | None = None) -> dict[str, Any]:
        """Read the utterance and record speaking in any activity already under way."""
        from core.language.what_she_is_asked_to_do import (
            joint_action_questions,
            the_parts_that_ask_her,
            the_questions_put_to_her,
        )

        at = time.time() if at is None else at
        original = str(said or "")
        said = " ".join(original.split())
        if not said:
            return {}
        scope = _turn_scope()
        previous = self._read_here()
        if previous.get("_utterance") == original and previous.get("who") == who:
            return previous
        held = self._activity_for_turn(who)
        participation = joint_action_questions(said)
        acts = the_parts_that_ask_her(said)
        questions = the_questions_put_to_her(said)
        kind = "join" if participation else "do" if acts else "ask" if questions else ""
        record = self._her_record()
        about = tuple(f"topic:{subject.title}" for subject in record.about.read_already(said) or ())
        attached = held is not None and self._withs().record_speech(held, THEM, at, about=about)
        answer = her_answer(record, who, about) if participation and who and (held is None or attached) else None
        if not attached:
            held = None
        read = {
            "said": said,
            "_utterance": original,
            "_audience": _audience(),
            "who": who,
            "scope": scope,
            "proposal": {"kind": kind, "source": "utterance_grammar"},
            "answer": answer.as_dict() if answer is not None else None,
            "with": held.status(at) if held is not None and held.open else None,
        }
        if held is not None:
            read["_activity"] = held
            if scope and scope[1] and scope[2] and not acts:
                # Resolve against the original line boundaries. A Markdown
                # quote may otherwise turn into the speaker's own gesture.
                if view := self._withs().pointed_view(held, original, at=at):
                    read["_point"] = (at, view)
        if participation:
            read["joint_action_spans"] = [item.action_span for item in participation]
        self._this = read
        if scope is not None:
            self._turn_read.set(read)
        return read

    def _read_here(self) -> dict[str, Any]:
        scope = _turn_scope()
        read = self._turn_read.get() if scope is not None else self._this
        return read if read and read.get("scope") == scope and read.get("_audience") == _audience() else {}

    async def heard(self, said: str, *, who: str, at: float | None = None) -> dict[str, Any]:
        """Read with the local grammar off the event loop."""
        observed_at = time.time() if at is None else at
        try:
            read = await asyncio.to_thread(self.read, said, who=who, at=observed_at)
        except (ImportError, ArithmeticError, LookupError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "together", exc, severity="warning",
                action="continued without this turn's participation evidence",
            )
            read = {}
        if _turn_scope() is not None:
            self._turn_read.set(read)
        return read

    def left(self, who: str, *, by: str = THEM, at: float | None = None) -> bool:
        """One of them left. Said by whatever surface the with is on: a window closed, a film over, her going.

        Not read from what was said. On her fast model a parting is not told
        from a greeting well enough to end something on
        (core/together/what_was_proposed.py).
        """
        held = self._withs().end(who, by=by, at=at)
        if held is None:
            return False
        self._her_record().stopped(f"with:{held.what}", who)
        logger.info("The with with %s in %s is over; %s left.", who, held.what, by)
        return True

    # ── her turn ──────────────────────────────────────────────────────

    def she_said(
        self, said: str, *, who: str, at: float | None = None, unprompted: bool = False,
        admitted_at: float | None = None,
    ) -> None:
        """Her turn in the with she is in with `who`, if she is in one."""
        held = self._activity_for_turn(who)
        if held is None:
            return
        at = time.time() if at is None else at
        if admitted_at is not None and not held.began <= admitted_at <= at:
            return
        about = tuple(f"topic:{subject.title}" for subject in self._her_record().about.read_soon(str(said or "")) or ())
        self._withs().record_speech(held, HER, at, about=about, unprompted=unprompted)

    async def take_what_it_needs(self, read: dict[str, Any] | None = None) -> None:
        """Read readiness for a grounded request and shared sight for the same ongoing activity."""
        from core.runtime.begun_early import begun

        read = self._read_here() if read is None else read
        if not read or read.get("scope") != _turn_scope() or read.get("_audience") != _audience():
            return
        who = read["who"]
        held = read.get("_activity")
        if (read.get("proposal") or {}).get("kind") not in {"do", "join"} and held is None:
            return
        try:
            measured = await begun(SENSES, "", _her_senses_now)
            read["senses"] = [
                f"- {availability.as_evidence_line()}" for availability in measured.values() if availability.known
            ]
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("together", exc, severity="warning", action="her senses were not measured for this turn")
        if held is None or self._activity_for_turn(who) is not held or not _screen_allowed(held):
            return
        async def read_view() -> tuple[str, float, float]:
            began = time.time()
            screen = await _the_screen_now()
            return screen, began, time.time()

        screen, began, at = await begun(SCREEN, (who, held.began), read_view)
        if screen and self._withs().record_view(
            held, _what_is_in_front(screen), set(screen.lower().split()), began=began, at=at,
        ):
            read["screen"] = screen

    def of_this_turn(self, said: str) -> str:
        """The readings her model is handed with what was said: her answer, her senses, the screen."""
        read = self._read_here()
        if not read or " ".join(str(said or "").split()) != read.get("said"):
            return ""
        blocks = []
        held = read.get("_activity")
        active = held is not None and self._activity_for_turn(read["who"]) is held
        if active and read.get("_point") and read["_utterance"] == said:
            at, prior = read["_point"]
            # A delayed view can supply a rival or private intervening
            # observation. Never silently rebind to it during delivery.
            if self._withs().pointed_view(held, said, at=at) == prior:
                blocks.append(prior)
        if read.get("senses"):
            blocks.append("\n".join([SENSES_HEADER, *read["senses"]]))
        if active and read.get("screen") and _screen_allowed(held):
            blocks.append(f"{SCREEN_HEADER}\n{read['screen']}")
        answer, proposal = read.get("answer"), read.get("proposal") or {}
        if not answer or proposal.get("kind") != "join":
            return "\n\n".join(blocks)
        wants = {
            True: "joining is worth more to you than what you would leave for it",
            False: "what you would leave for it is worth more to you than joining",
            None: "nothing you have met tells joining from staying apart",
        }[answer["joins"]]
        # What she wants and what she would leave, and not the arithmetic
        # under it: handed the numbers, she recited them (live, 13 October,
        # "higher expected value (-0.209 vs +0.266)"). They are in the log and
        # in her record's status for anybody who asks.
        lines = [
            HEADER,
            "- The question asks about an action involving both participants.",
            f"- Your record: {wants}.",
        ]
        if answer["leaving"]:
            lines.append(f"- In the middle of: {answer['leaving']}.")
        if answer["unknown"]:
            lines.append(f"- New to you: {', '.join(key.split(':', 1)[-1] for key in answer['unknown'])}.")
        return "\n\n".join(["\n".join(lines), *blocks])

    def status(self) -> dict[str, Any]:
        turn = {key: value for key, value in self._read_here().items()
                if not key.startswith("_") and key != "screen"}
        return {"this_turn": turn, "withs": self._withs().status()}


def _audience() -> SharedPastScope | None:
    from core.conversation.our_shared_past import current_shared_past_scope

    return current_shared_past_scope()


def _screen_allowed(held: With) -> bool:
    from core.runtime.principal_context import current_relational_principal, relational_principal_scope_is_bound

    scope = _audience()
    if scope is None:
        # Unscoped local activities only. A bound participant needs
        # independent evidence that this conversation owns the desktop.
        return not relational_principal_scope_is_bound()

    return bool(scope.includes_local_watch_history and scope.session_id == held.session_id
                and scope.principal_id == current_relational_principal()
                and held.who == who_it_is(scope.principal_id, ""))


def _turn_scope() -> tuple[str, str, str] | None:
    from core.conversation.session_scope import (
        current_conversation_session,
        current_conversation_turn,
    )
    from core.runtime.principal_context import current_relational_principal

    session, turn = current_conversation_session(), current_conversation_turn()
    return (session, turn, current_relational_principal()) if session or turn else None


def _speaker_for_turn(record: Any) -> str:
    from core.runtime.principal_context import (
        current_relational_principal,
        relational_principal_scope_is_bound,
    )

    if relational_principal_scope_is_bound():
        principal = current_relational_principal()
        return who_it_is(principal, "") if principal else ""
    return who_she_is_with(record)


def who_it_is(person: str, sent_from: str) -> str:
    """The key her record keeps a person under: by name, or by where they write from."""
    return f"person:{str(person or '').strip() or 'someone at ' + str(sent_from or '').strip()}"


#: Readings under way, held so they are not collected before they finish.
_HEARING: set[Any] = set()


#: What the runtime calls its own turns when it names them (core/learning/live_learner.py ``a_persons_turn``): a turn
#: from one is not somebody's. LIVE 20 October 2026, a watching asked for by Bryan was watched with "person:someone at
#: desktop_influence_probe", the autonomy conductor's experiment, the last "person" she had heard from.
_ITS_OWN_TURNS = frozenset({"probe", "benchmark"})


def its_own_turn(origin: str) -> bool:
    """Whether a turn, or a person in her record, is one of the runtime's own: a probe or a benchmark of it."""
    from core.runtime.background_policy import origin_tokens

    return bool(origin_tokens(origin) & _ITS_OWN_TURNS)


def who_she_is_with(record: Any, *, by_name: bool = False) -> str:
    """Who a turn with no name on it is from: whoever she is talking with, or the last person she met.

    ``by_name`` keeps to people she knows by name when there are any: "someone at <place>" is where a turn came from,
    not who.
    """
    people = [thing for thing in getattr(record, "_things", {}).values()
              if thing.kind == "person" and not its_own_turn(thing.key)]
    named = [thing for thing in people if not thing.key.startswith(who_it_is("", ""))]
    if by_name and named:
        people = named
    if not people:
        return who_it_is("", "")
    talking = [thing for thing in people if thing.under_way]
    return max(talking or people, key=lambda thing: (thing.last, thing.key)).key


def the_person_she_is_with() -> str:
    """Who she keeps company with at the desk, by her record: someone she knows by name where there is one.

    LIVE 15 November 2026, the company she kept in the bubble was held with "person:someone at
    desktop_email_reply", her own reply to a mail being the last turn she had heard, while Bryan, at the desk,
    was "person:bryan".
    """
    return who_she_is_with(get_taking_it_up()._her_record(), by_name=True)


def hear_in_the_background(said: str, *, person: str = "", sent_from: str = "") -> None:
    """Read an observed social turn in the background."""
    if its_own_turn(sent_from):
        return
    taking = install()
    try:
        who = who_it_is(person, sent_from) if (person or sent_from) else who_she_is_with(taking._her_record())
        task = asyncio.get_running_loop().create_task(taking.heard(said, who=who), name="what_it_asks_of_her")
    except (RuntimeError, ImportError, AttributeError, OSError) as exc:
        record_degradation(
            "together", exc, severity="warning",
            action="one utterance was not read for what it asks of her",
        )
        return
    _HEARING.add(task)
    task.add_done_callback(_HEARING.discard)


async def heard_in_a_turn(said: str) -> dict[str, Any]:
    """Read the current turn before it reaches the voice."""
    taking = install()
    read = await taking.heard(said, who=_speaker_for_turn(taking._her_record()))
    await taking.take_what_it_needs(read)
    return read


def begin_hearing(said: str) -> None:
    """Begin independent topic and readiness reads alongside turn preparation."""
    from core.runtime.begun_early import begin

    said = " ".join(str(said or "").split())
    if not said:
        return
    try:
        taking = install()
        record = taking._her_record()
        begin(SUBJECTS, said, lambda: asyncio.to_thread(record.about.read, said))
        who = _speaker_for_turn(record)
        if taking._activity_for_turn(who) is not None:
            begin(SENSES, "", _her_senses_now)
    except (ImportError, LookupError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("together", exc, severity="warning", action="what was said is read where it is used instead")


async def _her_senses_now() -> Any:
    """What she can sense and reach, each measured by the precondition its executor runs."""
    from core.self.capability_ledger import get_capability_ledger

    return await asyncio.to_thread(get_capability_ledger().measure_all)


async def _the_screen_now() -> str:
    """The screen as her own screen reading takes it (core/brain/observable_registry.py), or nothing."""
    try:
        from core.brain.observable_grounding import OBSERVABLES

        screen = next((item for item in OBSERVABLES if item.name == "screen"), None)
        if screen is None:
            return ""
        return str(await asyncio.wait_for(screen.read(""), timeout=screen.timeout_s) or "").strip()
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError, TimeoutError) as exc:
        record_degradation("together", exc, severity="warning", action="the screen was not read for this turn")
        return ""


def _what_is_in_front(screen: str) -> str:
    """The first line of a screen reading, which names what is in front."""
    return next((line.strip() for line in screen.splitlines() if line.strip()), "")


def _how_much_changed(held: With, screen: str) -> float | None:
    return held.measure_view_change(set(screen.lower().split()))


_TAKING: TakingItUp | None = None


def get_taking_it_up() -> TakingItUp:
    global _TAKING
    if _TAKING is None:
        _TAKING = TakingItUp()
    return _TAKING


def install() -> TakingItUp:
    """Let the reading of a turn travel to her model with the other readings."""
    from core.brain import what_she_is_given

    taking = get_taking_it_up()
    if taking.of_this_turn not in what_she_is_given.OF_THIS_TURN:
        what_she_is_given.OF_THIS_TURN.append(taking.of_this_turn)
    return taking
