"""What something she is doing is to her as it goes, and what she says of it when saying is worth more than quiet.

Bryan, 4 December 2026, of her games against Stockfish: "instead of just the move, in chat she actually said why she
made a move. Like the actual intellectual coherent reason or strategy or feeling behind it ... Maybe something
surprised her. Maybe she thinks the game is hard ... Not hardcoded or scripted of course ... we're not prompting the
model to just make things up", and then: "Lets actually include her mind and cognition. Not just make it a report.
Real Aura saying how she feels and what she's thinking. Not timed. Not scripted."

What she said as she played was a set sentence for every move ("They played ..., as I expected."; "I played .... I
judge myself ahead by about 0.8 of my commonest piece"), and nothing of a game reached what she feels: an answer she
never saw coming moved nothing in her. Each turn of something she does against or beside another party now comes here
as her own systems hold it (`ATurnOfIt`), and three things follow from it, none of them her model's:

    what it is to her   The turn goes to her interiority (core/interiority) as an event with the other party as its
                        subject and what she is doing as its object. Her ledger is told first what her systems hold of
                        it: how far the turn moved her chance of what she wants, read off what her judgements have come
                        to; how expected the other's turn was, by how often what she foresees of them comes true; and
                        the rivalry her record shows, their standard being what their games against her have come to.
                        Her appraisal, her faculties and her core affect make of it what they make, and it lands on her
                        affect as everything else she feels does.
    whether to say it   The with she is in with the person she is doing it for decides (core/together/a_with.py), as it
                        decides a remark on a film (core/together/when_to_say_something.py): what the turn moved her by
                        is what saying something is worth, and how her remarks have been taken up is how welcome one is.
                        No clock and no count of turns enters.
    what she says       Her next turn in her conversation, with the turn and what it is to her beside it as a reading
                        (core/brain/her_unprompted_turn.py). Her model puts it into words. Nothing tells it what to say,
                        how long to be, or what to feel, and her Will takes it or not as it takes everything she says
                        unasked.

Nothing here knows what she is doing: a turn is what the other did, what she did, why, and what her chances were.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_async_lock
from core.together.a_with import HER, THEM, Together, With, get_together
from core.together.when_to_say_something import Say, worth_saying_now

logger = logging.getLogger("Aura.Together.AsItGoes")

__all__ = ["HEADING", "ORIGIN", "ATurnOfIt", "AsItGoes", "composed_after", "the_reading", "what_it_is_to_her"]

#: What her model reads the turn under, beside her conversation.
HEADING = "WHAT IS GOING ON IN WHAT YOU ARE DOING, AND WHAT IT IS TO YOU"

#: Her turn's name in her log and on her generation lane.
ORIGIN = "as_it_goes"

#: The least time a turn of hers on it may take: what her host monitor's turn is given (core/fictional/jarvis.py).
COMPOSE_LEAST_S = 25.0


@dataclass(frozen=True)
class ATurnOfIt:
    """One turn of something she does against or beside another party, as her own systems hold it.

    Every field is something one of her systems wrote or measured, and none is her model's. A field nothing measured is
    left empty, and an empty field is not given to her as anything.
    """

    #: What she is doing, as the part of her doing it names it.
    doing: str
    #: The other party, by a name that stays the same from one time to the next; empty where there is none.
    other: str = ""
    #: What the other did, in the words her systems use for it.
    theirs: str = ""
    #: A transition for which the observation or legal rule is still open.
    unresolved_transition: str = ""
    #: Whether she had foreseen what the other did: None where she foresaw nothing.
    foreseen: bool | None = None
    #: What she had foreseen instead, where it was something else.
    instead: str = ""
    #: Of the other's turns she foresaw something for, how many came as she foresaw, and how many there were.
    foresaw: tuple[int, int] = (0, 0)
    #: Her chance of what she wants, read off what her judgements have come to, before the other's turn and now.
    chance_before: float | None = None
    chance_now: float | None = None
    #: What she did, and the reason her systems give for it.
    mine: str = ""
    because: str = ""
    #: What she expects next.
    expects: str = ""
    #: Whether her look at what she decided was far more unsteady than her looks in this have been; None where it was
    #: not read.
    hard: bool | None = None
    #: What the times she has done this against them came to for her, as a share, and how many times there were.
    record: tuple[float, int] | None = None
    #: What she was shown of it when it began, as it was shown.
    shown_at_the_start: str = ""
    #: How it ended, where it has.
    ended: str = ""

    @property
    def moved(self) -> float | None:
        """How far the turn moved her chance of what she wants."""
        if self.chance_before is None or self.chance_now is None:
            return None
        return self.chance_now - self.chance_before

    def expected(self) -> float | None:
        """How expected the other's turn was: how often what she foresees of them comes true, where it came as she
        foresaw, and how often it does not, where it came otherwise. Laplace's rule over her count, so a first turn is
        an even chance and not a certainty (Laplace 1814)."""
        if self.foreseen is None:
            return None
        right, asked = self.foresaw
        comes_true = (max(0, right) + 1.0) / (max(0, asked) + 2.0)
        return comes_true if self.foreseen else 1.0 - comes_true

    def their_standard(self) -> float | None:
        """What their times against her have come to for them, by Laplace's rule over her record."""
        if self.record is None:
            return None
        share, times = self.record
        times = max(0, int(times))
        return (times * (1.0 - max(0.0, min(1.0, share))) + 1.0) / (times + 2.0)


def _faculty_name(faculty_id: str) -> str:
    """A faculty's name as her interiority files it, without its number: f37_rival_friend is "rival friend"."""
    head, _, rest = faculty_id.partition("_")
    named = rest if head[:1] == "f" and head[1:].isdigit() else faculty_id
    return named.replace("_", " ")


def what_it_is_to_her(turn: ATurnOfIt, service: Any = None) -> Any:
    """Her interiority's appraisal of the turn, with her ledger told first what her systems hold of it; None where her
    interiority cannot be reached.

    The ledger notes are set for every turn, and cleared where this turn has nothing for them, so that nothing one turn
    measured is read as the next one's.
    """
    from core.interiority.event import EventKind, InteriorEvent

    if service is None:
        from core.interiority.service import get_interiority

        service = get_interiority()
    ledger = service.ledger
    kind = EventKind.GOAL if turn.ended else EventKind.SOCIAL
    subject = turn.other or None
    moved = turn.moved
    if moved is None:
        ledger.notes.forget_goal_delta(turn.doing)
    else:
        ledger.notes.note_goal_delta(turn.doing, moved)
    expected = turn.expected()
    if expected is None:
        ledger.notes.forget_expectation(str(kind), subject)
    else:
        ledger.notes.note_expectation(str(kind), subject, expected)
    standard = turn.their_standard()
    if subject is not None and standard is not None:
        # What a contest gives one side it takes from the other, so their ends are opposed wholly; what she rates
        # their judgement at, and the standard they set, is what their times against her have come to.
        ledger.standing.rivalry(subject, turn.doing, opposition=1.0, regard=standard, standard=standard)
    event = InteriorEvent(kind, summary=(turn.theirs or turn.mine or turn.ended)[:200], subject=subject,
                          object=turn.doing, source=ORIGIN)
    state = service.tick(event)
    frame, activations = service.last_frame(), service.last_activations()
    if frame is None or frame.event.event_id != event.event_id:
        # Another event was appraised between: this one's appraisal again, and none of the other's faculties.
        frame, activations = service.appraisal.appraise(event, None), ()
    ledger.notes.note_seen(str(kind), subject)
    transmitted = dict(getattr(state, "transmitted", None) or {})
    stirred = tuple(sorted(((_faculty_name(a.faculty), transmitted.get(a.faculty, a.intensity), a.tendency)
                            for a in activations if a.fired and a.tendency), key=lambda one: -one[1]))
    return Felt(state=state, frame=frame, stirred=stirred)


@dataclass(frozen=True)
class Felt:
    """What a turn was to her: the state her faculties came to, and the appraisal of the turn itself."""

    state: Any
    frame: Any
    #: The faculties the turn stirred that are a readiness for something, strongest first: name, how strongly, and
    #: what it readies her for. The cellular ones and the ledger's auditors ready her for nothing and are left out.
    stirred: tuple[tuple[str, float, str], ...] = ()

    def this_turn(self) -> Any:
        """Her core affect from this turn's appraisal alone (core/interiority/core_affect.py), apart from what her
        faculties carry over from the turns before it."""
        from core.interiority.core_affect import core_affect_with_basis

        return core_affect_with_basis(self.frame)[0]

    def weight(self) -> float:
        """How much the turn matters to her, in [0, 1]: how much of what she holds it touches, times how far it moved
        her, by what it did to what she wants or by how far it was from what she expected, either or both. Scherer's
        relevance gates the other two, as it does in her appraisal. Surprise is how far a belief moves (Ely, Frankel and
        Kamenica 2015), so a turn she foresaw that changed her chances counts as well as one she did not foresee.

        Measured on seven turns of a game: one foreseen that left her chances as they were weighs 0.28, one foreseen
        that raised them by a quarter 0.40, one unforeseen that lowered them by an eighth 0.50, and a loss she had
        judged twenty in a hundred likelier to be a win than it was weighs 0.30."""
        def read(name: str) -> float:
            reading = self.frame.get(name)
            return max(0.0, min(1.0, abs(float(reading.value)))) if reading.present else 0.0

        moved = 1.0 - (1.0 - read("congruence")) * (1.0 - read("expectation_deviation"))
        return max(0.0, min(1.0, read("relevance") * moved))


def the_reading(turn: ATurnOfIt, felt: Felt | None = None) -> str:
    """The turn and what it is to her, as her model reads it beside her conversation. What was measured is given as it
    was measured, and what was not is left out."""
    lines = [f"What you are doing: {turn.doing}" + (f", against {turn.other}." if turn.other else ".")]
    if turn.shown_at_the_start:
        lines.append(f"What you were shown as it began: {' '.join(turn.shown_at_the_start.split())}")
    if turn.theirs:
        line = f"What they did: {turn.theirs}."
        if turn.foreseen is True:
            line += " You had foreseen it."
        elif turn.foreseen is False:
            line += f" You had foreseen {turn.instead}." if turn.instead else " You had foreseen something else."
        lines.append(line)
    elif turn.unresolved_transition:
        lines.append(f"Unresolved transition: {turn.unresolved_transition}")
    right, asked = turn.foresaw
    if asked:
        lines.append(f"Of their turns you foresaw something for, {right} of {asked} came as you foresaw.")
    if turn.chance_now is not None:
        when = "before their turn" if turn.theirs else "at your previous evaluated position"
        before = f"{turn.chance_before:.0%} {when}, " if turn.chance_before is not None else ""
        lines.append(f"Your chance of what you want, read off what your judgements have come to: {before}"
                     f"{turn.chance_now:.0%} now.")
    if turn.mine:
        lines.append(f"What you did: {turn.mine}." + (f" Why, as your search gives it: {turn.because}" if turn.because
                                                      else ""))
    if turn.hard:
        lines.append("Your look at what you decided was far more unsteady than your looks in this have been: its "
                     "answer kept moving as you looked further.")
    if turn.expects:
        lines.append(f"What you expect next: {turn.expects}.")
    if turn.record is not None and turn.record[1]:
        lines.append(f"The {turn.record[1]} times you have done this against them came to {turn.record[0]:.0%} for "
                     "you.")
    if turn.ended:
        lines.append(f"How it ended: {turn.ended}.")
    if felt is not None:
        affect = felt.this_turn()
        if not affect.empty:
            lines.append(f"What it moved in you, as your appraisal of it measures: valence {affect.valence:+.2f}, "
                         f"arousal {affect.arousal:+.2f}, engagement {affect.engagement:+.2f}.")
        if felt.stirred:
            lines.append("What it stirred, strongest first: " + "; ".join(
                f"{name} {strength:.2f}, readying you to {tendency}" for name, strength, tendency in felt.stirred) + ".")
        named = [impulse.impulse for impulse in getattr(felt.state, "emotion_impulses", ()) or ()]
        if named:
            lines.append("Named: " + ", ".join(f"{one.emotion} {one.strength:.2f}" for one in named) + ".")
    return "\n".join(lines)


async def _her_turn(heading: str, reading: str, looked_with: tuple[str, dict[str, Any]] | None = None) -> str:
    from core.brain.her_unprompted_turn import her_turn_on

    return await her_turn_on(heading, reading, origin=ORIGIN, least_s=COMPOSE_LEAST_S, to_someone_here=True,
                             looked_with=looked_with)


def composed_after(call: tuple[str, dict[str, Any]]) -> Callable[[str, str], Awaitable[str]]:
    """Her turn on a turn of what ``call`` is doing, a call of hers still running: the turn reaches her as what came
    back from it, in her template's form for a call of hers.

    Given without one, a turn went into her conversation as the person's words. LIVE 5 December 2026, 16:26 UTC, in a
    game she was playing against Stockfish, her remark on her own move was "I'm seeing you mid-game ... You moved your
    queen from a4 to d1"."""

    async def compose(heading: str, reading: str) -> str:
        return await _her_turn(heading, reading, looked_with=call)

    return compose


async def _to_the_person(text: str) -> bool:
    from core.runtime.service_access import resolve_orchestrator

    orchestrator = resolve_orchestrator()
    emit = getattr(orchestrator, "emit_spontaneous_message", None) if orchestrator is not None else None
    if emit is None:
        return False
    came = await emit(text, origin=ORIGIN)
    if isinstance(came, dict) and came.get("ok") is False:
        logger.info("what she had to say of a turn was held back: %s", came.get("reason") or came)
        return False
    return True


def _lands(state: Any) -> None:
    """What the turn was to her, onto her affect, as every appraisal of hers lands (core/interiority/service.py)."""
    try:
        from core.interiority.service import get_interiority

        if not get_interiority().apply_soon(state):
            logger.info("what a turn was to her was not taken onto her affect")
    except (ImportError, AttributeError, RuntimeError) as exc:
        record_degradation("together", exc, severity="info", action="what a turn was to her did not reach her affect")


def _who() -> str:
    from core.together.taking_it_up import the_person_she_is_with

    return the_person_she_is_with()


@dataclass
class AsItGoes:
    """One undertaking of hers, from its first turn to its end: what each turn is to her, and her turns on it.

    ``watched`` is whether somebody she could be talking to is there: an undertaking somebody asked her for is, and her
    own practice, which begins only when nobody has been at the machine for a while, is not, so in it what each turn is
    to her is felt and nothing is said. ``invited`` is how many remarks of hers the person's asking her to think out
    loud counts for, as remarks taken up, as it does while they watch something together (core/skills/watching_together.py).
    """

    doing: str
    watched: bool = True
    invited: int = 0
    together: Together | None = None
    appraise: Callable[[ATurnOfIt], Felt | None] = what_it_is_to_her
    compose: Callable[[str, str], Awaitable[str]] = _her_turn
    say: Callable[[str], Awaitable[bool]] = _to_the_person
    who: Callable[[], str] = _who
    lands: Callable[[Any], Any] | None = None
    clock: Callable[[], float] = time.time
    #: What each turn came to: whether she spoke, and why.
    weighed: list[Say] = field(default_factory=list)
    #: What she said, in order.
    said: list[str] = field(default_factory=list)
    #: How much each turn mattered to her, the newest last.
    weights: list[float] = field(default_factory=list)
    _held: With | None = None
    _who_with: str = ""
    _began_it: bool = False
    _composing: bool = False
    _finished: bool = False
    _last_at: float | None = None
    _tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    _ending_turn: ATurnOfIt | None = field(default=None, init=False)
    _ending_felt: Felt | None = field(default=None, init=False)
    _ending_ready: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _lock: Any = field(default_factory=lambda: checked_async_lock("core.together.as_it_goes.AsItGoes"))

    def took(self, turn: ATurnOfIt) -> None:
        """A turn, given from the loop that does the work: it goes on without waiting for what follows from it."""
        from core.runtime.task_ownership import create_owned_asyncio_task

        try:
            task = create_owned_asyncio_task(self.take(turn), name="as_it_goes")
        except RuntimeError as exc:
            record_degradation("together", exc, severity="info", action="a turn went by without reaching her")
            return
        if turn.ended and self._ending_turn is None:
            self._ending_turn = turn
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def ending_appraisal(self, outcome: str, *, within_s: float = 0.5) -> dict[str, Any]:
        """Read this undertaking's observed ending without waiting for its narration."""
        turn = self._ending_turn
        if turn is None or turn.ended != outcome:
            return {}
        if not self._ending_ready.is_set():
            try:
                await asyncio.wait_for(self._ending_ready.wait(), timeout=within_s)
            except TimeoutError:
                return {}
        felt = self._ending_felt
        if felt is None:
            return {}
        frame = felt.frame
        event = frame.event
        if event.source != ORIGIN or event.object != turn.doing or event.summary != outcome or not event.event_id:
            return {}
        record: dict[str, Any] = {"ended": outcome, "event_id": event.event_id}
        congruence = frame.get("congruence")
        if (turn.moved is not None and congruence.present and congruence.source == "ledger:goal-delta"
                and math.isclose(congruence.value, turn.moved)):
            record["goal_change"] = congruence.value
        if "goal_change" in record or frame.get("pleasantness").present:
            valence = felt.this_turn().valence
            if math.isfinite(valence):
                record["valence"] = valence
        return record if "valence" in record or "goal_change" in record else {}

    def ends(self) -> None:
        """The undertaking is over: what its turns set going finishes after it, and nothing waits for that."""
        from core.runtime.task_ownership import create_owned_asyncio_task

        try:
            create_owned_asyncio_task(self.finished(), name="as_it_goes.finished")
        except RuntimeError as exc:
            record_degradation("together", exc, severity="info", action="a with begun for a game was left open")

    async def finished(self, within_s: float = COMPOSE_LEAST_S * 2) -> None:
        """Wait, for at most ``within_s``, for what the turns given set going; a with begun for this undertaking ends
        with it, and goes on her record as every with does."""
        self._finished = True
        if self._tasks:
            await asyncio.wait(list(self._tasks), timeout=within_s)
        if self._began_it and self._held is not None and self._held.open:
            (self.together or get_together()).end(
                self._who_with, by=HER, expected=self._held, session_id=self._held.session_id,
            )

    async def _with(self, now: float) -> With | None:
        if not self.watched or self._finished:
            return None
        if self._held is not None:
            return self._held if self._held.open else None
        try:
            who = await asyncio.to_thread(self.who)  # read off her record, which is not read on the loop
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("together", exc, severity="info", action="her turns on what she did went unsaid")
            return None
        if not who:
            return None
        if self._finished:
            return None
        together = self.together or get_together()
        # Its own with, and not whichever was open. LIVE 4 December 2026, 22:31: the game's turns went into "keeping
        # company at the desk", begun before it, and were weighed against the screen as it had been before the game.
        before = together.current(who)
        held = together.begin(who, self.doing, proposed_by=THEM, at=now)
        self._began_it = held is not before
        held.invited = max(held.invited, self.invited)
        self._held, self._who_with = held, who
        return held

    async def take(self, turn: ATurnOfIt) -> Say | None:
        """What the turn is to her, and whether she says anything of it; what was weighed, or None where nothing was.

        A turn matters to her as much as its weight (``Felt.weight``) stands above the turns before it in this
        undertaking: most turns of anything are ordinary, and one that is not is what a person doing it remarks on.
        This is how a remark at the desk is weighed against the looks before it (core/together/remarks.py,
        ``against_usual``).
        """
        async with self._lock:
            key = f"{self.doing}, turn {len(self.weights) + 1}"
            try:
                felt = await asyncio.to_thread(self.appraise, turn)
            except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                record_degradation("together", exc, severity="warning",
                                   action="a turn of what she was doing did not reach what she feels")
                felt = None
            if turn is self._ending_turn:
                self._ending_felt = felt
                self._ending_ready.set()
            if felt is not None:
                (self.lands or _lands)(felt.state)
            weight = felt.weight() if felt is not None else 0.0
            before = list(self.weights)
            self.weights.append(weight)
            stands_out = sum(1 for earlier in before if earlier < weight) / len(before) if before else 0.5
            now = self.clock()
            held = await self._with(now)
            if held is None:
                return None
            # How fast it is going now: turns a second since the last. What a turn did to her chances was given here
            # first, which is her own reading and not what is in view, and it made a turn cost the more to speak of
            # the more it mattered to her. A turn is what the shared thing does, and a quick run of them holds the
            # eye as a long pause does not.
            since = now - self._last_at if self._last_at is not None else None
            self._last_at = now
            shown = held.shown(key, now, change=None if since is None else 1.0 / max(since, 1e-3))
            # Once the next turn comes this one is not there to point at, as a moment of a film is not
            # (core/skills/watching_together.py): all of what saying it is worth is lost by waiting.
            say = worth_saying_now(held, now, interest=weight * stands_out, thing=key, lost_by_waiting=1.0)
            self.weighed.append(say)
            busy = self._composing
            logger.info("%s: %s (%s).", key, "she says something" if say.speak and not busy else "she stays quiet",
                        "she is still putting the last into words" if busy else say.why)
            if not say.speak or busy:
                return say
            previous_turn = held.turns[-1] if held.turns else None
            self._composing = True
        try:
            text = await self.compose(HEADING, the_reading(turn, felt))
            latest_turn = held.turns[-1] if held.turns else None
            ready_at = self.clock()
            still_here = (not self._finished and held.open and held.in_view(ready_at) is shown
                          and latest_turn is previous_turn and not held.speaking(ready_at))
            if text and still_here and await self.say(text):
                self.said.append(text)
                at = self.clock()
                held.said(HER, at, about=[key], until=at, unprompted=True)
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError, TimeoutError) as exc:
            record_degradation("together", exc, severity="info", action="what she had to say of a turn was not said")
        finally:
            self._composing = False
        return say
