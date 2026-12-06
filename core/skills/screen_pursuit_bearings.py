"""Where the run stands, and which moves are worth making from here.

The options a screen offers, the ways back out of it, the pacing that stops her
hammering a control that is already working, and — the part that matters most —
the moves she will not make, because a pursuit that will try anything is a
pursuit that will eventually try the destructive thing. What is here is
judgement about a run rather than contact with the screen.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from core.cognition.something_she_keeps_true import (
    what_it_rules_out,
    what_to_hold_now,
)
from core.cognition.what_is_still_open import what_is_still_open
from core.cognition.what_would_have_to_be_true import a_way_to_get_there
from core.conversation.word_markers import names_any
from core.runtime.errors import record_degradation
from core.runtime.wall_clock import monotonic_time
from core.runtime.watched_goal import BROWSERS
from core.verify import invariant

from .screen_pursuit_surface import (
    LABEL_REACH,  # noqa: F401
    PRESSABLE_KEYS,
    _bound_to_a_window,  # noqa: F401
    _matches,  # noqa: F401
    _screen_size,  # noqa: F401
    _value_is_on_screen,  # noqa: F401
    labelled_by,  # noqa: F401
    )

logger = logging.getLogger("Aura.ScreenPursuit")


#: The moves offered when a caller does not name its own. Arrow keys are the
#: universal keyboard affordance: they mean something on a board, a list, a
#: map, a carousel, a form. A caller with a richer vocabulary passes its own.
DEFAULT_MOVES: tuple[str, ...] = ("up", "down", "left", "right")


#: How often language is consulted on a run of routine moves.
#:
#: A board changes a little each move, so re-reasoning every single one buys
#: little and costs the whole cycle: measured live, a language pass took
#: about eight seconds and a decision from evidence takes none, on a loop
#: that needs hundreds of moves. Language is asked when the answer is most
#: likely to differ — the first move, after a restart, when what she is doing
#: has stopped working — and periodically in between so the commentary stays
#: hers rather than a run of bandit statistics.
LANGUAGE_EVERY = 5


def screen_options(keys: Sequence[str] = DEFAULT_MOVES) -> list[Any]:
    """The moves really available on a screen, each carrying its own test.

    An option states what should be different once it lands, so the check is
    made by measurement rather than by asking the same faculty that chose.
    For a keypress the honest claim is narrow: the view is not what it was.
    A key that changes nothing is a key that did nothing, whatever the
    keystroke's own receipt said.
    """
    from core.agency.acts_on_two_places import two_places_of
    from core.agency.deliberate_action import ActionOption, Expectation
    from core.agency.what_i_can_do_here import what_is_clicked

    options: list[Any] = []
    for key in keys:
        two = two_places_of(str(key))
        if two is not None:
            options.append(ActionOption(name=str(key).strip(), detail=str(key).strip(),
                                        expectation=Expectation(changed=True, describes=f"the view to be different after {two.said().lower()}")))
            continue
        clicked = what_is_clicked(str(key))
        if clicked is not None:
            options.append(
                ActionOption(
                    name=str(key).strip(),
                    detail=f'click "{clicked}"',
                    expectation=Expectation(
                        changed=True,
                        describes=f'the view to be different after clicking "{clicked}"',
                    ),
                )
            )
            continue
        name = str(key).strip().lower()
        if name not in PRESSABLE_KEYS:
            continue
        options.append(
            ActionOption(
                name=name,
                detail=f"press {name}",
                expectation=Expectation(
                    changed=True,
                    describes=f"the view to be different after {name}",
                ),
            )
        )
    return options


def things_to_click(observation: dict[str, Any], drawn_where: Any) -> tuple[str, ...]:
    """What can be clicked inside the drawing she was sent to play, by its words.

    Nothing at all where the page has not said it is drawing, because a click
    outside a game is a press of somebody's button. Inside it, every piece of
    writing is somewhere she can click, and which of them do anything she finds
    out the way she finds out about keys. A Flash game puts PLAY, NEXT and its
    answers on its own canvas, where only the screen reading can see them.
    """
    if not drawn_where:
        return ()
    from core.agency.what_i_can_do_here import a_click_on
    from core.language.a_way_on import label_is_a_way_on

    regions = [region for region in observation.get("layout") or [] if isinstance(region, dict)]
    found: dict[str, None] = {}
    for region in regions:
        text = " ".join(str(region.get("text") or "").split())
        # Motion can mark a blinking navigation label too. Whole known
        # navigation labels remain candidates; changing scene prose does not.
        if (text and not region.get('pointer_ambiguous') and (not region.get("of_its_own") or label_is_a_way_on(text, from_ocr=True))
                and not _set_as_a_paragraph(region, regions) and not _a_readout(text)):
            for choice in _choices_apart(region):
                found.setdefault(a_click_on(str(choice["text"])), None)
    # And the drawn buttons with no words on them, named by where they are.
    for region in observation.get("shapes") or []:
        if isinstance(region, dict) and region.get("text"):
            found.setdefault(a_click_on(str(region["text"])), None)
    return tuple(found)


@invariant('agency.known_navigation_survives_pixel_animation', scope='agency',
           owner='core/skills/screen_pursuit_bearings.py', observational=False)
def _animated_navigation_invariant() -> tuple:
    assert things_to_click({'layout': [{'text': 'CONTINUE •', 'of_its_own': True},
                                      {'text': 'The scene keeps changing.', 'of_its_own': True}]}, True) == ('click "CONTINUE •"',)
    assert things_to_click({'layout': [{'text': 'NEX7', 'of_its_own': True}]}, True) == ('click "NEX7"',)
    return ()


def _a_readout(text: str) -> bool:
    """Whether writing is a readout rather than a control: no word in it, and not a short number one would pick.

    LIVE 2026-10-07 she clicked a game's score ("00003900") and its lives ("x4", "*3") as if they were buttons.
    A label of a word is a control to try; so is a short number ("1", "12": a level, a choice); a long number, a
    padded one, or a count ("x4") is something to read.
    """
    plain = text.strip()
    # A name, a colon and its value is something to read, whatever the name: LIVE 2026-10-09 she clicked "TOTAL
    # DISTANCE: 0" to see what it did.
    if _NAMED_VALUE.fullmatch(plain):
        return True
    if re.search(r"[A-Za-z]{2,}", plain):
        return False
    return not re.fullmatch(r"[1-9]\d?", plain)


#: A name, a colon, and a value with its unit: "TOTAL DISTANCE: 0", "Fuel: 75%", "Time left: 1:20", "Height: 12 ft.".
_NAMED_VALUE = re.compile(r"[A-Za-z][A-Za-z .'-]{0,30}:\s*[-+$]?[\d][\d.,:/]*\s*(?:%|[A-Za-z]{1,6}\.?)?")


def what_it_says(observation: dict[str, Any], drawn_where: Any) -> str:
    """The prose inside the drawing she was sent to play, in reading order.

    A game's rules, a character's line, a hint: the lines set as a paragraph,
    which are read rather than clicked (see `_set_as_a_paragraph`).
    """
    if not drawn_where:
        return ""
    regions = [region for region in observation.get("layout") or [] if isinstance(region, dict)]
    lines = [
        region for region in regions
        if " ".join(str(region.get("text") or "").split()) and (region.get("of_its_own") or _set_as_a_paragraph(region, regions))
    ]
    return " ".join(" ".join(str(region.get("text") or "").split()) for region in _in_reading_order(lines))


def _in_reading_order(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pieces of writing as they are read: line by line from the top, each line left to right.

    Pieces of one line can sit at slightly different heights (a large digit
    beside small words), and ordered by height alone they come out of order:
    LIVE 2026-10-06 "First to 5 points wins." was said "points wins. First to
    5". A piece whose middle is within half its height of a line's middle is on
    that line.
    """
    def middle(region: dict[str, Any]) -> float:
        return float(region.get("y", 0.0)) + float(region.get("height", 0.0)) / 2

    lines: list[list[dict[str, Any]]] = []
    for region in sorted(regions, key=middle):
        here = middle(region)
        tall = max(0.005, float(region.get("height", 0.0)))
        if lines and abs(here - middle(lines[-1][0])) <= tall / 2:
            lines[-1].append(region)
        else:
            lines.append([region])
    return [region for line in lines for region in sorted(line, key=lambda r: float(r.get("x", 0.0)))]


def _reads_as_a_sentence(text: str) -> bool:
    """Whether one line of writing is a sentence by itself, however it is set: six words or more, or four with a
    comma inside. A button says what it does in a word or a few ("Play", "Click here to play"); LIVE 2026-10-08
    she clicked "Eduardo, Mac and Bloo are raiding", the first line of a game's story, as if it were one."""
    words = re.findall(r"[A-Za-z][A-Za-z'’-]*", text)
    return len(words) >= 6 or (len(words) >= 4 and bool(re.search(r"\w,\s+\w", text)))


def _set_as_a_paragraph(region: dict[str, Any], regions: list[dict[str, Any]]) -> bool:
    """Whether a line of writing runs on into the line under it, as prose does.

    A game's instructions are something to read. LIVE 2026-10-03 04:48, Cow
    and Chicken: Ballet Parking: she clicked "Bump into the cars and make them
    spin like ballistic", then "ballerinas until they reach the parking spot
    that matches", one line of the rules at a time. Lines of a paragraph are
    set less than a line apart, one under another; a button's label stands
    alone with room around it. Measured in the line's own height, so the size
    of the writing does not matter.
    """
    said = str(region.get("text") or "")
    if _reads_as_a_sentence(said):
        return True
    # A line that is wholly a way on is a button, however close it sits under the rules: LIVE 2026-10-08 "START"
    # under a game's last line of instructions was read as part of them, and the game was never started.
    from core.language.a_way_on import how_much_it_leads_on

    if how_much_it_leads_on(said) > 1.0:
        return False
    try:
        x, y = float(region["x"]), float(region["y"])
        width, height = float(region["width"]), float(region["height"])
    # not a failure: a region that is not numbers overlaps nothing
    except (KeyError, TypeError, ValueError):
        return False
    for other in regions:
        if other is region:
            continue
        try:
            ox, oy = float(other["x"]), float(other["y"])
            owidth, oheight = float(other["width"]), float(other["height"])
        except (KeyError, TypeError, ValueError):
            continue
        overlaps = ox < x + width and x < ox + owidth
        line = min(height, oheight)
        # One paragraph is set in one size of type. A game's name over its
        # START button is two sizes, one line apart: LIVE 2026-10-03 08:15 the
        # pair was read out as "It says: GLONFA DOR START" and START was never
        # pressed. What reading text gives as one size differs by a fraction
        # of a line; a title differs from the line under it by half again.
        one_size = max(height, oheight) < line * 1.5
        below, above = oy - (y + height), y - (oy + oheight)
        # And prose runs on: two short lines one over the other are a menu's
        # items or a label on two lines. LIVE-like 2026-10-05 a level select's
        # "Road Rage" over "Backyard" / "Beatdown" was read out as a sentence
        # and only the first level could be clicked.
        short = _words(region) <= SHORT_LINE and _words(other) <= SHORT_LINE
        if overlaps and one_size and not short and (0.0 <= below < line or 0.0 <= above < line):
            return True
    return False


#: The most words a line has that is a label rather than a line of prose.
SHORT_LINE = 3


def _words(region: dict[str, Any]) -> int:
    return len(str(region.get("text") or "").split())


#: What stands between choices set side by side on one line: "Easy / Hard", "1 Player | 2 Players".
_BETWEEN_CHOICES = re.compile(r"\s*[/|•·]\s*")


def _choices_apart(region: dict[str, Any]) -> list[dict[str, Any]]:
    """A line of choices as each choice, where it stands on the line; any other writing as it is.

    Text recognition reads choices set side by side as one piece of writing,
    and the middle of it is the stroke between them. LIVE 2026-10-06, Toonami
    Tunnel Rush's "Easy / Hard": she clicked the stroke, nothing happened, and
    she never clicked either word. Each choice is as wide as its letters are
    of the line's. Only words are choices: "10 / 20" is a count.
    """
    text = " ".join(str(region.get("text") or "").split())
    parts = [part for part in _BETWEEN_CHOICES.split(text) if part]
    if not 2 <= len(parts) <= 4 or not all(re.search(r"[^\W\d_]{2}", part) and len(part.split()) <= SHORT_LINE for part in parts):
        return [region]
    try:
        x, width = float(region["x"]), float(region["width"])
    except (KeyError, TypeError, ValueError):
        return [region]
    apart, at = [], 0
    for part in parts:
        start = text.index(part, at)
        at = start + len(part)
        left, wide = x + width * start / len(text), width * len(part) / len(text)
        apart.append({**region, "text": part, "x": left, "width": wide, "center_x": left + wide / 2})
    return apart


def where_to_click(observation: dict[str, Any], label: str) -> tuple[float, float] | None:
    """The middle of the writing a click move names, in the reading's own frame."""
    from core.agency.what_i_can_do_here import THE_PICTURE

    wanted = " ".join(str(label or "").split()).lower()
    if wanted == THE_PICTURE:
        return (0.5, 0.5)
    layout = [region for region in observation.get("layout") or [] if isinstance(region, dict)]
    for region in [*(choice for line in layout for choice in _choices_apart(line)), *(observation.get("shapes") or []),
                   *(observation.get("objects") or [])]:
        text = " ".join(str((region or {}).get("text") or "").split()).lower()
        if text != wanted:
            continue
        if region.get('pointer_ambiguous'):
            return None
        if region.get('answers_the_pointer') and ('pointer_x' in region or 'pointer_y' in region):
            try:
                if any(isinstance(region.get(key), bool) for key in ('pointer_x', 'pointer_y')):
                    return None
                x, y = float(region['pointer_x']), float(region['pointer_y'])
                return (x, y) if all(0 <= value <= 1 for value in (x, y)) else None
            # not a failure: a pointer that is not numbers is none
            except (KeyError, TypeError, ValueError):
                return None
        try:
            return (
                float(region.get("center_x", region.get("x", 0.0))),
                float(region.get("center_y", region.get("y", 0.0))),
            )
        # not a failure: a centre that is not numbers is none
        except (TypeError, ValueError):
            return None
    return None


@invariant('agency.named_clicks_keep_their_cursor_candidate', scope='agency',
           owner='core/skills/screen_pursuit_bearings.py', observational=False)
def _cursor_anchor_invariant() -> tuple:
    region = dict(text='Continue', center_x=.4, center_y=.5, answers_the_pointer=True, pointer_x=.8, pointer_y=.9)
    assert where_to_click(dict(layout=[region]), 'Continue') == (.8, .9)
    assert where_to_click(dict(layout=[dict(region, pointer_ambiguous=True)]), 'Continue') is None
    assert where_to_click(dict(layout=[dict(region, pointer_x=float('nan'))]), 'Continue') is None
    return ()


#: Controls that begin a task again, by the words they are usually labelled
#: with. Matched against what is really on screen — never inferred, and never
#: clicked unless the run has actually stopped getting anywhere.
RESTART_LABELS = ("new game", "restart", "play again", "try again", "start over", "reset")
_RESTARTS_OF_TWO_WORDS = tuple(label for label in RESTART_LABELS if " " in label)


#: The two ways out of an impasse that are not "keep pressing".
START_OVER = "start over"


SEE_IT_THROUGH = "see it through"


def restart_controls(observation: dict[str, Any]) -> frozenset[str]:
    """Every control on screen that would begin the task again, by its words.

    The set rather than the first one, because what says a task has finished
    is a way back that was NOT there a moment ago. A game that keeps "New
    Game" above the board all game long puts "Try again" over it when it
    ends, and only the second of those is news.
    """
    from core.language.a_way_on import nearly_says

    found: set[str] = set()
    for region in observation.get("layout") or []:
        text = str(region.get("text") or "").strip()
        if not text or len(text) > 40:
            continue
        lowered = text.lower()
        if any(label in lowered for label in RESTART_LABELS):
            found.add(lowered)
        elif nearly_says(lowered, _RESTARTS_OF_TWO_WORDS):
            # Read a letter or two out ("try abain"): the same way back, under the words it was meant to have.
            found.add(nearly_says(lowered, _RESTARTS_OF_TWO_WORDS))
    return frozenset(found)


def a_finished_board_is_showing(observation: dict[str, Any]) -> bool:
    """Recognize a displayed result without assigning a named winner to a side."""
    from core.language.how_a_game_ended import (
        how_it_ended,
        says_an_unresolved_result,
        says_play_is_ongoing,
        what_says_the_game_is_over,
    )

    if not observation.get("window_number") or not restart_controls(observation):
        return False
    words = "\n".join(str(region.get("text") or "") for region in observation.get("layout") or [])
    if says_play_is_ongoing(words):
        return False
    return bool(what_says_the_game_is_over(words) or how_it_ended(words) or says_an_unresolved_result(words))


def a_run_she_can_carry(
    named: Sequence[str],
    from_here: Any,
    foresee: Any,
    pick: Any,
    choices: Sequence[str],
    acted: int,
    changed: int,
) -> list[str]:
    """The moves after this one that are still moves about the situation then.

    A ranking is a judgement about alternatives at one moment. Sent as a
    sequence it is four answers to the same question, executed in order: on a
    page where a key may simply do nothing, the second-best thing to try is
    the next thing to try, and on a board the second-best move is a move for
    a board that no longer exists.

    So a named run keeps going while each step is still what she would choose
    from the board the step before it leaves. That is the same judgement
    carried forward, which is what committing without words claims to be, and
    it is checkable.

    Where she cannot say what the board becomes, a run outlives its own first
    act only where acting here has been SEEN to change nothing. ``acted`` and
    ``changed`` are her own record of that, and the difference between "no
    evidence" and "evidence of nothing" is the whole of it: read as the same
    thing, a fresh world gets four keys a cycle from the first move, no pair
    she learns from spans one act, so nothing is ever recorded as having
    changed — and the condition that lets her go four at a time is the one
    her going four at a time keeps true.

    LIVE 2026-09-04: a ranking of four arrow keys went out as a four-move
    plan every cycle, down then up then left then right, on a board where
    each of them changed everything. Sixty moves a game, no rule ever formed,
    and every pair the learner was handed named an act that did not produce
    it.
    """
    if not named:
        return []
    if foresee is None or from_here is None or pick is None:
        if acted <= 0:
            # Nothing known about this place at all. One act, then look.
            return []
        return [] if changed > 0 else list(named)
    kept: list[str] = []
    where = from_here
    for step in named:
        if pick(where, list(choices)) != step:
            break
        went = foresee(where, step)
        if went is None or went == where:
            break
        kept.append(step)
        where = went
    return kept


def a_way_back_that_was_not_there(
    now: frozenset[str], at_the_start: frozenset[str] | None
) -> bool:
    """Whether a way to begin the task again has APPEARED since it began.

    The appearing is the whole signal. A control that has been on screen
    since before she made a move is furniture — every form with a Reset,
    every wizard with Start Over, every game with a permanent New Game — and
    reading its mere presence as an ending finishes the task on cycle one.

    ``at_the_start`` of None means nothing has been compared against yet, so
    nothing can have appeared.
    """
    if at_the_start is None:
        return False
    return bool(now - at_the_start)


def restart_control(observation: dict[str, Any]) -> tuple[str, float, float] | None:
    """A control on screen that would begin the task again, if there is one."""
    for region in observation.get("layout") or []:
        text = str(region.get("text") or "").strip()
        if not text or len(text) > 40:
            continue
        lowered = text.lower()
        if not any(label in lowered for label in RESTART_LABELS):
            continue
        try:
            return (
                text,
                float(region.get("center_x", region.get("x"))),
                float(region.get("center_y", region.get("y"))),
            )
        except (TypeError, ValueError):
            continue
    return None


def ways_out(observation: dict[str, Any], *, ended: bool = False) -> list[Any]:
    """What she can do about being stuck, as options she chooses between.

    A loop whose only moves are inside the task can only press harder at
    something that has stopped working. These are moves about the task: begin
    it again knowing what she now knows, or finish it badly on purpose,
    because the ending is where the evidence about how it goes wrong is.

    Offered only once the in-task moves have demonstrably stopped working, so
    an ordinary run never sees them and nothing gets restarted casually.
    """
    from core.agency.deliberate_action import ActionOption, Expectation

    # Seeing it through is a way of carrying on with something still going. A
    # thing that has ended has nothing left to see through, and offering it
    # beside starting again made a finished game a choice between two ways of
    # doing nothing about it.
    options: list[Any] = [] if ended else [
        ActionOption(
            name=SEE_IT_THROUGH,
            detail="keep playing this out and learn from how it ends",
            # Needing a reason in words protects live work from being thrown
            # away on a ranking, which is what starting again does. Seeing it
            # through throws nothing away, so it is hers to choose without
            # words. Needing them too, it left a silent voice with nothing it
            # could say yes to, and the run ended there after eighty-eight
            # moves (live, 2026-09-18).
            needs_words=False,
            expectation=Expectation(
                changed=False, describes="to reach the end of this attempt and know why it failed"
            ),
        )
    ]
    control = restart_control(observation)
    if control is not None:
        label, x, y = control
        options.insert(
            0,
            ActionOption(
                name=START_OVER,
                params={"label": label, "x": x, "y": y},
                needs_words=not ended,
                detail=f"begin again with {label!r}, knowing what this attempt taught",
                expectation=Expectation(changed=True, describes="a fresh start on the same task"),
            ),
        )
    return options


#: What she can do when her voice falls behind her hands. Moves about
#: herself rather than about the task, in the same shape as the ways out of
#: an impasse: offered only when the situation is real, chosen through the
#: ordinary deliberation, and recorded with a reason.
SLOW_DOWN = "slow down"


SAY_LESS = "say less"


PRESS_ON = "press on"


def narration_backlog() -> dict[str, int]:
    """How far behind the voice is. Empty when there is no surface to speak to."""
    try:
        from core.perception.ambient_presence import get_ambient_presence

        return dict(get_ambient_presence().narration_backlog())
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return {}


def pacing_options(backlog: dict[str, int]) -> list[Any]:
    """What she can do about acting faster than she can speak.

    Two faculties running at once will not run at the same speed. Noticing
    that is not enough on its own — noticing without a lever is a status
    line — so each of these is something she can actually do: wait for the
    voice to catch up, say less per move, or carry on and let some of it go
    unsaid. Any of the three is a defensible answer, which is why it is a
    decision and not a rule.
    """
    from core.agency.deliberate_action import ActionOption, Expectation

    waiting = int(backlog.get("waiting", 0) or 0)
    if waiting <= 0:
        return []
    return [
        ActionOption(
            name=SLOW_DOWN,
            detail=f"wait for my commentary to catch up — {waiting} line(s) behind",
            expectation=Expectation(changed=False, describes="my words to catch up with my hands"),
            # As long as it can leave her waiting (let_the_voice_catch_up).
            waits_s=CATCH_UP_PATIENCE,
        ),
        ActionOption(
            name=SAY_LESS,
            detail="name each move without explaining it, and keep this pace",
            expectation=Expectation(changed=False, describes="to keep up by saying less"),
        ),
        ActionOption(
            name=PRESS_ON,
            detail="carry on at this pace and let some of it go unsaid",
            expectation=Expectation(changed=False, describes="to keep playing and lose some commentary"),
        ),
    ]


#: The longest she waits for her voice to catch up, in seconds.
CATCH_UP_PATIENCE = 4.0


async def let_the_voice_catch_up(before: dict[str, int], *, patience: float = CATCH_UP_PATIENCE) -> None:
    """Wait for the backlog to drain, bounded, without inventing a delay.

    Sized by the thing actually being waited for rather than by a number
    somebody picked: it returns as soon as the queue is shorter than it was,
    and gives up after ``patience`` seconds so a surface nobody is reading
    cannot stall the run.
    """
    started = monotonic_time()
    was = int(before.get("waiting", 0) or 0)
    while monotonic_time() - started < patience:
        await asyncio.sleep(0.25)
        now = int(narration_backlog().get("waiting", 0) or 0)
        if now < was:
            return


def _ask_again_after(asked_at: int) -> int:
    """How many moves may pass before the question is put again.

    A first plan can wait longer than a second one, because the first is
    waiting for the screen to say which part of it is the task. The horizon
    it waits to is the one past which an approach nobody revisits is a habit.
    """
    from core.agency.standing_strategy import RECONSIDER_AFTER

    return LANGUAGE_EVERY if asked_at >= 0 else RECONSIDER_AFTER


def _time_left(began: float, max_seconds: float, deadline_at: float) -> float:
    """What is left of the budget, on whichever clock started first.

    A caller that began counting before this action did says so, and its
    deadline wins: otherwise the setup between the two is free time that the
    outer deadline is then blamed for.
    """
    now = time.monotonic()
    ends_at = began + float(max_seconds)
    if deadline_at > 0.0:
        ends_at = min(ends_at, float(deadline_at))
    return max(1.0, ends_at - now)


def _within_the_run(think: Any, ends_at: float, a_move_takes: float = 0.0) -> Any:
    """Her thinking, bounded by the run and by the world she is thinking in.

    A cycle checks the clock at its top and then goes away to think. When the
    thought outlasts the run, the deadline is only noticed after it returns,
    and by then the caller outside — which has room to report and nothing
    more — has already cancelled everything. LIVE 2026-08-26: twenty-nine
    narrated moves, a 64 built into the corner, and "Operation took too long.
    Completed 0/0 steps."

    And by what the world will wait for. Words are for the moments acting and
    looking have stopped carrying her, which is exactly when she cannot afford
    to stop: a move that asked for them cost twenty-six seconds on a board
    answering in a fifth of one (live, 2026-09-18). She gets the time ten of
    her own moves take, and carries on without them after that.
    """
    if think is None or ends_at <= 0.0:
        return think

    async def bounded(objective: str, evidence: Any) -> Any:
        from core.agency.her_reasoning import answering_by

        left = ends_at - time.monotonic()
        if left <= 1.0:
            raise TimeoutError("the run is out of time to think")
        if a_move_takes > 0.0:
            left = min(left, max(2.0, 10.0 * a_move_takes))
        # And her voice is told when, so a question it cannot answer in that
        # time is not put to it only to be cancelled.
        with answering_by(time.monotonic() + left):
            return await asyncio.wait_for(think(objective, evidence), timeout=left)

    return bounded


def _say_what_kind_of_problem(
    knows: Any, acts: Any, state: Any, toward: str, said_already: dict[str, bool]
) -> None:
    """Name the shape of what she is in, once she has worked out enough to name it.

    Keep the computational classification in diagnostics. It describes what
    her solver can measure at this point, independently of the world's name.
    """
    # Imported here rather than at module level: the module these
    # came from imports this one. A call-time import also still
    # sees a test's patch of the original.

    if said_already.get("shape"):
        return
    try:
        from core.agency.what_kind_of_problem import recognise  # noqa: PLC0415

        suits = recognise(
            acts=[getattr(option, "name", str(option)) for option in acts or ()],
            knows_how_it_moves=getattr(knows, "rules", knows),
            state=state,
            toward=toward,
        )
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info", action="acted without naming the problem"
        )
        return
    if not suits.shape.transition_known:
        return
    said_already["shape"] = True
    logger.info("problem shape recognised: %s", suits.shape.named())


#: How many screenfuls down she will look for the thing before deciding the
#: page does not have one. A page is taller than a screen and what she came
#: for is usually below the writing about it — six is enough to clear a
#: heading, a paragraph and an advertising rail without walking a long article
#: end to end.
SCREENFULS_TO_LOOK = 6


#: The least a reading has to hold before it counts as a thing laid out rather
#: than as prose that happens to have numbers in it.
ENOUGH_TO_BE_A_THING = 4


def _is_a_thing_laid_out(reading: Any) -> bool:
    """Whether this reading holds something arranged in rows and columns.

    Places seen in the picture are the arrangement whether or not anything is
    in them. Counting occupants is for places inferred from text, where prose
    with a few numbers in it would otherwise pass: on a fresh board of two
    tiles she scrolled six screenfuls looking for the board she was reading
    (offline, drawn as pixels, 2026-09-17).
    """
    rows = int(getattr(reading, "rows", 0) or 0)
    columns = int(getattr(reading, "columns", 0) or 0)
    occupied = getattr(reading, "occupied", None)
    if rows < 2 or columns < 2 or not callable(occupied):
        return False
    if getattr(reading, "places_seen", False) is True:
        return True
    return occupied() >= ENOUGH_TO_BE_A_THING


async def _bring_it_into_view(look: Any, read: Any, cannot_see: dict[str, str] | None = None) -> int:
    """Scroll down until what she came for is on screen, or the page runs out.

    A page is taller than a screen. She opened a real sliding puzzle, read the
    heading and the advertising above it, found no part of what she could see
    that answered to her, and reported truthfully that nothing on screen
    offered a move — with the board eleven screenfuls further down. LIVE
    2026-08-27, and the run ended having made none.

    Scrolling commits to nothing. It moves a view and is undone by moving
    back, which is the same line drawn around every other input she is allowed
    to try without knowing what it will do.

    Returns how far down she had to go, so a caller can say so. ``cannot_see``
    is filled in when the screen could not be read at all, which is a
    different fact from finding nothing on it.
    """
    from core.skills.screen_pursuit_on_a_page import on_her_page

    if on_her_page() is not None:
        # The page said where it draws, and that is what is read; nothing to scroll to.
        return 0
    cannot_see = {} if cannot_see is None else cannot_see
    from core.capabilities.host_automation import get_host_automation

    try:
        hands = get_host_automation()
    except (ImportError, AttributeError, RuntimeError) as exc:
        record_degradation("screen_pursuit", exc, action="scroll to find the thing")
        return 0
    for down in range(SCREENFULS_TO_LOOK):
        seen = await look()
        if not seen.get("ok"):
            why = str(seen.get("error") or "no reason given")
            logger.info(
                "looking for what she came for, %d down: nothing could be read (%s)", down, why
            )
            cannot_see["reason"] = why
            return down
        here = read(seen)
        if _is_a_thing_laid_out(here):
            logger.info(
                "what she came for is %d screenful(s) down: %dx%d with %d thing(s) in it",
                down,
                here.rows,
                here.columns,
                here.occupied(),
            )
            return down
        # Say what WAS there. A run that ends "nothing offered a move" names
        # the symptom and hides whether she read a page with no grid on it, a
        # grid too small to count, or nothing at all.
        logger.info(
            "%d down: read %d region(s), %dx%d with %d thing(s) — not a thing laid out yet",
            down,
            len(seen.get("layout") or ()),
            here.rows,
            here.columns,
            here.occupied(),
        )
        try:
            moved = await hands.scroll(dy=-_a_screenful(hands), pixels=True)
        except (RuntimeError, OSError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("screen_pursuit", exc, action="scroll to find the thing")
            return down
        # A scroll that did not happen will not have moved the page, so the
        # next read is the same read and the wait before it buys nothing. The
        # receipt was discarded, so a refused scroll cost the full six
        # screenfuls and six settles — measured at 2.1 seconds a cycle with
        # nothing to show for it.
        if getattr(moved, "success", True) is False:
            logger.info(
                "the page did not scroll (%s); reading what is here instead",
                getattr(moved, "error", "") or "no reason given",
            )
            return down
        await asyncio.sleep(SETTLE_AFTER_SCROLL_S)
    return SCREENFULS_TO_LOOK


#: What one scroll goes if the screen cannot be measured. Small enough that
#: nothing is stepped over on any display anyone still uses.
A_SCREENFUL_AT_LEAST = 400


#: The share of a screen one scroll moves. Not the whole of it, so a thing
#: sitting across the fold is never skipped between two readings.
MOST_OF_A_SCREEN = 0.8


#: Long enough for a page to finish moving before it is read again.
SETTLE_AFTER_SCROLL_S = 0.35


def _a_screenful(hands: Any) -> int:
    """How far one scroll should go, in pixels, from the screen she is actually looking at. It was scrolled as that
    many lines of a wheel, ten pixels each on this Mac (6 December 2026): ten screens a step.

    A number picked in advance is wrong on every display but one. Most of a
    screen rather than all of it, so something sitting across the fold is not
    skipped between two readings.
    """
    measure = getattr(hands, "_main_screen_visible_frame", None)
    if not callable(measure):
        return A_SCREENFUL_AT_LEAST
    try:
        height = int(measure()[3])
    except (RuntimeError, OSError, ImportError, TypeError, ValueError, IndexError):
        return A_SCREENFUL_AT_LEAST
    return max(A_SCREENFUL_AT_LEAST, int(height * MOST_OF_A_SCREEN))


def _worth_holding(found: Any, whole: Any, seen: dict[Any, int] | None = None) -> Any:
    """The block worth carrying to the next glance.

    A reading taken before the page settles has no lattice in it — nothing
    drawn yet, or a panel over the top — and what comes back is the whole
    reading rather than a block of it. Held as though it were a block, it
    forces every later reading back to the whole page, and she never finds the
    thing at all. LIVE 2026-08-29: "reading 13x8" for an entire run on a
    four-by-four board, every comparison after the first discarded as
    unreadable, and no rule ever formed.

    And the shape she carries is the one she has SETTLED on, not the one she
    saw a moment ago. Anchoring on the last glance means one bad glance drops
    the anchor and she begins again: live 2026-08-31 the readings went 3x4,
    then unreadable, then 3x4, and one move in three could be compared with
    another. A thing does not change shape, so the shape she has read most
    often is the better guess about it than the shape she read last — and a
    single misreading no longer costs her the thing.
    """
    if found is None or whole is None:
        return None
    inside = found.rows * found.columns < whole.rows * whole.columns
    if not inside:
        return None
    # `is not None`, because an empty tally is falsy and the first shape would
    # never be recorded — so it stayed empty, and nothing was ever settled.
    if seen is not None:
        seen[(found.rows, found.columns)] = seen.get((found.rows, found.columns), 0) + 1
        settled = max(seen, key=lambda shape: (seen[shape], shape[0] * shape[1]))
        if seen[settled] > 1 and (found.rows, found.columns) != settled:
            # This glance disagrees with what it has usually been. Keep the
            # shape rather than the glance; a short reading is placed inside a
            # known shape, where a differently-shaped one cannot be compared
            # at all.
            return _AS_IT_USUALLY_IS.get(settled) or found
        _AS_IT_USUALLY_IS[settled] = found
    return found


#: The last reading of each shape she has settled on, so a glance that
#: disagrees can be placed in one rather than replace it.
_AS_IT_USUALLY_IS: dict[Any, Any] = {}


def _the_rest_of_the_run(
    first: str,
    from_here: Any,
    expect: Callable[[Any, str], Any],
    names: Sequence[str],
    choose: Callable[[Any, Sequence[str]], str],
    how_many: int,
) -> tuple[list[str], Any]:
    """The acts after this one, chosen on the board she expects rather than seen.

    Where the model is trusted this is the whole saving. Reading the screen
    costs about half a second and the thing answers about a second later, so
    a move that is read, decided and confirmed costs over two — and a game of
    five hundred moves is nineteen minutes of watching, none of which is
    thinking. A person who knows how a board moves presses several keys and
    then looks.

    Hands back the acts and the board she expects to find at the end of them,
    which is what makes the run checkable: if it is not there, the run broke,
    and she says so rather than carrying on from a board she imagined.
    """
    rest: list[str] = []
    where = expect(from_here, first)
    for _again in range(max(0, how_many - 1)):
        if where is None:
            break
        got = choose(where, names)
        if not got:
            break
        after = expect(where, got)
        if after is None or after == where:
            break
        rest.append(got)
        where = after
    return rest, where


def _the_same_thing_without(reading: Any, cell: Any) -> Any:
    """The same arrangement with one thing taken out of it.

    Used to ask what a thing rests on: take a part away and see whether what
    she is holding survives without it.
    """
    from core.perception.what_is_there import Arrangement  # noqa: PLC0415

    return Arrangement(
        rows=reading.rows,
        columns=reading.columns,
        cells=tuple(one for one in reading.cells if one is not cell),
        down_at=getattr(reading, "down_at", ()),
        across_at=getattr(reading, "across_at", ()),
    )


def _expects(knows: Any) -> Callable[[Any, str], Any] | None:
    """Her rule for what an act would do, when she has one she trusts."""
    rules = getattr(knows, "rules", None)
    expect = getattr(rules, "expect", None)
    sure = getattr(rules, "confidence", None)
    if not callable(expect) or not callable(sure):
        return None
    try:
        trusted = float(sure() or 0.0)
    except (TypeError, ValueError):
        # not a failure: a confidence that is not a number is not one.
        return None
    return expect if trusted > 0.0 else None


def _how_much_the_tally_moved(
    moving: Any, before: Any, after: Any
) -> float | None:
    """How far the score she found on the screen went, across one act.

    None when she has not found one, which is not a failure — plenty of things
    keep no score, and she has other ways of telling whether a stretch went
    well. Where there IS one it is the honest measure, because it was put
    there to be exactly that and she did not have to be told.
    """
    from core.perception.where_it_responds import places_and_text

    tally = moving.what_measures_doing_well()
    if not tally or not isinstance(before, dict) or not isinstance(after, dict):
        return None
    was, now = places_and_text(before), places_and_text(after)

    def number(seen: dict[tuple[int, int], str], at: tuple[int, int]) -> float:
        try:
            return float(str(seen.get(at, "")).replace(",", "").strip() or 0.0)
        except (TypeError, ValueError):
            # not a failure: a place showing words is not showing a number.
            return 0.0

    return sum(max(0.0, number(now, at) - number(was, at)) for at in tally)


def _by_how_much_room(
    went: Sequence[tuple[Any, bool]],
    names: Sequence[str],
    expect: Callable[[Any, str], Any],
) -> list[tuple[Any, bool]]:
    """The same situations, judged by how much room each left her.

    Whether a move went well is the caller's to say, and sometimes what it
    says does not vary. Playing 2048 for three hundred moves, "the largest
    thing did not get smaller" was true of very nearly every move she made, so
    no property could tell the good states from the bad, so she committed to
    nothing and ruled nothing out for the whole game. A measure that is always
    true is not a measure.

    What she always has instead is how much of her own future she can still
    reach from here, which is what Klyubin and Polani's empowerment is for —
    the thing to want when nobody has said what to want. It varies by
    construction, because the split is at the middle of what she has actually
    seen rather than at a number chosen for it.
    """
    if not went or not names:
        return []

    def step(one: Any, act: str) -> Any:
        return _somewhere_else(one, act, expect)

    # As far ahead as it takes for the measure to say something.
    #
    # One move ahead, nearly every 2048 board reaches four different places,
    # so the measure was as flat as the one it was replacing. How crowded a
    # thing is shows up in where she can get to, not in what she can press,
    # and how far ahead that takes is a property of the thing rather than a
    # number to pick: deepen while every situation still looks alike, and stop
    # the moment they do not. Bounded by how many acts there are, because
    # past that the tree is wider than the differences it could show.
    room: list[int] = []
    for ahead in range(1, max(2, len(names)) + 1):
        room = [
            what_is_still_open(
                place, acts=names, step=step, named=repr, ahead=ahead
            ).hers
            for place, _ in went
        ]
        if len(set(room)) > 1:
            break
    if len(set(room)) < 2:
        return list(went)
    # The better half, by rank rather than by a level. A median split cannot
    # come out all one way, which is the failure it is here to avoid.
    ranked = sorted(range(len(room)), key=lambda one: room[one])
    better = set(ranked[len(ranked) // 2 :])
    return [
        (place, at in better) for at, (place, _) in enumerate(went)
    ]


def _somewhere_else(place: Any, act: str, expect: Callable[[Any, str], Any]) -> Any:
    """Where an act leaves things, or nothing when it leaves them as they were."""
    try:
        went_to = expect(place, act)
    # not a failure: the docstring above says it: nothing when the act leaves things
    # as they were.
    except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
        return None
    if went_to is None or went_to == place:
        # not a failure: a move that changes nothing is not a move she has.
        return None
    return went_to


def _in_the_same_grid(lattice: Any, before: Any, after: Any) -> bool:
    """Whether both readings were laid into the grid she is holding.

    Before she has one, a reading works out its own — and a reading of a game
    that has not started yet puts the score, the best score, the title and the
    instructions in it, because at that moment they are the only things there
    to make a grid out of. Teaching the rule from those is teaching it that
    pressing down moves the New Game button.

    LIVE 2026-08-31, a hundred and fifty moves of the real game: every reading
    after the third was four by four and the rule still only matched three in
    four, because the first three were seven columns of furniture and every
    comparison that touched one of them failed. A rule learned across two
    different grids is not a rule about either.
    """
    if lattice is None or not getattr(lattice, "held", False):
        return False
    theirs = getattr(lattice, "down_at", ()), getattr(lattice, "across_at", ())
    return all(
        (getattr(one, "down_at", ()), getattr(one, "across_at", ())) == theirs
        for one in (before, after)
        if one is not None
    )


def _both_of_the_thing(app: str, before: Any, after: Any) -> bool:
    """Whether both readings really are of the thing she is working in.

    A reading that could not find the window is a reading of the WHOLE
    DESKTOP, and it comes back looking like any other reading — same shape,
    same fields, text and positions and all. Handed to the part of her that
    works out where the thing's places are, it says the places are wherever
    the dock and the menu bar and somebody's terminal happen to be.

    LIVE 2026-08-31, playing the real game: focus slipped partway through a
    hundred and thirteen moves, thirty-four readings were of the desktop, and
    what she had worked out to be a four by four board became six by eighteen.
    The rule she had already learned stopped matching, and nothing anywhere
    said anything had gone wrong, because every one of those readings was a
    perfectly good reading of something else.

    Losing the window for a moment is ordinary and recoverable. Learning from
    what was underneath it is not.
    """
    if not app:
        return True
    return all(
        str((one or {}).get("scoped_to") or "") == app and _was_of_that_window(one, app)
        for one in (before, after)
        if isinstance(one, dict)
    )


def _was_of_that_window(reading: Any, app: str) -> bool:
    """Whether the picture was taken while that application was in front.

    The rectangle was hers; the pixels in it belong to whatever was drawn
    there. A reading taken while something else was in front is a reading of
    that something else, wearing her window's coordinates.

    A reading from before this was recorded says nothing either way, and
    ``True`` is what "says nothing" has always meant here.
    """
    owner = str((reading or {}).get("owner") or "")
    if owner and (reading or {}).get("window_number"):
        # Taken by window number: the pixels are that window's own, whatever
        # was in front of it, so the question is only whose window it was.
        mine, theirs = app.strip().lower(), owner.strip().lower()
        return bool(mine) and (mine in theirs or theirs in mine)
    if not (reading or {}).get("her_window_showing", True):
        # Her window is exactly where it was and none of it is on the screen
        # that was photographed.
        return False
    who = str((reading or {}).get("in_front_then") or "")
    if not who:
        return True
    mine, theirs = app.strip().lower(), who.strip().lower()
    return mine in theirs or theirs in mine


def _moves_that_leave_her_nothing(
    reading: Any,
    names: Sequence[str],
    expect: Callable[[Any, str], Any],
    world: Any = None,
) -> tuple[str, ...]:
    """Moves after which she would have nothing left to do.

    How much of its own future a thing can still reach through its own acts is
    what Klyubin and Polani called empowerment, and the usual use of it is
    keeping options open. The floor of it is not a preference: in a game that
    ends when nothing can move, a move that leaves her nothing is the losing
    move, whatever else can be said for it.

    Counted as distinct places she could bring about rather than as moves she
    could make, because several moves that all leave the world the same are one
    option and not several.

    Her move alone is the wrong thing to look at, and looking at it alone made
    this unable to fire at all. A board like 2048 fills up when the WORLD puts
    something down, not when she slides; a slide either merges and leaves a
    gap or changes nothing, so no move of hers has a full board on the other
    side of it and no move of hers ever looked fatal. What she has to survive
    is her move and then the world's, so the world's turn is taken here when
    she has worked out what it does.

    Only ruled out when she has nothing left WHATEVER the world does. Where
    some of what the world might do leaves her stuck and some does not, that is
    a risk and not a certainty, and refusing on a risk is how a thing talks
    itself out of every move it has.
    """
    if not names:
        return ()

    def step(place: Any, act: str) -> Any:
        return _somewhere_else(place, act, expect)

    def then_the_world(place: Any) -> tuple[Any, ...]:
        might = getattr(world, "might_do", None)
        if not callable(might):
            return (place,)
        try:
            ways = might(place)
        except (AttributeError, TypeError, ValueError):
            # not a failure: a world she cannot ask is a world she takes as
            # leaving things where they are.
            return (place,)
        return tuple(way for way, _share in ways) or (place,)

    dead: list[str] = []
    for act in names:
        after = step(reading, act)
        if after is None:
            continue
        if all(
            what_is_still_open(
                then, acts=list(names), step=step, named=repr
            ).hers
            == 0
            for then in then_the_world(after)
        ):
            dead.append(act)
    return tuple(dead)


def _within_a_move(
    wanted: Callable[[Any], bool],
    reading: Any,
    names: Sequence[str],
    expect: Callable[[Any, str], Any],
) -> bool:
    """Whether what she wants is true here, or one move from here."""
    try:
        if wanted(reading):
            return True
    # not a failure: a reading the rule cannot be applied to has no expectation to give.
    except (ArithmeticError, AttributeError, TypeError, ValueError):
        return False
    for act in names:
        try:
            went_to = expect(reading, act)
        except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
            continue
        if went_to is None:
            continue
        try:
            if wanted(went_to):
                return True
        except (ArithmeticError, AttributeError, TypeError, ValueError):
            continue
    return False


def _a_step_back(
    wanted: Any,
    went: Sequence[tuple[Any, bool]],
    reading: Any,
    names: Sequence[str],
    expect: Callable[[Any, str], Any],
) -> Any:
    """What would have to be true for the thing she wants to be one move away.

    Her own rule is what says whether something is near: a want is in reach of
    a situation when one of her moves from there makes it true. One move and
    not several, because the walking back supplies the depth — each thing it
    finds is a move from the next, so a chain of three is three moves deep
    without any of them being searched for together.
    """

    def in_reach(place: Any, want: Callable[[Any], bool]) -> bool:
        return _within_a_move(want, place, names, expect)

    way = a_way_to_get_there(
        wanted.holds,
        reading,
        somewhere_like=[place for place, _ in went],
        in_reach=in_reach,
        called=wanted.name,
    )
    first = way.want_first
    if first is None or first.name == wanted.name:
        return None
    logger.info("cannot hold that from here, so first: %s", first.name)
    return first


def _moves_she_will_not_make(
    she_keeps: dict[str, Any],
    went: Sequence[tuple[Any, bool]],
    reading: Any,
    names: Sequence[str],
    knows: Any,
    turn: int,
    world: Any = None,
) -> tuple[frozenset[str], str]:
    """The moves she has already ruled out, before any looking ahead.

    Two recordings of somebody playing well. Clearing 2048 in 989 moves, two
    of the four directions evict the corner and they pressed neither, all
    game. Beating a hard checkers engine three pieces down, every move that
    would have broken their back row was never a candidate. The difference was
    not that they searched further. Most of what a search considers, they were
    not considering at all.

    She needs something to hold before she can rule anything out, and it has to
    be earned: at least one move watched for each move she could make, because
    below that a property that separates the good from the bad has not been
    given the chance to fail. That floor comes from the size of the choice
    rather than from a number picked for it.

    Only moves the rules can actually predict are ruled out. Anything she
    cannot foresee the result of survives, which is why the way out and the
    ways of asking are never removed by this.
    """
    if reading is None or not names or len(went) < len(names):
        return frozenset(), ""
    rules = getattr(knows, "rules", None)
    expect = getattr(rules, "expect", None)
    if not callable(expect):
        return frozenset(), ""
    sure = getattr(rules, "confidence", None)
    if not callable(sure) or float(sure() or 0.0) <= 0.0:
        return frozenset(), ""
    if turn != she_keeps.get("at"):
        kept, why = what_to_hold_now(she_keeps.get("it"), went)
        if kept is None:
            kept, why = what_to_hold_now(
                she_keeps.get("it"), _by_how_much_room(went, list(names), expect)
            )
        she_keeps.update({"it": kept, "why": why, "at": turn})
    it = she_keeps.get("it")
    if it is None:
        return frozenset(), ""
    if not _within_a_move(it.holds, reading, list(names), expect):
        # It is not true here and no move makes it true, so it cannot be held
        # from where she is standing. Holding it anyway rules nothing out and
        # steers nothing; it is a want with no purchase on the next move.
        #
        # This is where somebody clearing 2048 stopped wanting the far thing.
        # Twenty moves from the tile they were playing for, no looking ahead
        # reaches it, and they did not try. They wanted two of the thing below
        # it instead, and every merge afterwards built the next merge's
        # precondition. So walk back from what she is holding to what would
        # put it within reach, and hold that.
        nearer = _a_step_back(it, went, reading, list(names), expect)
        if nearer is None:
            return frozenset(), ""
        she_keeps["it"] = it = nearer
    keeps, breaks = what_it_rules_out(it, reading, list(names), expect=expect)
    dead = _moves_that_leave_her_nothing(reading, list(names), expect, world)
    if dead and len(dead) < len(names):
        # A move after which she has no move is how a game like this is lost,
        # and no property she happens to be holding makes one worth making.
        # Ruled out on its own account, before the rest of the weighing.
        breaks = tuple(dict.fromkeys([*breaks, *dead]))
        keeps = tuple(one for one in keeps if one not in dead)
    if not keeps or not breaks:
        # Nothing to rule out, or everything — and refusing every move is not
        # holding something, it is being stuck.
        return frozenset(), ""
    return (
        frozenset(breaks),
        f"holding that {it.name}, so not {', '.join(sorted(breaks))}",
    )


def _the_biggest_thing_on_it(reading: Any, reporting: Sequence[tuple[int, int]] = ()) -> float:
    """The largest number among the things she is acting on.

    Without the places that only report. A score sitting inside the thing's
    own outline is larger than anything on the board almost at once, and it
    is not something she made.
    """
    leave_out = set(reporting or ())
    found = [
        float(cell.says.replace(",", ""))
        for cell in getattr(reading, "cells", ()) or ()
        if (cell.row, cell.column) not in leave_out
        and str(cell.says).replace(",", "").replace(".", "", 1).isdigit()
    ]
    return max(found, default=0.0)


def _a(said: str) -> str:
    from core.agency.saying_what_a_move_does import _a as article  # noqa: PLC0415

    return article(said)


def _she_got_further(made: float, furthest: float) -> str:
    """What to say when she has just built the biggest thing she has here.

    Said only when it passes what she brought in, so a second game says
    nothing until it is doing better than the first — which is what "furthest
    she has got" means and what somebody watching wants to hear.
    """
    if made <= furthest:
        return ""
    if furthest <= 0.0:
        return f"I have {_a(f'{made:g}')} on the board."
    said = _a(f"{made:g}")
    return f"{said[:1].upper()}{said[1:]} — the biggest I have made here. The best before was {furthest:g}."


def _what_there_is_to_aim_at(reading: Any) -> str:
    """What to prefer one situation over another by, when nobody said.

    A request can name a process without naming a finish — "play it and work
    out how it moves" — and then there is nothing to score a future against,
    so she acts and looks for as long as the budget lasts and never uses the
    model she is building. That is a waste of the thing she just worked out.

    What she can read off the world instead is whether it counts, and how far
    it could go. A laid-out thing that combines equal pairs cannot exceed one
    doubling per place it has: sixteen places cannot hold more than two to the
    sixteenth however well it is played. That ceiling is a fact about the thing
    in front of her rather than a number anybody picked, and it is far enough
    above where she is that being nearer to it stays worth something all the
    way through — which a nearer goal does not, because arriving at one makes
    every situation after it look equally good.

    Measured 2026-08-27, played the way the loop plays it — the goal put
    through the same gate, six games each, run to a dead board:

        said "the largest"          median 128, and not one look ahead
        read the ceiling off it     median 768, max 1024, 666 looks ahead

    The first is random. Not because the words are wrong but because nothing
    downstream can use them: worth_comparing refuses a goal it cannot measure,
    the search never runs, and every move is a coin toss on a board she can
    read perfectly well.

    Where the things in front of her are not numbers, nothing here invents a
    purpose: it says so, and she goes back to acting and looking.
    """
    numbers = getattr(reading, "numbers", None)
    places = getattr(reading, "places", None)
    if not callable(numbers) or not callable(places):
        return ""
    if not numbers():
        return ""
    room = int(places() or 0)
    if room <= 0:
        return ""
    return f"{2 ** room}"


def _left_her_better_off(
    before: Any, after: Any, toward: str, approach: str
) -> bool:
    """Whether the move improved the situation, by the measure she is using.

    The same measure that ranks futures ranks what actually happened, so what
    she gets good at is what her own judgement says was worth doing rather
    than a separate opinion about it.
    """
    try:
        from core.agency.how_good_is_this import how_good

        was = how_good(before, toward=toward, approach=approach)
        now = how_good(after, toward=toward, approach=approach)
    except (ImportError, AttributeError, TypeError, ValueError) as why:
        logger.debug("could not weigh whether that left her better off: %s", why)
        return False
    return now >= was


def _what_she_is_not_reading(rules: Any) -> str:
    """Whether her own record proves a quantity she cannot see.

    "How this moves is not worked out yet" is true of two different worlds and
    says nothing about which. In one, a rule is there and she has not found it,
    and more moves are the answer. In the other, the same board and the same
    key came out two ways, so no rule reading only the board can ever fit, and
    more moves are looking where the answer cannot be.

    Watching is perception's; reading what the watching proves is not, so the
    record leaves the model whole and the question is asked here.
    """
    from core.cognition.something_she_cannot_see import what_she_cannot_see

    try:
        record = rules.what_she_saw_happen()
    except (AttributeError, TypeError):
        return ""
    if len(record) < 2:
        return ""
    found = what_she_cannot_see(
        [((seen, did), then) for seen, did, then in record]
    )
    if not found.anything:
        return ""
    if found.she_can_compute_it:
        return (
            f" — and one thing she was not reading, which runs every "
            f"{found.every} moves, so she can"
        )
    return (
        f" — and one thing she was not reading, taking {found.how_many} values "
        "in no cycle, so the world puts something there she does not control"
    )


def _say_what_she_worked_out(knows: Any, said_already: dict[str, bool]) -> None:
    """Say it the once, when she first works out how a thing moves."""

    rules = getattr(knows, "rules", None)
    if rules is None or said_already.get("said"):
        return
    if getattr(rules, "rule", lambda: None)() is None:
        return
    said_already["said"] = True
    logger.info("she can see ahead now: %s", rules.says())
    _said_unless_playing(f"I can see what my moves do here now — {rules.says()}.")


def _said_unless_playing(line: str) -> None:
    """A line of her working on a world she is reasoning out, said; where she plays a game drawn on her own page, logged.

    Said over a game, it was a model's arithmetic read aloud in front of a
    watcher: LIVE 2026-10-07 "I know what kind of thing this is now: a small
    discrete world, 4 act(s), deterministic transition, no measurable
    objective." over a food fight; and "this attempt is over" over a game she
    went straight on playing.
    """
    from .screen_pursuit import _tell
    from .screen_pursuit_on_a_page import on_her_page

    if on_her_page() is None:
        _tell(line)
    else:
        logger.info("her working, kept from the chat while she plays: %s", line)


def am_i_there(wanted: str, reading: str, page: str, window: str) -> bool:
    """Whether this is the thing she was asked to act in.

    She was asked to find something and act in it, and nothing anywhere
    checked that she had: a reading is a reading, and anything with text laid
    out in rows reads as something she could push. LIVE 2026-08-26, another
    part of her closed the browser mid-run and she played twelve moves of 2048
    into a chat window, narrating every one of them.

    Identity where there is identity — an address, a title, the name of the
    window — and the reading itself where there is not. What is not accepted
    is silence: a name she was given and cannot find anywhere is a name she
    has not arrived at.
    """
    name = " ".join(str(wanted or "").split()).lower()
    if not name:
        return True
    said = [word for word in re.split(r"[^a-z0-9]+", name) if len(word) > 2]
    if not said:
        return True
    # Identity first, and the reading only when there is no identity.
    #
    # A screen reading is of the screen, not of her window, so anything else
    # visible counts as evidence that she has arrived. LIVE 2026-08-26: the
    # word she was looking for was in a terminal on the same display, the test
    # passed, and she played into that instead. What identifies a thing — an
    # address, a title, the name of the window — cannot be borrowed from
    # somebody else's window the way words on a screen can.
    known = " ".join((str(page or ""), str(window or ""))).lower().strip()
    if known:
        return any(word in known for word in said)
    return any(word in str(reading or "").lower() for word in said)


async def _take_the_run_its_bearings(
    anchor: dict[str, str],
    *,
    expect_page: str = "",
    open_page: str = "",
    target_app: str = "",
) -> None:
    """Work out which page and which window this run belongs to.

    Done before anything depends on the answer, because everything does: what
    is brought forward, what a keystroke is bound to, and whether she is in
    the thing she was asked to act in at all.

    A run that names an application is about that application, and one that
    names a page is about that page. A browser having something open is not a
    fact about the task: the test for "is this about a page" included whether
    any page was open anywhere, which is true whenever a browser is running.

    LIVE 2026-09-04, driving a desktop game: "this run belongs to '2048 Game'
    on 'https://x.com/home'". Every cycle then checked that somebody's
    timeline was still in front, and brought the browser forward over the
    window it was driving to put it back.
    """
    from .screen_pursuit import (
        _frontmost,
        current_page_identity,
    )

    # A run in a BROWSER is about a page whether or not the caller named one:
    # the page is the thing being acted in, and the browser is only the window
    # around it. Excluding it along with desktop applications left such a run
    # with no anchor at all, so drift could not be detected — which is the
    # thing this function exists to make possible.
    about_a_page = bool(open_page or expect_page or names_any(target_app, BROWSERS))
    page = await current_page_identity() if (about_a_page or not target_app) else {}
    if not anchor["page"] and about_a_page:
        anchor["page"] = str(
            expect_page or page.get("url") or page.get("title") or ""
        ).strip()
    if not anchor["app"]:
        # The application that holds the page, when this run is about a page
        # at all. A task about a desktop application would otherwise anchor
        # itself to a browser that happens to be open behind it.
        holder = str(page.get("app") or "") if about_a_page else ""
        anchor["app"] = (
            str(target_app or "").strip() or holder or await _frontmost() or ""
        ).strip()
    if anchor["app"]:
        logger.info(
            "this run belongs to %r on %r", anchor["app"], anchor["page"][:60]
        )
