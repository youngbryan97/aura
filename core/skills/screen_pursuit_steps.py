"""The steps one on-screen pursuit is assembled from.

Lifted whole out of `screen_pursuit`, which imports them straight back: every
caller and every patch that names them there still finds them. What they
take from that module is imported at CALL time, for the same reason.
"""
from __future__ import annotations

from typing import Any


def _pursue_on_screen_where_her_actions(
    knew: Any,
    knows: Any,
    skilled: Any,
    world: Any,
) -> tuple[Any, dict[str, Any]]:
    from core.perception.the_lattice_she_holds import TheLatticeSheHolds
    from core.perception.what_moves_within_itself import MovesWithinItself
    from core.perception.where_it_responds import Responsive

    from .screen_pursuit import (
        TRUST_CARRIED_OVER,
        TheOnesSheReachesFor,
    )
    #: Where her actions have been having their effects.
    responds: dict[str, Any] = {
        "state": Responsive.from_memory(knew.get("responds") or {}, TRUST_CARRIED_OVER),
        # Answering to her is not the same as being the thing. A score, a move
        # counter and a clock all answer to her, and in one frame they look
        # exactly like a board. What a board does that none of them do is show
        # her values that were already in it.
        "moving": MovesWithinItself.from_memory(
            knew.get("moves_within") or {}, TRUST_CARRIED_OVER
        ),
        # The grid itself, held between glances rather than worked out from
        # each one. Where a thing is tends to keep, so it is remembered.
        "lattice": TheLatticeSheHolds.from_memory(knew.get("lattice") or {}),
    }
    # And what she remembers about how the thing moves is dropped where it was
    # read through a grid of a different shape from the one she is holding.
    #
    # Dropping it DURING a run, when the grid corrects itself, was not enough.
    # The counts are written down at the end and read back at the start, so a
    # sitting that began with the wrong grid poisons every sitting after it,
    # and the correction never fires because by then the grid is already
    # right. LIVE 2026-09-02: three sittings running, the grid correct in the
    # last two, the rule stuck at two hundred and five right out of three
    # hundred and one, and not one move looked ahead on in any of them.
    #
    # Counts that cannot say what grid they were read through are dropped too.
    # Evidence that cannot say what it was gathered under cannot be known to
    # still apply, and this particular evidence decides whether she looks
    # ahead at all — a wrong one costs her every move of every sitting, and
    # relearning a right one costs about thirty moves of one.
    if knows.rules is not None and responds["lattice"].held:
        grid = (responds["lattice"].rows, responds["lattice"].columns)
        if knows.rules.read_through != grid:
            knows.rules.learned_through_a_different_reading()
            # And everything else that was read through the same grid. What
            # worked before is looked up by the SHAPE of the situation, and a
            # shape written down under a four by seven grid names nothing
            # under a four by four one. What the world does on its own is
            # learned by comparing two arrangements, so it is the same story:
            # one world file on this machine has it believing that "History"
            # and "Help" turn up on their own, which is the browser's menu bar
            # read as though it were the game.
            skilled.forget_what_was_read_differently()
            world.forget_what_was_read_differently()
    #: The few acts she reaches for, out of all the ones she could. A habit is
    #: worth carrying between sittings, so it is remembered too.
    reaches = TheOnesSheReachesFor.from_memory(
        knew.get("reaches") or {}, TRUST_CARRIED_OVER
    )
    return reaches, responds

async def _pursue_on_screen_part_2(
    already: dict[str, bool],
    anchor: dict[str, str],
    began: Any,
    first: Any,
    fresh: Any,
    intending: dict[str, str],
    restarts: dict[str, Any],
    settle: Any,
    target_app: str,
) -> Any:
    from .screen_pursuit import (
        START_OVER,
        _answer_own_confirmation,
        click_normalized,
    )

    if settle.reached and settle.chosen is not None and settle.chosen.name == START_OVER:
        label, rx, ry = fresh
        intending["value"] = START_OVER
        frame = list(first.get("bounds") or [])
        if await click_normalized(rx, ry, expect_app=target_app or anchor["app"], bounds=frame):
            # Look again before judging anything, and before
            # claiming anything.
            #
            # A reset takes a moment to land, and the reading
            # taken before it did is of the game she just
            # abandoned. A click that lands on nothing still
            # reports success — the click happened — so waiting
            # is not enough on its own. Measured live: "Began
            # again 1 time(s)" while the score sat unchanged at
            # 996 the whole time.
            _after, began = await _answer_own_confirmation(
                first, target_app, label
            )
            if began:
                restarts["count"] += 1
                restarts["because"] = (
                    settle.rationale or "the goal was already met by an old game"
                )
            else:
                already["value"] = True
        else:
            already["value"] = True
    else:
        already["value"] = True
    return began

def _pursue_on_screen_she_has_taken(goal: str, target_app: str) -> tuple[Any, Any, Any]:
    from core.agency import what_she_is_doing as doing
    from core.skills.fluid_executor import FluidExecutor

    from .screen_pursuit import (
        record_degradation,
    )
    # She has taken something on, and the rest of her should know it.
    doing.taking_on(goal, where=target_app or "")
    executor = FluidExecutor(verifier=None, gateway=None)
    # And it holds the foreground while it runs.
    #
    # A task somebody asked for is foreground for as long as it takes, not for
    # the length of the sentence that started it. Her background thinking
    # already stands aside for a foreground turn — it checks — and a turn ends
    # the moment the reply is composed, so everything she does AFTER that,
    # which is the whole of the task, ran as background beside her own
    # research loops.
    #
    # Live 2026-09-07, playing a game on this machine: thirty-two decisions
    # about what to do next, nine of them refused outright because the
    # inference lanes were exhausted — by her own reimplementation lab and
    # curriculum loop, running against the model she needed to choose a move.
    holding_the_foreground = None
    # And the display stays awake while she works on it.
    #
    # She types with keys addressed to a process and looks with a picture of
    # a window, so from the outside the machine looks untouched and locks
    # itself. LIVE 2026-09-17: the screen locked on move 226 of a game she
    # had been asked to play and was winning.
    try:
        from core.capabilities.keeping_the_screen_awake import (  # noqa: PLC0415
            keeping_it_awake,
        )

        awake = keeping_it_awake(f"she is working on {target_app or 'the screen'}")
        awake.__enter__()
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        awake = None
        record_degradation(
            "screen_pursuit", exc, severity="info",
            action="worked on a screen that may sleep under her",
        )
    try:
        from core.runtime.foreground_guard import begin_foreground_turn  # noqa: PLC0415

        holding_the_foreground = begin_foreground_turn(
            owner="screen_pursuit", source="desktop_task"
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info",
            action="pursued a task without holding the foreground",
        )
    return executor, holding_the_foreground, awake

def _pursue_on_screen_result(
    already: dict[str, bool],
    blocker_attempts: dict[str, Any],
    history: Any,
    moves: list[dict[str, Any]],
    pacing: dict[str, Any],
    receipt: Any,
    restarts: dict[str, Any],
    seen_through: dict[str, Any],
    success_when: str,
    drawn: dict[str, Any] | None = None,
) -> Any:
    from .screen_pursuit import (
        MAX_BLOCKER_ATTEMPTS,
    )

    result = receipt.to_dict()
    if blocker_attempts["count"] >= MAX_BLOCKER_ATTEMPTS and not receipt.completed:
        # Say what stopped it. "out_of_cycles" describes the budget running
        # out; this describes the reason, which is the part a caller can act
        # on — by dismissing it themselves, or by deciding the dialog is the
        # task.
        result["outcome"] = "blocked_by_overlay"
        result["blocked_by"] = blocker_attempts["last"]
    result["moves"] = moves
    if already["value"]:
        # Said plainly rather than claimed. The person asked her to do
        # something and the condition was true before she started, so what
        # they get is that fact and not a receipt for work nobody did.
        result["already_true_at_the_start"] = success_when
        result["outcome"] = "already_true"
        result["completed"] = False
    result["restarts"] = restarts["count"]
    if pacing["choice"] or pacing["waits"]:
        result["pacing"] = {
            "chose": pacing["choice"],
            "because": pacing["because"],
            "waited": pacing["waits"],
        }
    if restarts["because"]:
        result["restarted_because"] = restarts["because"]
    if seen_through["value"]:
        result["played_out_because"] = seen_through["because"]
    result["attempts"] = [
        {"option": a.option, "expected": a.expected, "held": a.verdict.held, "why": a.verdict.why()}
        for a in history
    ]
    # A game handed to its own player: what came of it, as that player saw it.
    # LIVE 20 November 2026 a game of ten moves a side, lost on time, was
    # reported as "Reached it after 2 move(s)", and her reply made up the rest.
    played = (drawn or {}).get("board_of_pieces")
    if played:
        from .screen_pursuit_board_of_pieces import GAME_OVER

        result["handed_over"] = {key: played[key] for key in (
            "ended", "moves", "theirs", "closed", "resume_target", "moves_before_resume", "the_moves",
            "first_was_hers", "acts", "settings_set",
        ) if key in played}
        if played.get("ended") not in GAME_OVER:
            result["completed"] = False
            result["outcome"] = "stopped"
            result["stopped_because"] = f"the game stopped before its end: {played.get('ended')}"
    # The last thing the thing said, so whoever handed it over can tell a game
    # that ended from one that is waiting for her.
    if drawn and ('last_observation' in drawn or drawn.get('last_seen')):
        result['last_seen'] = str(drawn.get('last_seen') or '')
        for key in ('last_observation', 'last_read_words'):
            if key in drawn:
                result[key] = dict(drawn[key])
    return result

def _pursue_on_screen_part_5(
    began_at: dict[str, Any],
    cannot_explain: Any,
    endings: list[tuple[list[str], str]],
    narrate: bool,
    pending: dict[str, Any],
    plan: dict[str, Any],
    result: Any,
    trying: dict[str, Any],
) -> None:
    from .screen_pursuit import (
        WORTH_TRYING_AT,
        logger,
        which_way_to_win,
    )

    if pending.get("her_reading_refused") and not result.get("completed"):
        # What ended it was her own reading refusing what she saw, and not the screen. Told only "nothing on screen
        # offered a move", her reply said "En Croissant isn't presenting an interactive board on the screen right now"
        # with the board in front of her (LIVE 5 December 2026, 01:50 local): her record of its pieces was broken.
        result["her_reading_refused"] = pending["her_reading_refused"]
    if plan["changes"]:
        result["changed_approach"] = plan["changes"]
    if plan["held"] is not None:
        result["approach"] = plan["held"].approach
    # A property nobody wrote, if what she could not explain calls for one.
    #
    # At the end, because the outcome of a situation is what came after it and
    # that is only known once the run is over. Put on TRIAL rather than
    # adopted: she cannot replay a life to A/B a change to her own judgement,
    # so the trial happens in the next one and the property keeps its place
    # only if things actually go better with it.
    if not trying["name"]:
        from core.agency.how_good_is_this import on_trial, what_it_was_like_before

        ended_at = pending["arranged"]
        finished_on = sum(ended_at.numbers() or (0.0,)) if ended_at is not None else 0.0
        # The rate this run moved at, which is what the trial will produce.
        # A baseline measured as a total and a trial measured as a rate
        # compares nothing.
        how_it_went = (
            (finished_on - float(began_at["worth"])) / max(1, began_at["seen"])
            if began_at["worth"] is not None
            else 0.0
        )
        for measure, held_back, _pairs in cannot_explain.worth_trying(most=1):
            name = on_trial(measure, WORTH_TRYING_AT)
            if name:
                what_it_was_like_before(name, how_it_went)
                trying["name"] = name
                if narrate:
                    from .screen_pursuit_bearings import _said_unless_playing

                    _said_unless_playing(
                        f"There is something my measure could not account for. "
                        f"I am going to try judging by {name!r} and see whether "
                        f"it does better."
                    )
                logger.info(
                    "put %r on trial — it accounted for %.0f%% of what she could not",
                    name, held_back * 100.0,
                )
            break

    # Which way of finishing she has a route to.
    #
    # Somebody beating a hard checkers engine chose a way of winning that
    # gives pieces away, and said outright it was not the best strategy — it
    # was the one they could reach against that opponent. Most things that
    # play a game never make that decision: they score a position and take the
    # best number, which quietly fixes the ending as whichever the score was
    # built around.
    if len(endings) > 1:
        ways = {
            one: (lambda finish, want=one: finish == want)
            for one in {ended for _shapes, ended in endings if ended}
        }
        if len(ways) > 1:
            for way in which_way_to_win(ways, endings)[:1]:
                logger.info("the ending she has a route to: %s", way.describe())

def _pursue_on_screen_part_6(
    cannot_see: dict[str, str],
    moves: list[dict[str, Any]],
    no_move: dict[str, str],
    not_there: dict[str, str],
    receipt: Any,
    result: Any,
    success_when: str,
    undecided: dict[str, str],
) -> None:
    from .screen_pursuit import (
        logger,
    )

    if cannot_see["reason"] and not receipt.completed and not moves:
        # Named apart from every other ending. She was never able to look, so
        # nothing about the screen's contents is being reported and no amount
        # of acting differently would have helped.
        result["outcome"] = "cannot_see"
        result["cannot_see"] = cannot_see["reason"]
    if not_there["reason"] and not receipt.completed:
        # Named apart from every other way a run can end. "Nothing offered a
        # move" would say the screen had nothing on it; this says she was
        # never in the thing she was asked to act in, which is a different
        # failure with a different fix.
        result["outcome"] = "could_not_get_there"
        result["could_not_get_there"] = not_there["reason"]
    if no_move["because"] and not receipt.completed:
        # Whatever else the run managed. A stall after four moves has a cause
        # as much as a stall after none, and gating this on "no moves at all"
        # meant the one run that mattered stayed silent.
        result["why_no_move"] = no_move["because"]
        logger.info(
            "the last cycle made no move: %s (after %d move(s))",
            no_move["because"],
            len(moves),
        )
    if undecided["reason"] and not receipt.completed:
        # Name the judgement, not the budget. "no_move_available" would say
        # the screen offered nothing; this says she could not decide, and why.
        result["outcome"] = "cannot_decide"
        result["cannot_decide"] = undecided["reason"]
    result["success_when"] = success_when

def _pursue_on_screen_part_7(
    anchor: dict[str, str],
    expect_page: str,
    lost_page: dict[str, Any],
    moves: list[dict[str, Any]],
    needs_person: dict[str, Any],
    receipt: Any,
    result: Any,
    target_app: str,
) -> None:
    from .screen_pursuit import (
        logger,
    )

    result["target_app"] = target_app
    result["expect_page"] = expect_page
    result["anchored_to"] = anchor["page"]
    if needs_person["reason"] and not receipt.completed:
        # Name the question rather than the symptom. "no_move_available"
        # describes a loop with nothing to do; this says a person is being
        # waited on, and quotes what they are being asked.
        result["outcome"] = "needs_person"
        result["needs_person"] = needs_person["reason"]
    if lost_page["value"] and not receipt.completed:
        # Name it. "no_move_available" would describe the symptom of reading a
        # page that is not the task's, and hide that the browser had moved.
        result["outcome"] = "navigated_away"
    # How it ended, said once, whatever ended it.
    #
    # A run that stopped left nothing behind saying so. Live 2026-09-07,
    # driving a real game: nineteen moves, a rule worked out, and then the
    # log went quiet — no outcome, no reason, no count. Whether she had
    # finished, run out of budget, lost the window or hit a wall was not
    # recoverable from anything she wrote down, and every question about the
    # run had to start by guessing which of those it was.
    logger.info(
        "the run is over: %s after %d move(s)%s%s",
        result.get("outcome") or ("done" if result.get("completed") else "stopped"),
        len(moves),
        f", {result['restarts']} restart(s)" if result.get("restarts") else "",
        f" — {result['error']}" if result.get("error") else "",
    )


def _start_the_narrator(
    *,
    narrate: Any,
    speaker: Any,
) -> Any:
    """Start narrating the pursuit's moves where narration was asked for.

    Moved out of ``pursue_on_screen`` by tools/extract_seam.py, which
    checks the body against the original token for token before
    writing. It reads 1 name(s) from the turn and hands back
    1.
    """
    from .screen_pursuit import (
        _say_line,
        record_degradation,
    )

    if narrate:
        try:
            from core.agency.narrator import Narrator

            speaker = Narrator(say=_say_line, about="screen_pursuit.next_move")
            speaker.start()
        except (ImportError, RuntimeError, AttributeError, TypeError) as exc:
            record_degradation(
                "screen_pursuit",
                exc,
                severity="info",
                action="pursued the goal without narrating it",
            )
            speaker = None
    return speaker


async def _wait_for_a_screen_or_stop(
    *,
    awake_from_here: Any,
    ends_at: Any,
    target_app: Any,
) -> Any:
    """Wait for a screen to look at, or end the pursuit saying why she cannot look.

    Moved out of ``pursue_on_screen`` by tools/extract_seam.py, which checks
    the body against the original token for token before writing. The
    block returns early, so it sits in a nested function and _SEAM_FELL_THROUGH
    means it finished instead. It reads 3 name(s) and hands back
    0.
    """
    from .screen_pursuit import (
        _SEAM_FELL_THROUGH,
        _WHY_SHE_CANNOT_LOOK,
        PASSES_ON_ITS_OWN,
        SOMETHING_ELSE_IS_IN_FRONT,
        _what_being_refused_a_look_means,
        wait_for_a_screen_to_look_at,
    )

    async def _block() -> Any:
        if not await wait_for_a_screen_to_look_at(ends_at, app=target_app):
            if awake_from_here is not None:
                awake_from_here.__exit__(None, None, None)
            why = _WHY_SHE_CANNOT_LOOK["value"]
            return {
                "ok": False,
                # Which of them it was, because they do not have the same remedy
                # and the person is the one who can apply it.
                "outcome": (
                    "something_else_is_in_front"
                    if why in SOMETHING_ELSE_IS_IN_FRONT
                    else "not_allowed_to_look"
                    if why and why not in PASSES_ON_ITS_OWN
                    else "no_screen_to_look_at"
                ),
                "refused_because": why,
                "error": _what_being_refused_a_look_means(why),
                "moves": [],
            }
        return _SEAM_FELL_THROUGH

    _seam_early_response = await _block()
    return _seam_early_response


def _keep_the_screen_awake(
    *,
    awake_from_here: Any,
    target_app: Any,
) -> Any:
    """Hold the screen awake for the length of the pursuit, where that can be done.

    Moved out of ``pursue_on_screen`` by tools/extract_seam.py, which
    checks the body against the original token for token before
    writing. It reads 1 name(s) from the turn and hands back
    1.
    """
    from .screen_pursuit import (
        record_degradation,
    )

    try:
        from core.capabilities.keeping_the_screen_awake import (  # noqa: PLC0415
            keeping_it_awake,
        )

        awake_from_here = keeping_it_awake(f"she is getting to {target_app or 'the screen'}")
        awake_from_here.__enter__()
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "screen_pursuit", exc, severity="info",
            action="waited for a screen that may sleep under her",
        )
    return awake_from_here


def _remember_how_worlds_like_it_move(
    *,
    can_do: Any,
    knows: Any,
    like_it: Any,
    lines: Any,
    skilled: Any,
    world: Any,
) -> None:
    """Keep what she learned about this kind of world for the next world like it.

    Moved out of ``pursue_on_screen`` by tools/extract_seam.py, which
    checks the body against the original token for token before
    writing. It reads 6 name(s) from the turn and hands back
    0.
    """
    from .screen_pursuit import (
        CARRIES_TO_A_WORLD_LIKE_IT,
        logger,
        remember,
    )

    if like_it["kind"] and knows.rules is not None and knows.rules.rule() is not None:
        kept = remember(
            like_it["kind"],
            {
                part: value
                for part, value in {
                    "moves": knows.rules.as_memory(),
                    "acts": can_do.as_memory(),
                    "skill": skilled.as_memory(),
                    "world": world.as_memory(),
                    "lines": lines.as_memory(),
                }.items()
                if part in CARRIES_TO_A_WORLD_LIKE_IT
            },
        )
        if kept:
            logger.info("what worlds like %r move like, kept", like_it["kind"])


def _how_this_world_answers_her(knew: Any) -> tuple[Any, Any, Any]:
    """What she carried about how this world answers her acts, discounted like the rest.

    Which of her acts has gone well against which kind of situation: what works
    HERE dies with the place, and what works generally averages over places
    with nothing in common. Whether this world is the same every time:
    memorising a shuffled world fills her with facts that will not recur, and
    playing a fixed one by policy throws away what would have made it easy.
    And whether it has learned what she keeps doing, so that her best act is
    worth less for being her habit (core/cognition/what_wears_out.py).
    """
    from core.cognition.does_this_world_repeat import DoesItRepeat
    from core.cognition.what_wears_out import WhatWearsOut
    from core.cognition.what_works_against_what import WhatBeatsWhat

    from .screen_pursuit import TRUST_CARRIED_OVER

    return (
        WhatBeatsWhat.from_memory(knew.get("beats") or {}),
        DoesItRepeat.from_memory(knew.get("repeats") or {}),
        WhatWearsOut.from_memory(knew.get("wears") or {}, TRUST_CARRIED_OVER),
    )


def _the_endings_kept(endings: Any, marks: Any, doing: Any, restarts: Any) -> list[dict[str, Any]]:
    """The last several runs, and how each finished.

    Enough to tell which ending she has a route to, and bounded so the record
    does not grow for ever.
    """
    return [
        {"shapes": list(shapes)[-12:], "ended": ended}
        for shapes, ended in [
            *endings,
            (
                [str(one) for one, _ in marks.trail][-12:],
                str(doing.outcome() if hasattr(doing, "outcome") else "")
                or ("finished" if restarts["count"] else "stopped"),
            ),
        ][-8:]
    ]

