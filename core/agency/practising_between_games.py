"""Practice between games: a turn of practice at a board she keeps a record of, as one of the things she could do.

A player gets better between games as much as in them. Her rehearsal of a board game runs while the other side thinks,
and a game gives it a round or two; what she learns of how the pieces stand together needs tens of thousands of
positions her longer look has searched, which at that rate is dozens of games. So when she is idle (no one has spoken
to her for a while, nothing of hers is at a board, the machine has room and runs off the mains), she plays a round of
a board in her model of it, and keeps what the round earns with what she learned there. Each round is the same
rehearsal a game runs (core/agency/what_a_kind_is_worth.py): a group is kept only where it wins its match.

Whether she practises, and where, is hers to choose among everything else she could do (core/agency/her_own_time.py):
a turn of practice at each board she keeps is offered as an act, and what came of it is how much it changed what she
will do. Until 15 December 2026 a pulse began a round once a minute whenever she was idle, at the board whose record
was written last; practice writes that record, so the first board she practised at was the only one she ever would,
and some kind of round ran for as long as she was idle, whether or not any still changed anything. A practice game
against the world's other player is played only once her play has changed by a turn of a game or more since her last
(core/cognition/where_practice_pays.py): before that it plays the same player as the last, and LIVE 14 to 15 December
2026 it took the machine for a game after every round of rehearsal.

A stretch of practice somebody asks for is not hers to choose (core/skills/practising_at_a_board.py). Bryan, 15
December 2026: "if we ask aura to practice for whatever duration, she should be able to do it". Until it ends her turn
of practice at that board is owed, and her own time takes what is owed before anything she would choose; after it ends
practice is her choice again, as it was before.

Nothing here knows a game: a board is any record she keeps of one.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.runtime.lockdep import checked_lock
from core.runtime.wall_clock import monotonic_time

if TYPE_CHECKING:
    from core.agency.lessons_in_processes_of_their_own import LessonsApart

logger = logging.getLogger("Aura.PractisingBetweenGames")

__all__ = ["AskedStretch", "a_turn_of_practice", "asked_to_practise", "at_a_board", "practice_she_could_do",
           "the_asked_stretch", "the_board_named", "the_boards_she_keeps"]

#: The suffix her records of boards of pieces carry (core/skills/screen_pursuit_board_of_pieces.py).
_A_BOARD = "-board-of-pieces"

#: How many of her games are being played now: none, and she may practise.
_PLAYING = 0
_ENDING_CONTROL: Any = None
#: The worker keeps this claim after its awaiting turn is cancelled.
_ROUND_CLAIMED = False
_ROUND_ADMISSION = checked_lock("practising_between_games.round_admission")
#: The rehearsal practice carries on, with which record it is of and when that was written.
_HELD: dict[str, Any] = {}
#: Why she last did not practise, said once each time it changes.
_WAITING = ""
#: Situations worked out ahead in one round of preparing, and how many turns from the start she walks at most: a
#: round of preparing takes about as long as a round of rehearsal (two minutes), and the opening is where situations
#: come back. Against a program the world runs, with a copy of it to foretell its answers, they come back as far into
#: a game as it answers alike, and the walk goes as deep as her games go (what_a_kind_is_worth.GAME_PLIES_AT_MOST):
#: it works out first what the most games reach, so a deeper limit is spent only once nearer situations are worked out.
PREPARED_A_ROUND = 4
PREPARES_TURNS = 20
#: The kinds of round: rehearsing, preparing, looking into where a lost game went wrong, working a small ending out
#: to the end, learning from a judge better than her (core/agency/learning_from_a_better_one_at_a_board.py), and setting
#: how she looks by trying it (core/agency/how_she_looks_set_by_trying.py). Which comes next is whichever may yet be
#: paying most for its time (core/cognition/where_practice_pays.py); a kind with nothing to do gives its turn to the
#: next.
_ROUNDS = ("rehearses", "prepares", "investigates", "looks back", "looks again", "works out an ending",
           "learns from a better one", "tries how she looks", "plays a game unseen")
#: The kinds whose rounds gather positions for what a rehearsal learns of how the pieces stand together. A game in her
#: head gathers the places it showed her wrong, for looking back to keep positions from.
_GATHER_FOR_A_REHEARSAL = ("looks back", "looks again", "plays a game unseen")
#: What her games in her head have come to at a board, kept beside its record (core/agency/a_game_she_plays_unseen.py).
_UNSEEN = "games-unseen"
#: What a round's pay is a share of, kept with what practice has paid: pay reckoned another way cannot be added to it.
_PAID_BY = "her turns in a game"
#: The kinds whose rounds change what she does at one place of a game, and not how she judges every one.
_PAY_FOR_A_TURN = ("prepares", "investigates", "works out an ending")
#: What each kind has paid at each board, as it is in hand; kept beside the board's record under _WHERE_IT_PAYS, so
#: that she does not begin again at every start of hers with each kind as good as any other.
_PAYS: dict[str, Any] = {}
_WHERE_IT_PAYS = "where-practice-pays"


def _cores_to_practise_with() -> int:
    """How many cores practice between games thinks with: those nothing else is using, halved for each level of heat the
    machine reports (nominal, fair, serious, critical), and one at the least. Bryan, 29 November 2026: "softer on the
    hardware"; "how can we computationally get same output for less thermal". MEASURED that evening at "fair", her model wrote
    what somebody had asked for at 2.5 tokens a second where it writes 11, and practice between games had used every free core
    of eighteen. What practice learns it learns more slowly; what somebody asks for is not paid for in heat."""
    from core.agency.playing_pieces_by_kind import _cores_free
    from core.runtime.thermal import thermal_state

    try:
        level = max(0, min(3, int(thermal_state().level)))
    except (OSError, RuntimeError, ValueError, AttributeError):
        level = 0
    return max(1, _cores_free() >> level)


def _waits(why: str) -> bool:
    global _WAITING
    if why != _WAITING:
        _WAITING = why
        if why:
            logger.info("practice between games waits: %s", why)
    return False


def _called_away() -> bool:
    """Whether her practice is wanted no longer: a game of hers has begun, or she is stopping. A round runs in a thread
    and is not stopped with the task that began it, so each round asks between the pieces of its work."""
    from core.runtime.shutdown_coordinator import is_shutdown_requested

    return bool(_PLAYING) or is_shutdown_requested()


class at_a_board:  # noqa: N801 - used as a statement: `with at_a_board():`
    """While a game is played, she does not practise."""

    def __enter__(self) -> at_a_board:
        global _PLAYING
        _PLAYING += 1
        if (control := _ENDING_CONTROL) is not None:
            control.cancel()
        return self

    def __exit__(self, *exc: object) -> None:
        global _PLAYING
        _PLAYING = max(0, _PLAYING - 1)


def _on_mains() -> bool:
    """Whether the machine runs off the mains: practice is not worth its battery. LIVE 14 November 2026 a night of
    work on battery left it flat."""
    from core.runtime.resource_observation import get_resource_observer

    try:
        return bool(get_resource_observer().power().plugged)
    # not a failure: a machine that cannot say how it is powered is taken to be on battery, and she does not practise.
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def the_boards_she_keeps() -> list[tuple[str, tuple[int, int]]]:
    """Every board she keeps a record of, with when its record was written, the latest written first."""
    from core.runtime.what_she_learned import when_each_was_written

    return sorted(((name, written) for name, written in when_each_was_written().items() if name.endswith(_A_BOARD)),
                  key=lambda board: board[1], reverse=True)


def _the_board_she_last_played() -> tuple[str, tuple[int, int]] | None:
    boards = the_boards_she_keeps()
    return boards[0] if boards else None


def the_board_named(name: str) -> str | None:
    """The board she keeps that ``name`` names: its record's name, or the application it is played in, named as her
    records name it (core/runtime/what_she_learned.py), as said or as it is spelled where it is installed. None where it
    names none of them."""
    from core.runtime.app_target_resolution import exact_installed_app
    from core.runtime.what_she_learned import named

    said = str(name or "").strip()
    boards = [board for board, _written in the_boards_she_keeps()]
    if not said or not boards:
        return None
    if said in boards:
        return said
    installed = exact_installed_app(said)
    apps = {named(said), *((named(installed.name),) if installed is not None else ())}
    found = [board for board in boards if board.removesuffix(_A_BOARD) in apps]
    return found[0] if len(found) == 1 else None


@dataclass(frozen=True)
class AskedStretch:
    """A stretch of practice somebody asked for: at which board, from when, and until when (seconds since the epoch)."""

    board: str
    asked_at: float
    until: float


def _asked_path() -> Path:
    from core.runtime.state_ownership import state_root

    return state_root() / "data" / "asked_practice.json"


def asked_to_practise(board: str, for_s: float, *, now: float | None = None) -> AskedStretch | None:
    """Keep a stretch of practice at ``board`` lasting ``for_s`` seconds from ``now``, in place of any stretch asked for
    before. None where ``board`` is no board she keeps, the length is no length, or it could not be kept: the asker must
    not be told she will practise when nothing holds her to it. Blocks; run it in a thread."""
    from core.runtime.errors import record_degradation
    from core.runtime.file_write_gateway import get_file_write_gateway

    at = time.time() if now is None else float(now)
    if board not in dict(the_boards_she_keeps()) or not math.isfinite(for_s) or for_s <= 0:
        return None
    stretch = AskedStretch(board=board, asked_at=at, until=at + float(for_s))
    try:
        get_file_write_gateway().write_json(_asked_path(), asdict(stretch), schema_name="asked_practice",
                                            schema_version=1, require_sync=True, source="practising_between_games")
    except (OSError, RuntimeError, TypeError, ValueError) as why:
        record_degradation("practising_between_games", why, severity="warning",
                           action="a stretch of practice somebody asked for was not kept")
        return None
    return stretch


def the_asked_stretch(*, now: float | None = None) -> AskedStretch | None:
    """The stretch of practice somebody asked for that has not ended, or None."""
    try:
        held = json.loads(_asked_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as why:
        logger.info("A stretch of practice somebody asked for could not be read: %s", why)
        return None
    if isinstance(held, dict) and held.get("schema") == "asked_practice":
        held = held.get("payload")
    try:
        stretch = AskedStretch(board=str(held["board"]), asked_at=float(held["asked_at"]), until=float(held["until"]))
    except (KeyError, TypeError, ValueError):
        return None
    at = time.time() if now is None else float(now)
    return stretch if math.isfinite(stretch.until) and at < stretch.until else None


def _prepare_some(name: str) -> tuple[int, float]:
    """A round of thinking before it comes (core/agency/thinking_before_it_comes.py): the situations she is likeliest
    to meet at the board kept as ``name``, worked out ahead among the choices each offers her, kept beside its
    record. How many were worked out, and the share of her turns in a game that meet one whose answer is new. Blocks;
    run it in a thread."""
    from core.agency.pieces_by_their_kind import FIRST, SECOND, Position
    from core.agency.playing_pieces_by_kind import SEEN_TO_BELIEVE, _Rehearsing
    from core.agency.thinking_before_it_comes import Prepared
    from core.runtime.what_she_learned import remember_beside
    from core.skills.screen_pursuit_board_of_pieces import _PREPARED, _kept_under

    kept = _kept_under(name)
    rules = kept.get("rules")
    if rules is None or not rules.start:
        return 0, 0.0
    family = rules.family(unseen_go_every_way=True)
    rehearsing = _Rehearsing(_HELD.get("rehearsal") or kept.get("rehearsal"))
    weights = rehearsing.weights_for(family)
    prepared = kept.get("prepared") or Prepared()
    start = Position(cells=dict(rules.start), turn=SECOND if rules.first_was_hers is False else FIRST,
                     unmoved=frozenset(rules.start))
    began = time.monotonic()
    answering, answering_named, close = _the_other_side_as_the_world_runs_it(kept, name, family, start.turn)
    from core.agency.what_a_kind_is_worth import GAME_PLIES_AT_MOST, LONGER_LOOK_NODES

    # Her answers worked out by the judge her record shows better than her look, where it shows one the world keeps.
    # Her record of judges is kept with her rehearsal, not with what holds it while she plays: given the holder, the
    # first version found no judge and her own look prepared everything (LIVE 4 December 2026).
    examined_by, close_judge = _the_examiner_her_record_shows(name, kept, family, rehearsing.rehearsal, copies=1,
                                                              first=start.turn)
    held_judge, look, judge = None, None, ""
    reached: list[float] = []
    try:
        if examined_by is not None:
            from core.agency.thinking_before_it_comes import a_better_ones_look
            from core.skills.a_judge_her_world_keeps import the_program_of

            # An answer is the program's, whatever length of look it was found under: every answer here is looked at
            # for the same time. LIVE 12 December 2026 the judge her record shows went from a program looking at 1,500
            # positions to the same one looking at 30,000, and the 694 answers it had given were to be asked for
            # again; of the first eight asked, two came out otherwise.
            named, player = examined_by
            judge = the_program_of(named)
            for answer in prepared.answers.values():
                if answer.get("by_a_better_one"):
                    answer["by_a_better_one"] = the_program_of(answer["by_a_better_one"])
            held_judge = player()
            look = a_better_ones_look(held_judge.__enter__(), judge, at_least=LONGER_LOOK_NODES)
        done = prepared.prepare(family, start, weights, they_answered=kept.get("they_answered"),
                                went_wrong=_HELD.get("went_wrong") or kept.get("went_wrong"),
                                positions=PREPARED_A_ROUND,
                                plies=GAME_PLIES_AT_MOST if answering is not None else PREPARES_TURNS,
                                threads=_cores_to_practise_with(),
                                doubtful=lambda position, move: rules.seen_going_there(position, move) < SEEN_TO_BELIEVE,
                                answering=answering, answering_named=answering_named, search=look,
                                by_a_better_one=judge, called_away=_called_away, reached=reached)
    finally:
        if held_judge is not None:
            held_judge.__exit__(None, None, None)
        close_judge()
        close()
    if done and not _PLAYING:
        remember_beside(name, _PREPARED, prepared.as_bytes())
    met = sum(reached, 0.0)
    logger.info("prepared %s between games: %d situation(s) worked out ahead in %.0f s, %d held; a game of hers meets "
                "%.2f new answer(s)", name, done, time.monotonic() - began, len(prepared.answers), met)
    return done, min(1.0, met / _her_turns_in_a_game(rehearsing))


def _her_turns_in_a_game(rehearsing: Any) -> float:
    """How many turns of her own a game has, by the games she has rehearsed; as many as she prepares for where she has
    rehearsed none to its end.

    What a round pays is the share of her turns that go otherwise for it. A judgement kept bears on every turn of every
    game, and one situation worked out on one turn of the games that come to it. LIVE 12 December 2026 a round of
    preparing was paid for the share of her *games* that met a new answer: every round of it worked out some turn of
    an opening nearly every game comes to, so 26 of 28 were paid as much as a round that changed how she judges, and
    lessons, whose worth is known only from a test many rounds long, got three rounds in ten. By the turn, the same
    record gives them seven."""
    return float(rehearsing.moves_left(0) or PREPARES_TURNS)


def _conversations_kept() -> Any:
    """Where what the world says to a program it runs is kept, line by line, by the recorder put in the program's
    place (tools/a_conversation_with_a_program_kept.py)."""
    from core.config import config

    return config.paths.project_root / "data" / "board_games" / "engine_conversation.jsonl"


def _the_way_least_prepared_for(ways: list[tuple[Any, int]], prepared: Any) -> Any:
    """Of the ways the world has run the program she plays (each with how many of its answers the world has had), the
    one whose share of the answers she has foretold falls furthest below its share of the world's: her preparation
    goes to each way the world runs it as often as the world does. LIVE 6 December 2026 the world had run Stockfish at
    depth 24 for 988 answers and at depth 4 for 512, the last games were her own practice at depth 4, and preparing
    against the way it was run last, she foretold a depth-4 program before games at full strength."""
    from collections import Counter

    foretold = Counter(str(held.get("by") or "") for held in getattr(prepared, "foretold", {}).values())
    asked = sum(n for _way, n in ways) or 1
    mine = sum(foretold.values()) or 1

    def short_of(one: tuple[Any, int]) -> float:
        told, n = one
        return n / asked - sum(c for by, c in foretold.items() if by.endswith(": " + told.named)) / mine

    return max(ways, key=lambda one: (short_of(one), one[0].seen_at))[0]


def _the_other_side_as_the_world_runs_it(kept: dict[str, Any], name: str, family: Any, first: int, *,
                                        way: Callable[[list[Any]], Any] | None = None) -> tuple[Any, str, Any]:
    """The other side at the board kept as ``name``, where it is a program the world keeps and was seen running: a way
    to foretell its answer in a position, from a copy run as the world runs it
    (core/skills/a_judge_her_world_keeps.py), with its name and what closes it. None, "" and a closing that does
    nothing where there is none. Her own side is the first of her model always; ``first`` is the side that moves
    first at this board, hers or theirs, and the program's board is lined up with it. Of the ways the world has run
    it, way picks the one to run; by default the one her preparation has met least."""
    from core.agency.games_against_another_player import answering_as
    from core.agency.what_a_kind_is_worth import royal_kinds
    from core.skills.a_judge_her_world_keeps import others_as_the_world_runs_them

    rules = kept["rules"]
    prepared = kept.get("prepared")
    others, close = others_as_the_world_runs_them(kept.get("app") or name, dict(rules.start),
                                                  first=first, royal=royal_kinds(family),
                                                  conversation=_conversations_kept(),
                                                  way=way or (lambda ways: _the_way_least_prepared_for(ways, prepared)))
    if not others:
        close()
        return None, "", lambda: None
    # The world runs one program as the other side; where it keeps more, the first is asked.
    named, answer = next(iter(others.items()))
    return answering_as(answer, family), named, close


def _one_round(name: str, written: tuple[int, int]) -> dict[str, Any] | None:
    """One round of practice at the board kept as ``name``, kept with it: of the kinds in _ROUNDS the one that may yet
    be paying most for its time, a kind with nothing left to do giving its turn to the next. A round pays the chance
    that her next game goes otherwise for it, and better by its own test: one for a group of weights or a judgement
    kept, a suspect ruled out or an ending worked out, and for situations worked out ahead the chance of meeting one.
    A round that gathers for a test still to come is paid what that test comes to. Blocks; run it in a thread."""
    from core.runtime.interpreter_turns import short_turns

    global _ROUND_CLAIMED
    with _ROUND_ADMISSION:
        if _ROUND_CLAIMED:
            return None
        _ROUND_CLAIMED = True
    try:
        with short_turns():
            return _one_round_of(name, written)
    finally:
        with _ROUND_ADMISSION:
            _ROUND_CLAIMED = False


def _one_round_of(name: str, written: tuple[int, int]) -> dict[str, Any] | None:
    pays = _where_it_pays(name)
    for kind in pays.ranked(_ROUNDS):
        began = time.monotonic()
        came = _A_ROUND_OF[kind](name, written)
        if came is None:
            continue
        done, paid = came
        pays.came_to(kind, paid, time.monotonic() - began)
        # A test decided pays the rounds that gathered for it: a judgement learned from a better one by its own kind's
        # rounds, how the pieces stand together by those that looked again at positions for it.
        for waited, verdict in _tests_decided(kind, done):
            pays.turned_out(waited, 1.0 if verdict else 0.0)
        _keep_where_it_pays(name, pays)
        return done
    return None


def _where_it_pays(name: str) -> Any:
    """What each kind of practice has paid at the board kept as ``name``."""
    from core.cognition.where_practice_pays import WherePracticePays
    from core.runtime.what_she_learned import recall_beside

    if name not in _PAYS:
        try:
            held = json.loads(recall_beside(name, _WHERE_IT_PAYS) or b"{}")
            _PAYS[name] = WherePracticePays.from_memory(held)
            if held.get("paid by") != _PAID_BY:
                # Paid by the game where a turn of it was what went otherwise: what these paid is not known.
                _PAYS[name].forget(_PAY_FOR_A_TURN)
        except (AttributeError, TypeError, ValueError) as why:
            logger.info("what practice has paid at %s could not be read back (%s): each kind begins untried", name, why)
            _PAYS[name] = WherePracticePays()
    return _PAYS[name]


def _keep_where_it_pays(name: str, pays: Any) -> None:
    from core.runtime.what_she_learned import remember_beside

    if not _PLAYING:
        remember_beside(name, _WHERE_IT_PAYS, json.dumps({**pays.as_memory(), "paid by": _PAID_BY}).encode())


def _one_turn() -> float:
    """The share of her turns in a game that one is."""
    from core.agency.playing_pieces_by_kind import _Rehearsing

    return 1.0 / _her_turns_in_a_game(_Rehearsing(_HELD.get("rehearsal")))


def _prepares(name: str, _written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    done, met = _prepare_some(name)
    return ({"prepared": True}, met) if done else None


def _investigates(name: str, written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    settled = _investigate_some(name, written)
    # A move ruled out is one turn of a game, as a situation prepared is.
    return ({"investigated": True, "ruled out": settled == 2}, float(settled == 2) * _one_turn()) if settled else None


def _looks_back(name: str, written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    looked, kept = _look_back_some(name, written)
    # A position kept from looking back is one more to learn how the pieces stand together from.
    return ({"looked back": looked, "kept": kept > 0}, None if kept > 0 else 0.0) if looked else None


def _looks_again(name: str, written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    looked = _look_again_some(name, written)
    return ({"looked again": looked}, None) if looked else None


def _works_out_an_ending(name: str, written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    return ({"worked out an ending": True}, _one_turn()) if _work_out_an_ending(name, written) else None


def _learns_from_a_better_one(name: str, written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    did = _learn_from_a_better_one(name, written)
    # What she is told is for a judgement to be learned from it and tested: a round pays what the test comes to.
    return ({"learned from a better one": did}, None) if did else None


def _tries_how_she_looks(name: str, written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    did = _try_how_she_looks(name, written)
    # A round moves her habits a little and plays toward a test of what they come to: it pays what the test does.
    return ({"tried how she looks": did}, None) if did else None


def _rehearses(name: str, written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    last = _one_rehearsal(name, written)
    return (last, float(bool(last.get("kept")))) if last is not None else None


def _plays_a_game_unseen(name: str, written: tuple[int, int]) -> tuple[dict[str, Any], float | None] | None:
    """A round of a game in her head against the program the world runs at the board kept as ``name``, at the
    strongest the world has run it (core/agency/a_game_she_plays_unseen.py). The places it showed her wrong wait to be
    looked at again for longer, and a rehearsal learns from what that keeps: it pays what the rehearsal's test does, and
    nothing where it showed her nothing. None where the world runs no program here, places already wait for as much
    looking back as is kept (where_she_was_shown_wrong.WAITING_AT_MOST), or the game was broken off. Blocks; run it in
    a thread."""
    from core.agency.a_game_she_plays_unseen import UnseenGames, a_game_unseen, the_strongest_way
    from core.agency.pieces_by_their_kind import FIRST, SECOND
    from core.agency.what_a_small_ending_comes_to import endings_as_bytes
    from core.agency.where_she_was_shown_wrong import WAITING_AT_MOST, ShownWrong
    from core.runtime.what_she_learned import recall_beside, remember_beside
    from core.skills.screen_pursuit_board_of_pieces import (
        _ENDINGS,
        _her_record,
        _keep_what_she_learned,
    )

    if _held(name, written) is None:
        return None
    kept, rehearsal = _HELD["kept"], _HELD["rehearsal"]
    rules = kept.get("rules")
    shown = getattr(rehearsal, "shown_wrong", None)
    if rules is None or (shown is not None and len(shown.waiting) >= WAITING_AT_MOST):
        return None
    family = rules.family(unseen_go_every_way=True)
    first = SECOND if rules.first_was_hers is False else FIRST
    answering, against, close = _the_other_side_as_the_world_runs_it(kept, name, family, first, way=the_strongest_way)
    if answering is None:
        return None
    try:
        came = a_game_unseen(kept, rehearsal, family=family, first=first, answering=answering, against=against,
                             threads=_cores_to_practise_with(), called_away=lambda: bool(_why_not_now()),
                             proof_record=_her_record(kept.get("app") or name))
    finally:
        close()
    if came is None:
        return None
    # The endings worked out on the program's time go into her record with those she had, as from a game at a board.
    if came.endings_finished:
        kept["endings"] = {**(kept.get("endings") or {}), **came.endings_finished}
        kept["endings_pending_save"] = True
        if not _PLAYING and remember_beside(name, _ENDINGS, endings_as_bytes(kept["endings"])):
            kept.pop("endings_pending_save", None)
    games = UnseenGames.from_memory(json.loads(recall_beside(name, _UNSEEN) or b"{}"))
    games.came(came)
    remember_beside(name, _UNSEEN, json.dumps(games.as_memory()).encode())
    logger.info("a game in her head at %s against %s: %s after %d moves in %.0f s, %d places it showed her wrong; "
                "its moves: %s", name, against,
                ("no result: it went on past what she has seen a game in the world go on at"
                 if came.past_what_she_has_seen else "no result" if came.points is None else came.points),
                came.plies, came.seconds, len(came.shown_wrong), " ".join(came.moves))
    if came.shown_wrong and not _PLAYING:
        if rehearsal.shown_wrong is None:
            rehearsal.shown_wrong = ShownWrong()
        rehearsal.shown_wrong.shown(list(came.shown_wrong))
        _keep_what_she_learned(kept.get("app") or name, kept["looks"], rules, rehearsal, kept.get("went_wrong"))
        held = _the_board_she_last_played()
        if held is not None and held[0] == name:
            _HELD["written"] = held[1]
    return ({"played unseen": {"against": against, "points": came.points, "plies": came.plies,
                               "shown wrong": len(came.shown_wrong)}}, None if came.shown_wrong else 0.0)


_A_ROUND_OF: dict[str, Callable[[str, tuple[int, int]], tuple[dict[str, Any], float | None] | None]] = {
    "rehearses": _rehearses, "prepares": _prepares, "investigates": _investigates, "looks back": _looks_back,
    "looks again": _looks_again, "works out an ending": _works_out_an_ending,
    "learns from a better one": _learns_from_a_better_one, "tries how she looks": _tries_how_she_looks,
    "plays a game unseen": _plays_a_game_unseen,
}


def _tests_decided(kind: str, done: dict[str, Any]) -> list[tuple[str, bool]]:
    """The kinds whose rounds gathered for a test this round decided, each with whether what was tested was kept."""
    from core.agency.what_a_kind_is_worth import TOGETHER

    learned = done.get("learned from a better one")
    if kind == "learns from a better one" and isinstance(learned, dict) and "kept" in learned:
        return [(kind, bool(learned["kept"]))]
    tried = done.get("tried how she looks")
    if kind == "tries how she looks" and isinstance(tried, dict) and "kept" in tried:
        return [(kind, bool(tried["kept"]))]
    if kind == "rehearses" and done.get("tried") == TOGETHER and done.get("decided") != "not yet":
        return [(gathers, bool(done.get("kept"))) for gathers in _GATHER_FOR_A_REHEARSAL]
    return []


def _learn_from_a_better_one(name: str, written: tuple[int, int]) -> dict[str, Any] | None:
    """A round of learning from a better one at the board kept as ``name``: her practice games judged by her own looks
    and by every judge the world she played it in keeps, her record of which foretold them best, and what each better
    one teaches (core/agency/learning_from_a_better_one_at_a_board.py). What the round did; None
    where the world keeps no judge she can ask, for then nothing could examine what she learned. Blocks; run it in a
    thread."""
    from core.agency.learning_from_a_better_one_at_a_board import (
        A_FORCED_END,
        JUDGES_LOOK_AT,
        a_round,
    )
    from core.agency.playing_pieces_by_kind import _Rehearsing
    from core.agency.what_a_better_one_told_her import ABetterOne
    from core.agency.what_a_kind_is_worth import royal_kinds
    from core.skills.a_judge_her_world_keeps import judges_her_world_keeps, players_her_world_keeps
    from core.skills.screen_pursuit_board_of_pieces import _keep_what_she_learned

    if _held(name, written) is None:
        return None
    kept = _HELD["kept"]
    rules = kept["rules"]
    family = rules.family()
    if not any(kind.steps for kind in family.kinds.values()):
        return None
    rehearsal = _HELD["rehearsal"] = _Rehearsing(_HELD["rehearsal"]).fitted_to(family)
    # A judge is asked at each of her own looks, a move's and her longer look's, so that each is compared with hers at
    # the same effort (JUDGES_LOOK_AT). It is started once for each core she practises with, so that it answers as many
    # positions at once.
    cores = _cores_to_practise_with()
    judges, close = judges_her_world_keeps(kept.get("app") or name, dict(rules.start), first=family.the_start().turn,
                                           royal=royal_kinds(family), nodes=JUDGES_LOOK_AT,
                                           forced_end=A_FORCED_END, copies=cores)
    if not judges:
        close()
        return None
    if getattr(rehearsal, "better_one", None) is None:
        rehearsal.better_one = ABetterOne()
    # The same programs as players: what she learned is tested by games against the examiner where it can be played,
    # and her lessons come also from her games against it.
    players, close_players = players_her_world_keeps(kept.get("app") or name, dict(rules.start),
                                                     first=family.the_start().turn, royal=royal_kinds(family),
                                                     named_at=JUDGES_LOOK_AT, copies=cores)
    began = time.monotonic()
    # Each round is seeded by how many rounds she has had: a seed from the clock came round again every 27.8 hours, and a
    # round on a seed played before, with a judgement unchanged since, plays the same games and teaches nothing new.
    try:
        did = a_round(family, rehearsal, rehearsal.better_one, judges, seed=int(rehearsal.better_one.rounds),
                      threads=cores, seconds=float(_HELD.get("round_s") or 120.0), players=players,
                      called_away=_called_away, lessons_s=float(_HELD.get("round_s") or 120.0),
                      apart=_found_at(name, kept, family))
    finally:
        close()
        close_players()
    if _PLAYING:
        logger.info("learned from a better one at %s between games, a round not kept: a game began while it ran", name)
        return did
    _keep_what_she_learned(kept.get("app") or name, kept["looks"], rules, rehearsal, kept.get("went_wrong"))
    held = _the_board_she_last_played()
    if held is not None and held[0] == name:
        _HELD["written"] = held[1]
    logger.info("learned from a better one at %s between games, a round in %.0f s: %s", name,
                time.monotonic() - began, did)
    return did


def _found_at(name: str, kept: dict[str, Any], family: Any) -> LessonsApart:
    """Where a process of its own finds the judges and players kept beside the board ``name``."""
    from core.agency.learning_from_a_better_one_at_a_board import A_FORCED_END, JUDGES_LOOK_AT
    from core.agency.lessons_in_processes_of_their_own import LessonsApart
    from core.agency.what_a_kind_is_worth import royal_kinds

    return LessonsApart(app=kept.get("app") or name, start=dict(kept["rules"].start),
                        royal=tuple(sorted(royal_kinds(family))), looks=tuple(JUDGES_LOOK_AT), forced_end=A_FORCED_END)


def _another_to_try_against(name: str, kept: dict[str, Any], family: Any, rehearsal: Any) -> tuple[bool, Any]:
    """Whether her world keeps another player her record shows to judge better than her first look, and that player at
    the setting where her results against it vary (core/agency/where_her_results_vary.py); None for it until her
    results have been seen on both sides of even, where a game against it says nothing of how she looks."""
    from core.agency.how_she_looks_set_by_trying import AnotherPlayer
    from core.agency.where_her_results_vary import LOWEST, Ladder

    trying = getattr(rehearsal, "trying_looks", None) or {}
    found, close = _the_examiner_her_record_shows(name, kept, family, rehearsal, copies=1, began_with=trying.get("by"))
    close()
    if found is None:
        return False, None
    ladder = Ladder()
    for setting, points in rehearsal.better_one.against:
        ladder.came(setting, points)
    if not ladder.varies():
        return True, None
    return True, AnotherPlayer(found[0], ladder.next_setting(LOWEST), _found_at(name, kept, family))


def _try_how_she_looks(name: str, written: tuple[int, int]) -> dict[str, Any] | None:
    """A round of setting how she looks at the board kept as ``name`` by trying it (core/agency/
    how_she_looks_set_by_trying.py), for about as long as her last round of rehearsal took: in games against the other
    player her world keeps there, where it keeps one. What the round did; None where there is nothing to set, or that
    player's games cannot yet tell one way of looking from another. Blocks; run it in a thread."""
    from core.agency.how_she_looks_set_by_trying import a_round_of_trying, wants_a_round
    from core.agency.playing_pieces_by_kind import _Rehearsing
    from core.skills.screen_pursuit_board_of_pieces import _keep_what_she_learned

    if _held(name, written) is None:
        return None
    kept = _HELD["kept"]
    family = kept["rules"].family()
    if not any(kind.steps for kind in family.kinds.values()):
        return None
    rehearsal = _HELD["rehearsal"] = _Rehearsing(_HELD["rehearsal"]).fitted_to(family)
    if not wants_a_round(rehearsal):
        return None
    kept_there, another = _another_to_try_against(name, kept, family, rehearsal)
    if kept_there and another is None:
        return None
    began = time.monotonic()
    did = a_round_of_trying(rehearsal, family, seconds=float(_HELD.get("round_s") or 120.0),
                            processes=_cores_to_practise_with(), another=another, called_away=_called_away)
    if not did["pairs"] and not _called_away():
        # No habit a look can feel, or no pair that could be played: there was nothing here to do, and the time is for
        # another kind of practice.
        logger.info("tried how she looks at %s between games: no pair was played in %.0f s (%s)", name,
                    time.monotonic() - began, did)
        return None
    if _PLAYING:
        logger.info("tried how she looks at %s between games, a round not kept: a game began while it ran", name)
        return did
    _keep_what_she_learned(kept.get("app") or name, kept["looks"], kept["rules"], rehearsal, kept.get("went_wrong"))
    held = _the_board_she_last_played()
    if held is not None and held[0] == name:
        _HELD["written"] = held[1]
    logger.info("tried how she looks at %s between games, a round in %.0f s: %s", name, time.monotonic() - began, did)
    return did


def _look_back_some(name: str, written: tuple[int, int]) -> tuple[int, int]:
    """A round of looking again, for far longer than a turn could take, at places games in the world showed her wrong
    (core/agency/where_she_was_shown_wrong.py), for about as long as her last round of rehearsal took. How many places
    were looked at, and how many positions were kept from them. Blocks; run it in a thread."""
    from core.agency.playing_pieces_by_kind import _Rehearsing
    from core.agency.where_she_was_shown_wrong import LOOK_BACK_S, look_back_on_some
    from core.skills.screen_pursuit_board_of_pieces import _keep_what_she_learned

    if _held(name, written) is None:
        return 0, 0
    kept, rehearsal = _HELD["kept"], _HELD["rehearsal"]
    shown = getattr(rehearsal, "shown_wrong", None)
    if shown is None or not shown.waiting:
        return 0, 0
    rules = kept["rules"]
    family = rules.family(unseen_go_every_way=True)
    weights = _Rehearsing(rehearsal).weights_for(family)
    before = len(shown.parts)
    looked = look_back_on_some(shown, family, weights, dict(rules.start),
                               seconds=max(LOOK_BACK_S, float(_HELD.get("round_s") or 0.0)), threads=_cores_to_practise_with())
    if looked and not _PLAYING:
        _keep_what_she_learned(kept.get("app") or name, kept["looks"], rules, rehearsal, kept.get("went_wrong"))
        held = _the_board_she_last_played()
        if held is not None and held[0] == name:
            _HELD["written"] = held[1]
    return looked, len(shown.parts) - before


def _look_again_some(name: str, written: tuple[int, int]) -> int:
    """A round of looking again, with the weights she plays by now, at the kept positions whose longer look is oldest
    (core/agency/looking_again_at_what_she_kept.py), for about as long as her last round of rehearsal took. How many
    were looked at. Blocks; run it in a thread."""
    from core.agency.looking_again_at_what_she_kept import looked_at_again
    from core.agency.playing_pieces_by_kind import _Rehearsing
    from core.agency.what_a_kind_is_worth import LONGER_LOOK_NODES
    from core.skills.screen_pursuit_board_of_pieces import _keep_what_she_learned

    if _held(name, written) is None:
        return 0
    kept, rehearsal = _HELD["kept"], _HELD["rehearsal"]
    store = getattr(rehearsal, "looked_at_longer", None)
    if store is None or not store.parts:
        return 0
    # As long as a round of rehearsal takes, once one has been measured this sitting.
    if not _HELD.get("round_s"):
        return 0
    rules = kept["rules"]
    family = rules.family()
    weights = _Rehearsing(rehearsal).weights_for(family)
    looked = looked_at_again(store, family, weights, dict(rules.start), now=int(rehearsal.rounds),
                             seconds=float(_HELD["round_s"]), nodes=LONGER_LOOK_NODES, threads=_cores_to_practise_with(),
                             called_away=_called_away)
    if looked and not _PLAYING:
        _keep_what_she_learned(kept.get("app") or name, kept["looks"], rules, rehearsal, kept.get("went_wrong"))
        held = _the_board_she_last_played()
        if held is not None and held[0] == name:
            _HELD["written"] = held[1]
    if looked:
        logger.info("looked again at %d kept position(s) of %s with the weights she plays by now", looked, name)
    return looked


_ENDING_ATTEMPTS = "ending-proof-attempts"
_ENDING_ATTEMPTS_MAX = 2048


def _ending_attempts(record: str) -> dict[str, int]:
    from core.runtime.what_she_learned import recall_beside

    stored = recall_beside(record, _ENDING_ATTEMPTS)
    if not stored or len(stored) > 200_000:
        return {}
    try:
        attempts = json.loads(stored)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(attempts, dict):
        return {}
    return {key: value for key, value in list(attempts.items())[-_ENDING_ATTEMPTS_MAX:]
            if len(key) == 64 and type(value) is int and 0 < value <= (1 << 31) - 1}


def _ending_practice_room() -> int:
    """Use a bounded share of current headroom for the solver and book retention."""
    from core.runtime.resource_observation import get_resource_observer

    try:
        observed = get_resource_observer().memory(include_process_tree=False)
        if observed.available:
            return max(0, observed.available_bytes // 32)
    except (OSError, RuntimeError, ValueError, AttributeError):
        pass
    return 128 * 1024**2


def _work_out_an_ending(name: str, written: tuple[int, int]) -> int:
    """A round of working one small ending of the board kept as ``name`` out to the end, under the rules she holds
    for its kinds (core/agency/what_a_small_ending_comes_to.py). Start with small material and advance as coverage grows.
    Prefer observed demand within each tier and let other candidates proceed after a budget failure.
    How many were worked out. Blocks; run it in a thread."""
    global _ENDING_CONTROL

    from collections import Counter

    from core.agency.playing_pieces_by_kind import _position_from_place
    from core.agency.retained_ending_proofs import retained_endings, retained_endings_revision
    from core.agency.searching_by_kind import _compiled
    from core.agency.what_a_small_ending_comes_to import (
        ENDING_PRACTICE_MAX_PIECES,
        _stands,
        an_ending_worked_out,
        ending_dependency_utility,
        endings_as_bytes,
        endings_worth_working_out,
        rules_of_the_ending,
        the_ending_of,
    )
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.runtime.what_she_learned import remember_beside
    from core.skills.screen_pursuit_board_of_pieces import _ENDINGS

    kept = _held(name, written)
    if kept is None:
        return 0
    rules = kept["rules"]
    family = rules.family(unseen_go_every_way=True)
    endings = kept.setdefault("endings", {})
    if not _called_away():
        revision = retained_endings_revision(family)
        if kept.get("indexed_endings_revision") != revision:
            # Observe the revision before opening, so a concurrent publication
            # is eligible for the next practice round.
            for material, retained in retained_endings(family).items():
                if _stands(endings.get(material), family) is None:
                    endings[material] = retained
            kept["indexed_endings_revision"] = revision

    def keep_completed_endings() -> None:
        if (kept.get("endings_pending_save") and not _PLAYING
                and remember_beside(name, _ENDINGS, endings_as_bytes(endings))):
            kept.pop("endings_pending_save", None)

    completed = {pieces for pieces, ending in endings.items() if _stands(ending, family) is not None}
    base_tier = max(3, 1 + sum(rules.royal(kind) for _, kind in rules.start.values()))
    through = min(ENDING_PRACTICE_MAX_PIECES, 1 + max(map(len, completed), default=base_tier - 1))
    shown = getattr(rules, "shown", None)
    demand = shown.ending_demand(through=through) if shown is not None else Counter()
    search_gaps = getattr(kept.get("rehearsal"), "shown_wrong", None)
    if search_gaps is not None:
        for place in search_gaps.waiting:
            position = _position_from_place(place, rules.start)
            if position is not None and len(position.cells) <= through:
                demand[the_ending_of(position)] += 1
    curriculum = endings_worth_working_out(rules, through=through + 1, demand=demand)
    candidates = [pieces for pieces in curriculum if len(pieces) <= through and pieces not in completed]
    if candidates and not _called_away():
        attempts = kept.get("ending_attempts")
        if attempts is None:
            kept["ending_attempts"] = attempts = _ending_attempts(name)
        scoped = {pieces: canonical_request_hash((pieces, rules_of_the_ending(family, pieces))) for pieces in candidates}
        useful = ending_dependency_utility(family, candidates, [material for material in curriculum if material not in completed])
        pieces = min(candidates, key=lambda material: (
            attempts.get(scoped[material], 0), -demand[material], -useful[material], len(material),
        ))
        attempt = scoped[pieces]
        began = time.monotonic()
        budget = float(_HELD.get("round_s") or 120.0)
        before = dict(endings)
        room = _ending_practice_room() - sum(saved.values.nbytes for saved in endings.values() if saved.complete)
        engine = _compiled()
        control = engine.EndingControl() if hasattr(engine, "EndingControl") else None
        if (stretch := the_asked_stretch()) is not None and stretch.board == name:
            if control is not None:
                budget *= 2 ** max(0, len(pieces) - base_tier)
            budget = max(0.0, min(budget, stretch.until - time.time()))
        if room > 0 and budget > 0:
            _ENDING_CONTROL = control
            try:
                if _called_away():
                    return 0
                ending = an_ending_worked_out(
                    family, pieces, seconds=budget, held=endings, compact=True,
                    distinct=True, working_bytes=room, workers=min(4, _cores_to_practise_with()),
                    **({"control": control} if control is not None else {}),
                )
            finally:
                _ENDING_CONTROL = None
            changed = any(saved.complete and saved is not before.get(material) for material, saved in endings.items())
            if changed:
                kept["endings_pending_save"] = True
            keep_completed_endings()
            if ending.complete:
                if attempts.pop(attempt, None) is not None:
                    remember_beside(name, _ENDING_ATTEMPTS, json.dumps(attempts, separators=(",", ":")).encode())
                logger.info("worked out the ending %s of %s between games in %.0f s", pieces, name, time.monotonic() - began)
                return 1
            if control is not None and control.cancelled:
                logger.info("paused proving ending %s of %s because a game began", pieces, name)
                return 0
            attempts[attempt] = min(attempts.pop(attempt, 0) + 1, (1 << 31) - 1)
            if len(attempts) > _ENDING_ATTEMPTS_MAX:
                del attempts[next(iter(attempts))]
            if not _PLAYING:
                remember_beside(name, _ENDING_ATTEMPTS, json.dumps(attempts, separators=(",", ":")).encode())
            if hasattr(control, "frontier_progress"):
                _, listed, passes = control.progress()
                checked, total = control.frontier_progress()
                logger.info("ending %s of %s is still open after %.0f s, %d placements listed and %d passes begun. "
                            "Latest pass checked %d of %d representatives.",
                            pieces, name, time.monotonic() - began, listed, passes, checked, total)
            elif hasattr(control, "progress"):
                _, listed, passes = control.progress()
                logger.info("ending %s of %s is still open after %.0f s, %d placements listed and %d passes begun",
                            pieces, name, time.monotonic() - began, listed, passes)
            else:
                logger.info("ending %s of %s is still open after %.0f s", pieces, name, time.monotonic() - began)
            return 0
    keep_completed_endings()
    return 0


#: How long each look at a suspected move takes: the look measured to choose better than her game pace
#: (core/agency/thinking_before_it_comes.py, LOOKS_FOR_S), split between finding what else was open and weighing the two.
INVESTIGATES_FOR_S = 30.0


def _held(name: str, written: tuple[int, int]) -> dict[str, Any] | None:
    """Her record of the board kept as ``name``, as practice holds it: one copy, so that what one round changes the
    next writes back. A record written since (a game she played) is what she carries on from."""
    from core.skills.screen_pursuit_board_of_pieces import _kept_under

    if _HELD.get("name") != name or _HELD.get("written") != written:
        kept = _kept_under(name)
        if kept.get("rehearsal") is None or kept.get("rules") is None or kept.get("looks") is None:
            return None
        previous = _HELD.get("kept", {}) if _HELD.get("name") == name else {}
        if previous.get("endings_pending_save"):
            from core.agency.what_a_small_ending_comes_to import _stands

            family = kept["rules"].family(unseen_go_every_way=True)
            current = kept.setdefault("endings", {})
            for material, ending in previous.get("endings", {}).items():
                if _stands(current.get(material), family) is None and _stands(ending, family) is not None:
                    current[material] = ending
                    kept["endings_pending_save"] = True
        _HELD.clear()
        _HELD.update(name=name, written=written, kept=kept, rehearsal=kept["rehearsal"])
    return _HELD["kept"]


def _investigate_some(name: str, written: tuple[int, int]) -> int:
    """A round of looking into where a lost game went wrong: the suspect after which her judgement fell furthest is
    weighed against the best of what else was open there, each by a longer look from the situation it leaves. Worse by
    more than the looks' own unsteadiness, it is ruled out there; otherwise it is cleared, and the next suspect, which
    may come earlier in the game, is looked into next round. Nought where there was nothing to look into, 1 where the
    suspect was cleared, 2 where it was ruled out. Blocks; run it in a thread."""
    from core.agency.finite_board_proof import prove_board_win_by_deadline, prove_finite_board
    from core.agency.pieces_by_their_kind import FIRST, Move, after, moves
    from core.agency.playing_pieces_by_kind import (
        _named,
        _position_from_place,
        _Rehearsing,
    )
    from core.agency.searching_by_kind import search
    from core.agency.what_a_small_ending_comes_to import has_speculative_movements, the_ending_of
    from core.skills.screen_pursuit_board_of_pieces import _keep_what_she_learned

    kept = _held(name, written)
    went_wrong = kept.get("went_wrong") if kept is not None else None
    if kept is None or went_wrong is None:
        return 0
    suspect = went_wrong.next_suspect()
    if suspect is None:
        return 0
    place, act = suspect
    rules = kept["rules"]
    family = rules.family(unseen_go_every_way=True)
    position = _position_from_place(place, dict(rules.start))
    legal = moves(family, position) if position is not None else []
    mine = [m for m in legal if _named(m) == act]
    others = [m for m in legal if _named(m) != act]
    began = time.monotonic()
    worse = False
    if mine and others:
        checked = set()
        # The archived place records immediate move rights. Its identity
        # does not include the draw clock or prior occurrences.
        if (len(position.cells) <= 8 and not _called_away()
                and not family.count_to_draw and not family.repeats_to_draw
                and not has_speculative_movements(family, the_ending_of(position))):
            proof = prove_finite_board(family, position, max_positions=192, max_histories=512,
                                       record=name, ablate_features=True)
            if proof["status"] == "proved":
                optimal = {Move(**row) for row in proof["policy"].get("0", ()) if "start" in row}
                if optimal <= set(legal):
                    checked = optimal
            elif not _called_away():
                deadline = prove_board_win_by_deadline(family, position, plies=3, max_positions=512, include_distance=False,
                                                       boundaries=kept.get("endings"))
                if deadline.get("can_force_win"):
                    forcing = {Move(**row) for row in deadline["forcing_moves"]}
                    if forcing <= set(legal):
                        proof, checked = deadline, forcing
        if checked:
            worse = checked.isdisjoint(mine)
            logger.info("checked the suspect %s under a proved board policy: %s (%s)",
                        act, "ruled out" if worse else "cleared", proof["receipt_sha256"])
        else:
            weights = _Rehearsing(_HELD.get("rehearsal") or kept.get("rehearsal")).weights_for(family)
            look = INVESTIGATES_FOR_S / 3
            threads = _cores_to_practise_with()
            best_else = search(family, position, seconds=look, weights=weights, set_aside=mine, threads=threads,
                               wary=FIRST).move
            if best_else is not None:
                it = search(family, after(family, position, mine[0]), seconds=look, weights=weights, threads=threads,
                            wary=FIRST)
                instead = search(family, after(family, position, best_else), seconds=look, weights=weights,
                                 threads=threads, wary=FIRST)
                noise = max(int(it.unsteady), int(instead.unsteady), 1)
                worse = (-instead.score) - (-it.score) > noise
                logger.info("looked into %s where a lost game went wrong: %s; %s instead judged %+d against it, by looks "
                            "unsteady by %d", act, "ruled out" if worse else "cleared", _named(best_else),
                            (-instead.score) - (-it.score), noise)
    went_wrong.settled(place, act, worse=worse)
    if not _PLAYING:
        _keep_what_she_learned(kept.get("app") or name, kept["looks"], rules,
                               _HELD.get("rehearsal") or kept.get("rehearsal"), went_wrong)
        # What she just wrote is what she holds: it is not read back as a game's.
        held = _the_board_she_last_played()
        if held is not None and held[0] == name:
            _HELD["written"] = held[1]
    logger.info("investigated %s between games in %.0f s", name, time.monotonic() - began)
    return 2 if worse else 1


def _the_examiner_her_record_shows(name: str, kept: dict[str, Any], family: Any, rehearsal: Any,
                                   copies: int | None = None, first: int | None = None,
                                   began_with: str | None = None) -> tuple[tuple[str, Any] | None, Any]:
    """The examiner her record of learning from a better one shows (learning_from_a_better_one_at_a_board.
    _the_examiner) and a way to play it; and what closes the programs opened for it. None where her record shows no examiner the world she played in keeps as a player. Each program
    is started ``copies`` times, as many as practice thinks with where not given, and lined up with the side that
    moves first at the board (``first``), hers in her model of the game where not given. The one something under way
    ``began_with`` is the examiner while her world still keeps it."""
    better = getattr(rehearsal, "better_one", None)
    if better is None:
        return None, lambda: None
    from core.agency.learning_from_a_better_one_at_a_board import JUDGES_LOOK_AT, _the_examiner
    from core.agency.what_a_kind_is_worth import royal_kinds
    from core.skills.a_judge_her_world_keeps import players_her_world_keeps

    players, close = players_her_world_keeps(kept.get("app") or name, dict(kept["rules"].start),
                                             first=family.the_start().turn if first is None else first,
                                             royal=royal_kinds(family), named_at=JUDGES_LOOK_AT,
                                             copies=_cores_to_practise_with() if copies is None else copies)
    examiner = _the_examiner(better.learning.record, players)
    if examiner is None:
        close()
        return None, lambda: None
    if began_with in players:
        examiner = began_with
    return (examiner, players[examiner]), close


def _one_rehearsal(name: str, written: tuple[int, int]) -> dict[str, Any] | None:
    """One round of rehearsal of the board kept as ``name``, kept with it. Blocks; run it in a thread."""
    from core.agency.what_a_kind_is_worth import rehearse
    from core.skills.screen_pursuit_board_of_pieces import _keep_what_she_learned

    # A record written since (a game she played) is what she carries on from; otherwise the rehearsal she has in hand,
    # with the positions it gathered this sitting, is.
    if _held(name, written) is None:
        return None
    kept, rehearsal = _HELD["kept"], _HELD["rehearsal"]
    family = kept["rules"].family()
    if not any(kind.steps for kind in family.kinds.values()):
        return None
    # Weights belong to the game they were fitted in, between games as in one: where the kinds it begins with, or
    # which of them it keeps safe, are not what they were, practice begins again as a game would
    # (playing_pieces_by_kind._Rehearsing.fitted_to). LIVE 29 November 2026 her king was held royal again, and practice
    # would have gone on with weights fitted where a king could be taken.
    from core.agency.playing_pieces_by_kind import _Rehearsing

    rehearsal = _Rehearsing(rehearsal).fitted_to(family)
    began = time.monotonic()
    rehearsal = rehearse(family, family.the_start(), rehearsal, seed=int(time.time()) % 100_000,
                         endings=kept.get("endings"))
    if rehearsal.proof_labels_last_round:
        rehearsal.last["verified_outcome_labels"] = rehearsal.proof_labels_last_round
    _HELD["round_s"] = time.monotonic() - began
    _HELD["rehearsal"] = rehearsal
    if _PLAYING:
        # A game begun while the round ran owns her record of the board, and writes it when it ends: the round is not
        # written over it. LIVE 22 November 2026 a round begun before game 18 was asked for finished while she was
        # getting to the board.
        logger.info("practised %s between games, a round not kept: a game began while it ran", name)
        return rehearsal.last
    _keep_what_she_learned(kept.get("app") or name, kept["looks"], kept["rules"], rehearsal, kept.get("went_wrong"))
    # What she just wrote is what she holds: it is not read back as a game's.
    held = _the_board_she_last_played()
    if held is not None and held[0] == name:
        _HELD["written"] = held[1]
    logger.info("practised %s between games, a round in %.0f s: %s", name, time.monotonic() - began, rehearsal.last)
    return rehearsal.last


#: How long nobody must have touched the machine before she takes its screen for a practice game: longer than one of
#: her games against the world's other player takes, so a person who stepped away does not come back to find one
#: under way, nor is met by one started as they sit down.
AWAY_FOR_S = 900.0
#: The longest a practice game is given, start to end: within the lease Bryan's standing yes to it gives a call
#: (core/executive/standing_authority.py, aura.practice-games, 900 s), with time to spare for its end.
A_PRACTICE_GAME_S = 840.0
#: Whether she has said that no standing grant lets her play a practice game now, so it is said once until one does.
_SAID_NO_GRANT: list[bool] = [False]
PRACTICE_ORIGIN = "her_practice"


def _the_call(app: str, setting: int, *, resume: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """The call to her capability engine that plays a practice game in ``app`` at ``setting``, and its context; where
    ``resume``, the game of her practice kept there is gone on with."""
    import json

    from core.agency.where_her_results_vary import THEIR_STRENGTH

    goal = f"Play a game against the other player, with {THEIR_STRENGTH} set to {setting}."
    target = {"goal": goal, "success_when": "the game has ended", "target_app": app,
              "max_seconds": A_PRACTICE_GAME_S, "narrate": False}
    if resume:
        target["resume"] = True
    context = {"origin": PRACTICE_ORIGIN, "source": PRACTICE_ORIGIN,
               "objective": "a practice game against the world's other player where her results vary"}
    return {"action": "pursue_on_screen", "target": json.dumps(target)}, context


def _a_grant_would_lease(app: str, setting: int, *, resume: bool = False) -> bool:
    """Whether a standing grant would lease the game now, nothing issued or spent; said once when none would.

    A game asked for when none would is begun, and her will refuses it as wanting Bryan's confirmation. LIVE 28
    November 2026 the practice grant's day of 24 games was spent by 03:42 on games stopped at 45 s, and the 25 asked
    for after it were each refused so, with nothing in her log to say the day's games were spent.
    """
    from core.executive.standing_authority import get_standing_authority_manager

    params, _context = _the_call(app, setting, resume=resume)
    if get_standing_authority_manager().grant_that_would_lease("computer_use", params, origin=PRACTICE_ORIGIN):
        _SAID_NO_GRANT[0] = False
        return True
    if not _SAID_NO_GRANT[0]:
        logger.info("no standing grant lets her play a practice game in %s now; it waits for one", app)
        _SAID_NO_GRANT[0] = True
    return False


def nobody_at_the_machine() -> bool:
    """Whether nobody has touched the machine for AWAY_FOR_S: what a practice game waits for, here and in the
    standing yes that lets it take the desktop (core/executive/her_own_passes.py)."""
    from core.capabilities import window_server

    return window_server.seconds_since_someone_touched_it() >= AWAY_FOR_S


def _a_practice_game_due(board: tuple[str, tuple[int, int]]) -> tuple[str, str, int] | None:
    """The board, its application and the setting of the other player's strength a practice game is to be played at,
    where one is due: nobody has touched the machine for AWAY_FOR_S, its screen is not locked, and a game there would
    show her something her last did not (_a_game_would_show_something), or one is kept to go on with
    (core/agency/where_her_results_vary.py)."""
    from core.agency.where_her_results_vary import the_setting_to_play
    from core.perception import ambient_presence
    from core.runtime.proof_policy import proof_run_active

    # A run of tests or proofs never takes the screen of the machine it runs on.
    if proof_run_active() or not nobody_at_the_machine():
        return None
    # Nobody at the machine is when its screen locks, and a locked screen has nothing on it to play. LIVE 29 November
    # 2026 a practice game began on a locked screen, waited 14 minutes to be able to look, came to nothing, and spent
    # one of the day's games of the grant.
    if ambient_presence.the_screen_is_locked():
        _waits("the screen is locked")
        return None
    # Nor is a screen she may not read for anything else that passes on its own. LIVE 8 December 2026 four practice
    # games overnight each waited their 14 minutes to look while something private was on the screen, and came to
    # nothing; the rounds that need no screen went on between them.
    if why := ambient_presence.why_the_screen_cannot_be_read():
        _waits(f"the screen may not be read ({why})")
        return None
    name, written = board
    if _held(name, written) is None:
        return None
    kept, rehearsal = _HELD["kept"], _HELD["rehearsal"]
    app = str(kept.get("app") or "")
    if not app:
        return None
    setting = _the_kept_games_setting(app)
    # Asked as the call will be made: a game gone on with is the game it was (Bryan, 15 December 2026).
    resume = setting is not None
    if setting is None:
        if not _a_game_would_show_something(name, rehearsal):
            return None
        setting = the_setting_to_play(rehearsal)
    if not _a_grant_would_lease(app, setting, resume=resume):
        return None
    return name, app, setting


def _a_game_would_show_something(name: str, rehearsal: Any) -> bool:
    """Whether a whole game against the other player at the board kept as ``name`` would show her something her last
    game there did not: where her results there have not yet been seen on both sides of even, a game is what finds
    where they are; otherwise her play has to have changed since her last game by one of her turns in a game or more
    (core/cognition/where_practice_pays.py)."""
    from core.agency.where_her_results_vary import Ladder

    if not Ladder.from_dict(getattr(rehearsal, "results_vary", None) or {}).varies():
        return True
    changed = float(_where_it_pays(name).since_a_game)
    if changed < 1.0:
        _waits(f"her play has changed by {changed:.2f} of a turn since her last game, and a game shows nothing new "
               "before it has changed by one")
        return False
    return True


def _the_kept_games_setting(app: str) -> int | None:
    """The setting of the other player's strength a game of her practice kept in ``app`` was begun at, where one is
    kept there to go on with; None where none is, or it was begun at none she set or read."""
    from core.skills.screen_pursuit_board_of_pieces import a_practice_game_kept

    at = _the_strength_it_was_at(a_practice_game_kept(app) or {})
    return None if at is None else int(at)


def _the_strength_it_was_at(game: dict[str, Any]) -> float | None:
    """The other player's strength ``game`` was played at: what she set it to, or where she set nothing, what the form
    it began from showed. None where neither is known.

    LIVE 7 to 13 December 2026 no press of hers set it, and no game of her practice against the world's other player
    was counted at any strength, though each had one."""
    from core.agency.where_her_results_vary import the_strength_in

    return the_strength_in(game.get("settings_set"), game.get("settings_played_at"), game.get("settings_shown"))


async def _a_practice_game(name: str, app: str, setting: int) -> dict[str, Any] | None:
    """A game against the world's other player at ``setting`` of its strength, its points kept where her results vary
    and against any keep of her practice on trial there. What came of it."""
    from core.agency.where_her_results_vary import POINTS, came_from_a_game
    from core.container import ServiceContainer
    from core.skills.screen_pursuit_a_setting import FOR_HER_PRACTICE
    from core.skills.screen_pursuit_board_of_pieces import (
        _keep_what_she_learned,
        a_practice_game_kept,
        let_a_practice_game_go,
    )

    # A game of hers kept in it at the end of her last practice game is gone on with, rather than begun again: it was
    # kept so as not to be hurried to that end (core/skills/screen_pursuit_board_of_pieces.py).
    kept = await asyncio.to_thread(a_practice_game_kept, app)
    params, context = _the_call(app, setting, resume=kept is not None)
    # Her hands on the desktop act through her capability engine, where her will decides on them and they run under
    # its lease, as every other act of hers on the desktop does. LIVE 27 November 2026 the first practice game called
    # the pursuit itself, and its first click was refused as "called outside governed context".
    engine = ServiceContainer.get("capability_engine", default=None)
    if engine is None:
        logger.info("a practice game in %s not begun: no capability engine to act through", app)
        return None
    if kept is None:
        logger.info("a practice game in %s, to be at %s of the other player's strength", app, setting)
        # What it plays is how she plays now: what changes after it is counted toward the next.
        pays = _where_it_pays(name)
        pays.a_game_begun()
        await asyncio.to_thread(_keep_where_it_pays, name, pays)
    else:
        at = _the_strength_it_was_at(kept)
        logger.info("her practice game kept in %s gone on with, the other player's strength %s", app,
                    "not known" if at is None else at)
    # What this game changes in the application is put back for the next game she is asked to play there.
    marked = FOR_HER_PRACTICE.set(True)
    try:
        result = await engine.execute("computer_use", params, context)
    finally:
        FOR_HER_PRACTICE.reset(marked)
    result = dict(result or {}) if isinstance(result, dict) else {}
    if "handed_over" not in result and isinstance(result.get("result"), dict):
        result = dict(result["result"])
    played = result.get("handed_over") or {}
    if kept is not None and played.get("ended") == "resume unavailable":
        # Nothing of the kept game was there to go on with: it is let go, and her next practice game begins afresh.
        logger.info("the practice game kept in %s could not be gone on with; it is let go", app)
        await asyncio.to_thread(let_a_practice_game_go, app)
        return None
    if played.get("ended") == "out of time" and not played.get("on_a_clock", True):
        logger.info("a practice game in %s kept at the end of her time, %s moves in, to go on with in her next", app,
                    played.get("moves"))
        return None
    points = POINTS.get(str(played.get("ended") or ""))
    at = _the_strength_it_was_at(played)
    if points is None or at is None:
        logger.info("a practice game in %s not counted at a strength: ended %r, the other player's strength %s", app,
                    played.get("ended"), "not known" if at is None else at)
        return None
    # The game wrote her record as it ended: what it wrote is carried on from. Read and written in a thread: this runs
    # on her event loop, and LIVE 1 December 2026 the write fsynced there, which every task waited on.
    held = await asyncio.to_thread(_written_now, name)
    if held is None or await asyncio.to_thread(_held, name, held) is None:
        return None
    kept, rehearsal = _HELD["kept"], _HELD["rehearsal"]
    said = came_from_a_game(rehearsal, at, points)
    await asyncio.to_thread(_keep_what_she_learned, kept.get("app") or name, kept["looks"], kept["rules"], rehearsal,
                            kept.get("went_wrong"))
    last = await asyncio.to_thread(_the_board_she_last_played)
    if last is not None and last[0] == name:
        _HELD["written"] = last[1]
    logger.info("a practice game in %s at %s: %s%s", app, at, points, f"; the keep on trial: {said}" if said else "")
    return {"practice game": at, "points": points, "trial": said}


def _written_now(name: str) -> tuple[int, int] | None:
    held = _the_board_she_last_played()
    return held[1] if held is not None and held[0] == name else None


async def _practise(board: tuple[str, tuple[int, int]]) -> Any:
    """A practice game where one is due, or else a round of rehearsal. Whether one is due is read in a thread: it reads
    her record of the board back whole when it was written since. LIVE 5 December 2026 at 14:35 UTC that read held her
    event loop 5.4 s, from the metabolic coordinator's pacing tick.

    Each practice is an undertaking of its own, so it opens its own record of what it read: a page read by her
    curiosity elsewhere does not refuse the moves of her game."""
    from core.security.content_provenance import turn_scope

    with turn_scope():
        return await _practise_in_turn(board)


@dataclass(frozen=True)
class _Played:
    """A practice game against the other player, played where one was due: what came of it."""

    came: dict[str, Any] | None


async def _practise_in_turn(board: tuple[str, tuple[int, int]]) -> Any:
    game = await asyncio.to_thread(_a_practice_game_due, board)
    if game is not None:
        return _Played(await _a_practice_game(*game))
    return await asyncio.to_thread(_one_round, *board)


def _why_not_now() -> str:
    """Why a round of practice may not begin now; "" where it may: a game of hers is being played, she is stopping,
    a round begun before is still going, the machine runs off its battery, or allostasis holds heavy work off
    (core/autonomic/allostasis.py). LIVE 13 December 2026 rounds that followed one another went on while allostasis
    was protecting her memory."""
    if _called_away():
        return "a game of hers is being played, or she is stopping"
    if _ROUND_CLAIMED:
        return "a round of practice begun before is still going"
    if not _on_mains():
        return "the machine is on its battery"
    from core.container import ServiceContainer

    allostasis = ServiceContainer.get("allostasis_engine", default=None)
    if allostasis is None:
        return ""
    try:
        deferred, why = allostasis.should_defer_heavy_work()
    # not a failure: where her allostasis cannot say, it holds nothing off.
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return ""
    return f"allostasis holds heavy work off ({why})" if deferred else ""


def practice_she_could_do() -> list[Any]:
    """A turn of practice at each board she keeps a record of, as something she could do on her own time
    (core/agency/her_own_time.py): whether she takes one, and where, is hers to choose by what turns of practice came
    to before. Each says what is known of it before it is done: what her rounds there have paid a round of late, and
    how far her play has changed since her last game there toward a game being worth playing. None while a round could
    not begin."""
    from core.agency.what_she_could_do import GOING_ON_S
    from core.agency.what_she_does_next import Option

    if _why_not_now():
        return []
    asked = the_asked_stretch()
    out = []
    for name, _written in the_boards_she_keeps():
        pays = _where_it_pays(name)
        owed = asked is not None and asked.board == name
        out.append(Option(f"practise:{name}", "practise", f"practise at the board she keeps as {name}",
                          f"somebody asked her to practise there until {time.strftime('%H:%M', time.localtime(asked.until))}"
                          if owed and asked is not None else "her practice there changes what she will do",
                          cost_s=GOING_ON_S, owed=owed,
                          known={"paying": pays.paying(), "changed": min(1.0, float(pays.since_a_game))},
                          does=lambda name=name: a_turn_of_practice(name)))
    return out


async def a_turn_of_practice(name: str) -> Any:
    """A turn of practice at the board kept as ``name``: rounds one after another, each of the kind that may yet pay
    most for its time, for as long as a turn at going on with something she makes takes, or until a round finds
    nothing to do; or a practice game where one is due, which is the turn. What came of it is how far it changed what
    she will do (core/cognition/where_practice_pays.py), all of it where that is one of her turns in a game or more; a
    turn whose rounds wait on a test still to come has advanced and come to nothing yet, for the turn that decides the
    test is paid what it comes to. A game came to all it set out to where it was played to its end and counted."""
    from core.agency.what_she_could_do import GOING_ON_S
    from core.agency.what_she_does_next import CameOf

    began = monotonic_time()
    pays = _where_it_pays(name)
    changed_before, waiting_before = float(pays.since_a_game), sum(pays.waiting.values())
    rounds = 0
    # A turn taken while somebody's stretch here stands is theirs, and ends with it.
    asked = the_asked_stretch()
    lasts = min(GOING_ON_S, asked.until - time.time()) if asked is not None and asked.board == name else GOING_ON_S
    while monotonic_time() - began < lasts:
        if why := _why_not_now():
            _waits(why)
            break
        written = dict(the_boards_she_keeps()).get(name)
        if written is None:
            break
        did = await _practise((name, written))
        if isinstance(did, _Played):
            played = did.came
            return CameOf(got=1.0 if played else 0.0, advanced=played is None, seconds=monotonic_time() - began,
                          what="a game against the other player, counted" if played else "a game not counted")
        if did is None:
            break
        rounds += 1
    changed = max(0.0, float(pays.since_a_game) - changed_before)
    gathered = sum(pays.waiting.values()) > waiting_before
    return CameOf(got=min(1.0, changed), advanced=gathered, seconds=monotonic_time() - began,
                  what=f"{rounds} rounds of practice, which changed {changed:.2f} of her turns in a game")
