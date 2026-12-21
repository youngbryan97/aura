"""Durable continuation of a game on the same observed desktop surface."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.agency.her_judgement_as_it_goes import HerJudgement
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.in_the_middle_of_something import keep_the_undertaking
from core.agency.pieces_by_their_kind import Move, Position
from core.agency.playing_pieces_by_kind import PLAYING, BoardSession, Seat, _Game
from core.agency.searching_by_kind import _position_data
from core.agency.thinking_on_their_time import WhatTheyAnsweredWhere
from core.agency.what_she_did import WhatSheDid
from core.agency.what_the_game_showed import WhatTheGameShowed
from core.cognition.how_far_her_judgement_holds import HowFarItHolds
from core.cognition.the_furthest_she_has_got import WhatFailedWhere
from core.governance_context import local_internal_governed_scope
from core.perception.pieces_by_their_look import Lattice, Looks
from core.runtime.atomic_writer import AtomicWriteError, read_json_envelope
from core.runtime.state_ownership import state_root
from core.state.where_checkpoints_are_kept import (
    AKeptCheckpoint,
    ATrigger,
    InJson,
    WhatCameBackIsNotWhatWentIn,
)

from .the_words_shown_while_a_game_goes_on import TheWordsShownWhileItGoesOn

logger = logging.getLogger("Aura.ScreenPursuit.RetainedBoardSession")
_SCHEMA = "retained_board_session"
_VERSION = 1


@dataclass
class WindowGame:
    owner: tuple[int, int]
    seat: Seat
    session: BoardSession
    opening_words: str = ""
    turn_weights: list[float] = field(default_factory=list)
    #: What the game was begun for, kept with it: the application it was begun in, whether it was a game of her own
    #: practice, and the settings set for it. A practice game kept at the end of its time goes on in her next one, and
    #: what it comes to counts at the settings it was begun at.
    kept_for: dict[str, Any] = field(default_factory=dict)
    #: What the window has shown while the game went on, which is no word of how it ended.
    words: TheWordsShownWhileItGoesOn = field(default_factory=TheWordsShownWhileItGoesOn)
    process_started: float | None = None


def _path(app_key: str) -> Path:
    digest = hashlib.sha256(app_key.encode()).hexdigest()
    return state_root() / "state" / "board_sessions" / f"{digest}.checkpoint.json"


def _tuples(value: Any) -> Any:
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


def _position(data: dict[str, Any], *, seen: tuple = ()) -> Position:
    return Position(cells={(r, c): (side, kind) for r, c, side, kind in data["cells"]},
                    turn=data["turn"], unmoved=frozenset(map(tuple, data["unmoved"])),
                    passable=_tuples(data["passable"]), count=data["count"], seen=seen)


def _move(data: dict[str, Any] | None) -> Move | None:
    return None if data is None else Move(**{key: _tuples(value) for key, value in data.items()})


def _record(playing: WindowGame) -> dict[str, Any]:
    seat, session = playing.seat, playing.session
    game = session.game
    pending = session.pending
    shown = game.learned.shown
    return {
        "opening_words": playing.opening_words,
        "words": playing.words.as_memory(),
        "turn_weights": getattr(playing, "turn_weights", []),
        "kept_for": dict(getattr(playing, "kept_for", {}) or {}),
        "lattice": asdict(seat.lattice),
        "measured_on": list(seat.measured_on) if seat.measured_on is not None else None,
        "side": seat.her_seen_side,
        "looks": seat.looks.as_memory(),
        "learned": game.learned.as_memory(),
        "shown": shown.as_bytes().decode() if shown is not None else None,
        "position": _position_data(game.believed),
        "seen": game.believed.seen,
        "earlier": [_position_data(position) for position in game.earlier],
        "last_followed": asdict(game.last_followed) if game.last_followed is not None else None,
        "becoming": game.becoming,
        "instance": game.instance,
        "first_is_hers": game.first_is_hers,
        "made": game.made,
        "theirs": game.theirs,
        "played": game.played,
        "acts": game.did.acts,
        "pending": [asdict(pending[0]), pending[1]] if pending is not None else None,
        "confirmed_move": asdict(session.confirmed_move) if session.confirmed_move is not None else None,
        "judged": game.judged,
        "judgement": HerJudgement.as_memory(game.judgement) if game.judgement is not None else None,
        "judged_position": getattr(game, "judged_position", ""),
        "undertaking": getattr(session, "undertaking", {}) or keep_the_undertaking(PLAYING, game.instance),
        "held": game.held.as_memory(),
        "went_wrong": game.went_wrong.as_memory(),
        "they_answered": json.loads(game.they_answered.as_bytes()),
        "they_went": [[start, end, n] for (start, end), n in game.they_went.items()],
        "their_areas": game.their_areas,
        "answers_s": game.answers_s,
        "longest_answer_s": game.longest_answer_s,
        "foreseen": game.foreseen,
        "foreseeable": game.foreseeable,
        "chance_was": game.chance_was,
        "their_last": game.their_last,
    }


def _restore(data: dict[str, Any], owner: tuple[int, int]) -> WindowGame | None:
    learned = HowThePiecesMove.from_memory(data["learned"])
    lattice = Lattice(**data["lattice"])
    looks = Looks.from_memory(data["looks"])
    if learned is None or (learned.rows, learned.columns) != (lattice.rows, lattice.columns) or not looks.kinds:
        return None
    shown = data["shown"]
    learned.shown = WhatTheGameShowed.from_bytes(shown.encode() if shown is not None else None)
    seat = Seat(lattice, looks, data["side"], lattice.rows, lattice.columns, dict(learned.start),
                measured_on=_tuples(data.get("measured_on")))
    game = _Game(
        learned=learned, believed=_position(data["position"], seen=_tuples(data["seen"])),
        earlier=[_position(position) for position in data["earlier"]], last_followed=_move(data["last_followed"]),
        becoming=_tuples(data["becoming"]), instance=data["instance"], first_is_hers=data["first_is_hers"],
        made=data["made"], theirs=data["theirs"], played=data["played"], did=WhatSheDid(data["acts"]),
        judged=[tuple(item) for item in data["judged"]], held=HowFarItHolds.from_memory(data["held"]),
        judged_position=data.get("judged_position", ""),
        went_wrong=WhatFailedWhere.from_memory(data["went_wrong"]),
        they_answered=WhatTheyAnsweredWhere(data["they_answered"]),
        they_went={(tuple(start), tuple(end)): n for start, end, n in data["they_went"]},
        their_areas=data["their_areas"], answers_s=data["answers_s"], longest_answer_s=data["longest_answer_s"],
        foreseen=data["foreseen"], foreseeable=data["foreseeable"], chance_was=data["chance_was"],
        their_last=data["their_last"],
    )
    pending = data["pending"]
    if data.get("judgement") is not None:
        game.judgement = HerJudgement.from_memory(PLAYING, game.instance, data["judgement"])
    confirmed = _move(data["confirmed_move"])
    if confirmed is not None:
        game.follow(confirmed)
    session = BoardSession(game=game, undertaking=data.get("undertaking") or {})
    if pending is not None:
        move, act = _move(pending[0]), pending[1]
        if move is None or not 0 <= act < len(game.did.acts) or confirmed is not None:
            return None
        session.pending = (move, act)
    return WindowGame(owner, seat, session, data["opening_words"], list(data.get("turn_weights", [])),
                      dict(data.get("kept_for") or {}), TheWordsShownWhileItGoesOn.from_memory(data.get("words")))


def load(app_key: str, owner: tuple[int, int], process_started: float) -> WindowGame | None:
    try:
        path = _path(app_key)
        if path.exists():
            held = InJson(path).get(_SCHEMA)
            if held is None or held.state["version"] != _VERSION:
                return None
            payload = held.state
        else:
            # A running game can have a checkpoint from before this store used the shared checkpoint provider.
            legacy = read_json_envelope(path.with_suffix("").with_suffix(".json"))
            if legacy["schema"] != _SCHEMA or legacy["schema_version"] != _VERSION:
                return None
            payload = legacy["payload"]
        if payload["owner"] != [*owner, process_started] or payload["game"] is None:
            return None
        game = _restore(payload["game"], owner)
        if game is not None:
            game.process_started = process_started
        return game
    except FileNotFoundError:
        return None
    except (AtomicWriteError, WhatCameBackIsNotWhatWentIn, AttributeError, IndexError,
            KeyError, OSError, TypeError, ValueError) as exc:
        logger.warning("could not recover the board session for %s: %s", app_key, exc)
        return None


def _write(app_key: str, owner: tuple[int, int], process_started: float, playing: WindowGame | None) -> None:
    payload = {"version": _VERSION, "owner": [*owner, process_started],
               "game": None if playing is None else _record(playing)}
    source = "retained_board_session.save"
    with local_internal_governed_scope(source, constraints={"application": app_key}):
        InJson(_path(app_key)).put(AKeptCheckpoint.of(_SCHEMA, payload, trigger=ATrigger.TOOL_RAN))


def kept_for(app_key: str) -> tuple[tuple[int, int], dict[str, Any]] | None:
    """The window the game kept for ``app_key`` was played in, and what it was begun for (``WindowGame.kept_for``),
    read without that window: None where no game is kept there or it could not be read."""
    held = _the_game_kept_for(app_key)
    return None if held is None else (held[0], dict(held[1].get("kept_for") or {}))


def what_its_window_said(app_key: str) -> str:
    """What the window said of the game kept for ``app_key`` as it began: who plays, how strong, on what clock. "" where
    no game is kept there."""
    held = _the_game_kept_for(app_key)
    return "" if held is None else str(held[1].get("opening_words") or "")


def _the_game_kept_for(app_key: str) -> tuple[tuple[int, int], dict[str, Any]] | None:
    try:
        path = _path(app_key)
        if not path.exists():
            return None
        held = InJson(path).get(_SCHEMA)
        if held is None or held.state.get("version") != _VERSION or not isinstance(held.state.get("game"), dict):
            return None
        pid, number = held.state["owner"][:2]
        return (int(pid), int(number)), held.state["game"]
    except (AtomicWriteError, WhatCameBackIsNotWhatWentIn, AttributeError, IndexError, KeyError, OSError, TypeError,
            ValueError) as exc:
        logger.info("the board session kept for %s was not read: %s", app_key, exc)
        return None


def let_go(app_key: str) -> None:
    """The game kept for ``app_key`` let go, whatever window it was kept for. Blocks; run it in a thread."""
    _write(app_key, (0, 0), 0.0, None)


async def save(app_key: str, owner: tuple[int, int], process_started: float, playing: WindowGame | None) -> None:
    # A cancelled turn must finish its in-flight write before releasing the surface to another turn.
    write = asyncio.create_task(asyncio.to_thread(_write, app_key, owner, process_started, playing))
    try:
        await asyncio.shield(write)
    except asyncio.CancelledError:
        await write
        raise
