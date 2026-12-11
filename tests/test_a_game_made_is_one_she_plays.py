"""A game she made is one her own player plays by the same rules, and a game she holds as her player does is one she can make.

Each course is played at random by the board engine in a page (core/making/pieces/game.js), and at every position the moves
it allows are the moves her player allows (core/agency/pieces_by_their_kind.py) in the same position, read through
core/agency/a_game_made_and_played.py. A move that takes again is one move to her player and a hop at a time to the engine:
its first hop is what is compared.
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from core.agency import pieces_by_their_kind as rules
from core.agency.a_game_made_and_played import course_of, family_of, position_of
from core.making import pieces

MAN = {"name": "man", "moves": [{"how": "step", "dirs": "forward diagonal", "to": "empty"},
                                {"how": "hop", "dirs": "forward diagonal", "again": True}], "becomes": "king"}
KING = {"name": "king", "moves": [{"how": "step", "dirs": "diagonal", "to": "empty"}, {"how": "hop", "dirs": "diagonal", "again": True}]}
COURSES: dict[str, dict[str, Any]] = {
    "men that jump and are crowned": {
        "columns": 8, "rows": 8, "kinds": [MAN, KING], "must_take": True, "start": [{"kind": "man", "side": "both", "rows": 3, "squares": "dark"}],
        "ends": [{"when": "left", "n": 0, "then": "loses"}, {"when": "no moves", "then": "loses"}]},
    "a race to the far row": {
        "columns": 6, "rows": 6, "kinds": [{"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"},
                                                                      {"how": "step", "dirs": "forward diagonal", "to": "either"}]}],
        "start": [{"kind": "pawn", "side": "both", "rows": 2}], "ends": [{"when": "reach", "then": "wins"}, {"when": "no moves", "then": "loses"}]},
    "a royal piece, riders and leapers": {
        "columns": 6, "rows": 6, "kinds": [{"name": "king", "royal": True, "moves": [{"how": "step", "dirs": "all"}]},
                                           {"name": "rook", "moves": [{"how": "slide", "dirs": "orthogonal"}]},
                                           {"name": "knight", "moves": [{"how": "leap", "by": [1, 2]}]},
                                           {"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "empty"},
                                                                      {"how": "step", "dirs": "forward", "n": 2, "to": "empty", "first": True},
                                                                      {"how": "step", "dirs": "forward diagonal", "to": "rival"}], "becomes": "rook"}],
        "start": [{"kind": "king", "side": "both", "at": [[3, 0]]}, {"kind": "rook", "side": "both", "at": [[0, 0], [5, 0]]},
                  {"kind": "knight", "side": "both", "at": [[1, 0]]}, {"kind": "pawn", "side": "both", "rows": 0, "at": [[c, 1] for c in range(6)]}],
        "ends": [{"when": "no moves", "then": "loses", "safe": "draws"}]},
}


def _played(course: dict[str, Any], lines: int, plies: int) -> list[dict[str, Any]]:
    """Every position the engine came to, playing ``course`` at random: its board, whose turn, and the moves it allows."""
    api = pytest.importorskip("playwright.async_api")
    script = ("(args) => { let seed = 1; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };"
              "const W = 960, H = 600, play = () => {}; " + pieces.bundle(["game"]) + """
      const [course, lines, plies] = args, seen = [];
      for (let l = 0; l < lines; l++) { seed = 7 + l * 101; let s = game.begin(course);
        for (let i = 0; i < plies && !s.ended; i++) {
          const ms = game.moves(s);
          if (!s.chain) seen.push({ cells: s.cells.map((row) => row.map((p) => (p ? { k: p.k, side: p.side, moved: p.moved } : null))), turn: s.turn,
                                     moves: ms.filter((m) => m.from).map((m) => [m.from, m.to]), peak: s.peak });
          if (!ms.length) break;
          s = game.play(s, ms[Math.floor(rnd() * ms.length)]); game.ends(s); }
        if (s.ended) seen.push({ cells: s.cells.map((row) => row.map((p) => (p ? { k: p.k, side: p.side, moved: p.moved } : null))), turn: s.turn,
                                 moves: [], ended: true, winner: s.ended.winner, held: game.conditions(s).map((c) => c.holds), peak: s.peak }); }
      return seen; }""")

    async def run() -> list[dict[str, Any]]:
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                page = await browser.new_page()
                return await page.evaluate(script, [course, lines, plies])
            finally:
                await browser.close()

    return asyncio.run(run())


@pytest.mark.parametrize("name", list(COURSES))
def test_her_player_allows_the_moves_the_engine_allows(name):
    course = COURSES[name]
    family, gaps = family_of(course)
    assert family is not None and not gaps, gaps
    seen = _played(course, lines=6, plies=60)
    assert len(seen) > 100
    rows = family.rows
    differ = []
    for at in seen:
        if at.get("ended"):
            continue
        position = position_of(family, at["cells"], at["turn"])
        hers = {(m.start, m.via[0] if m.via else m.end) for m in rules.moves(family, position)}
        engine = {((rows - 1 - f[1], f[0]), (rows - 1 - t[1], t[0])) for f, t in at["moves"]}
        if hers != engine:
            differ.append((sorted(hers - engine)[:3], sorted(engine - hers)[:3]))
    assert not differ, f"{len(differ)} of {len(seen)} positions differ, first (hers only, engine only): {differ[:2]}"


def test_a_game_she_holds_as_her_player_does_is_made_as_it_is_held():
    for course in COURSES.values():
        family, _gaps = family_of(course)
        again, gaps = course_of(family)
        back, _ = family_of(again)
        assert not gaps and back.kinds == family.kinds and back.start == family.start, (gaps, course)


def test_what_one_has_no_way_to_say_is_named():
    hopping = {"columns": 8, "rows": 8, "kinds": [{"name": "piece", "moves": [{"how": "step", "dirs": "all", "to": "empty"},
                                                                              {"how": "hop", "dirs": "all", "over": "any", "again": True, "takes": False}]}],
               "start": [{"kind": "piece", "side": "both", "rows": 2}], "ends": [{"when": "reach", "n": "all", "at": "rival's start", "then": "wins"}]}
    family, gaps = family_of(hopping)
    assert family is not None and any("jumps over any piece and takes nothing" in g for g in gaps)
    assert any(g.startswith("it ends reach") for g in gaps) and any("passes its turn" in g for g in gaps)
    putting = {"columns": 3, "rows": 3, "kinds": [{"name": "piece"}], "adds": [{"kind": "piece"}], "ends": [{"when": "line", "n": 3, "then": "wins"}]}
    assert family_of(putting)[0] is None


def test_her_player_plays_a_game_she_made_and_says_what_came_of_it():
    from core.agency.playing_what_she_made import played_by_her
    from core.making.played_by_her import results_of

    course = COURSES["a race to the far row"]
    test = played_by_her(course, seconds=0.0, rounds=1)
    assert len(test.games) == 3 and not test.gaps
    found = {r.name: r for r in results_of(test, course)}
    assert found["it can be lost or won"].ok, found["it can be lost or won"].why
    assert found["how it is played changes how it goes"].ok and "came to 2 of 2 games" in found["how it is played changes how it goes"].why
    assert "ended by a piece on the far side: wins" in found["each way it says it ends can come about"].why


def test_a_game_that_plays_itself_is_said_to_have_nothing_to_play_for():
    """One piece each that can only step forward, first to the far row wins: who moves first decides it, whatever is played."""
    from core.agency.playing_what_she_made import played_by_her
    from core.making.played_by_her import results_of

    course = {"columns": 3, "rows": 5, "kinds": [{"name": "runner", "moves": [{"how": "step", "dirs": "forward", "to": "empty"}]}],
              "start": [{"kind": "runner", "side": 0, "at": [[0, 0]]}, {"kind": "runner", "side": 1, "at": [[0, 0]]}],
              "ends": [{"when": "reach", "then": "wins"}, {"when": "no moves", "then": "loses"}]}
    found = {r.name: r for r in results_of(played_by_her(course, seconds=0.0, rounds=1), course)}
    played_well = found["how it is played changes how it goes"]
    assert not played_well.ok and "nothing to play for" in played_well.why, played_well.why


def test_a_game_her_player_cannot_hold_is_left_to_the_page():
    from core.agency.playing_what_she_made import played_by_her
    from core.making.played_by_her import results_of

    hopping = {"columns": 8, "rows": 8, "kinds": [{"name": "piece", "moves": [{"how": "hop", "dirs": "all", "over": "any", "takes": False}]}],
               "start": [{"kind": "piece", "side": "both", "rows": 2}], "ends": [{"when": "reach", "n": "all", "at": "rival's start", "then": "wins"}]}
    test = played_by_her(hopping, seconds=0.0)
    assert not test.games and test.gaps and results_of(test, hopping) == []


def test_an_end_is_said_in_the_same_words_as_the_board_engine_says_it():
    from core.making.played_by_her import end_said

    ends = [{"when": "line", "n": 4, "then": "wins"}, {"when": "no moves", "then": "loses"}, {"when": "taken", "kind": "king", "then": "loses"},
            {"when": "left", "n": 2, "then": "loses"}, {"when": "full", "then": "most"}, {"when": "reach", "then": "wins"},
            {"when": "reach", "n": "all", "at": "rival's start", "then": "wins"}, {"when": "reach", "n": 3, "kind": "man", "at": {"rows": 2}},
            {"when": "reach", "at": [[0, 0]], "then": "draws"}, {"when": "holds", "said": "a sum of ten", "then": "wins"},
            {"when": "count", "n": 100, "then": "draws"}, {"when": "repeats", "n": 3, "then": "draws"}]
    api = pytest.importorskip("playwright.async_api")

    async def run() -> list[str]:
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                page = await browser.new_page()
                return await page.evaluate("(ends) => { const W = 960, H = 600, play = () => {}; " + pieces.bundle(["game"])
                                           + " return ends.map((e) => game.said(e)); }", ends)
            finally:
                await browser.close()

    assert [end_said(e) for e in ends] == asyncio.run(run())


def test_she_plays_a_game_as_long_as_the_page_plays_it_well():
    from pathlib import Path

    from core.making.played_by_her import SECONDS

    frame = (Path(pieces.__file__).parent / "frame.js").read_text(encoding="utf-8")
    assert f"PLAY_MS = {round(SECONDS * 1000)}" in frame


def test_an_end_written_as_a_floor_term_ends_her_games_where_it_ends_the_page_s():
    """An end the board engine has no form for is written as a term of her floor, and the page runs it on the board as each
    side sees it (core/making/pieces/floor.js). Her player's games run the same term on the same reading, in Python."""
    from core.agency.a_game_made_and_played import ends_written_as_terms
    from core.agency.playing_what_she_made import _held_apart, played_by_her
    from core.cognition.the_floor_she_stands_on import (
        BELOW,
        FST,
        IF,
        ISPAIR,
        SND,
        A,
        L,
        N,
        V,
        Y,
        build,
        written_down,
    )

    last = Y("me", L("xs", IF(ISPAIR(SND(V("xs"))), A(V("me"), SND(V("xs"))), FST(V("xs")))))
    any_of_mine = Y("me", L("xs", IF(ISPAIR(V("xs")), IF(BELOW(N(0), FST(V("xs"))), N(1), A(V("me"), SND(V("xs")))), N(0))))
    arrived = build(A(any_of_mine, A(last, V("now"))), ("first", "now"))  # the one given first is #0, the innermost name
    runner = {"name": "runner", "moves": [{"how": "step", "dirs": "forward", "to": "empty"}, {"how": "step", "dirs": "sideways", "to": "empty"}]}
    course = {"columns": 3, "rows": 5, "kinds": [runner], "start": [{"kind": "runner", "side": 0, "at": [[0, 0]]}, {"kind": "runner", "side": 1, "at": [[2, 0]]}],
              "ends": [{"when": "holds", "term": written_down(arrived), "said": "a piece on the far row", "then": "wins"}, {"when": "no moves", "then": "loses"}]}
    family, gaps = family_of(course, apart=True)
    assert not gaps and len(ends_written_as_terms(course)) == 1
    assert family_of(course)[1], "without being told apart, an end written as a term is one her player has no way to hold"
    seen = _played(course, lines=8, plies=80)
    ended = [at for at in seen if at.get("ended")]
    assert len(ended) >= 4 and any(at["held"][0] for at in ended), "some of the page's games end by the term"
    for at in seen:
        position = position_of(family, at["cells"], at["turn"])
        held = _held_apart(course, family, position, [1, 1])
        assert (held is not None) == bool(at.get("held", [False])[0]), at
        if held is not None:
            assert held[0] == f"won:{at['winner']}", (held, at["winner"])
    test = played_by_her(course, seconds=0.0, rounds=1)
    assert all(any(g.end is e for e in course["ends"]) for g in test.games if g.ended), [(g.ended, g.end) for g in test.games]
    assert test.unforeseen == [course["ends"][0]], "her search does not look ahead for an end written as a term, and it is said"
    assert any(g.end is course["ends"][0] for g in test.games), "her games end by the term where it holds"


KING = {"name": "king", "moves": [{"how": "step", "dirs": "all"}]}
HELD_APART = {
    "a kind taken, or so few left": {
        "columns": 6, "rows": 6, "kinds": [KING, {"name": "rook", "moves": [{"how": "slide", "dirs": "orthogonal"}]}, {"name": "knight", "moves": [{"how": "leap", "by": [1, 2]}]}],
        "start": [{"kind": "king", "side": "both", "at": [[3, 0]]}, {"kind": "rook", "side": "both", "at": [[0, 0], [5, 0]]}, {"kind": "knight", "side": "both", "at": [[1, 0], [4, 0]]}],
        "ends": [{"when": "taken", "kind": "king", "then": "loses"}, {"when": "left", "n": 2, "then": "loses"}, {"when": "no moves", "then": "loses"}]},
    "so many in a row": {
        "columns": 5, "rows": 5, "kinds": [{"name": "stone", "moves": [{"how": "step", "dirs": "all", "to": "empty"}]}],
        "start": [{"kind": "stone", "side": "both", "at": [[0, 0], [2, 0], [4, 0], [1, 1]]}],
        "ends": [{"when": "line", "n": 3, "then": "wins"}, {"when": "no moves", "then": "draws"}]},
}


@pytest.mark.parametrize("name", list(HELD_APART))
def test_her_games_end_where_the_page_s_do_by_ends_her_rules_do_not_hold(name):
    """An end told of the board as it stands (so many left, a kind taken, so many in a row) is held to after each of her moves
    as the board engine holds it, and decides the game as the engine decides it."""
    from core.agency.playing_what_she_made import _held_apart, played_by_her

    course = HELD_APART[name]
    family, gaps = family_of(course, apart=True)
    assert family is not None and not gaps, gaps
    seen = _played(course, lines=12, plies=120)
    ended = [at for at in seen if at.get("ended")]
    assert len(ended) >= 3, len(ended)
    for at in seen:
        position = position_of(family, at["cells"], at["turn"])
        held = _held_apart(course, family, position, list(at["peak"]))
        judged = held[0] if held is not None else rules.outcome(family, position)
        if not at.get("ended"):
            assert held is None, (held, at)
            continue
        assert judged == (f"won:{at['winner']}" if at["winner"] is not None else judged), (judged, at["winner"])
        assert judged.startswith("won:") == (at["winner"] is not None), (judged, at["winner"])
    test = played_by_her(course, seconds=0.0, rounds=1)
    assert all(any(g.end is e for e in course["ends"]) for g in test.games if g.ended), "each of her games that ended came to one of its ends"
    assert test.unforeseen == [e for e in course["ends"] if e["when"] != "no moves"]


def test_a_first_step_of_two_beside_a_step_of_one_is_her_player_s_step_of_up_to_two():
    pawn = {"name": "pawn", "moves": [{"how": "step", "dirs": "forward", "to": "either"},
                                      {"how": "step", "dirs": "forward", "n": 2, "to": "empty", "first": True}]}
    course = {"columns": 5, "rows": 6, "kinds": [pawn], "start": [{"kind": "pawn", "side": "both", "rows": 1}], "ends": [{"when": "no moves", "then": "loses"}]}
    family, gaps = family_of(course)
    assert family is not None and not gaps, gaps
    alone = {**course, "kinds": [{"name": "pawn", "moves": [pawn["moves"][1]]}]}
    assert any("exactly 2 squares" in g for g in family_of(alone)[1]), "with nothing to cover its first square, it is not hers"
    seen = _played(course, lines=4, plies=40)
    for at in seen:
        if at.get("ended"):
            continue
        position = position_of(family, at["cells"], at["turn"])
        hers = {(m.start, m.end) for m in rules.moves(family, position)}
        engine = {((family.rows - 1 - f[1], f[0]), (family.rows - 1 - t[1], t[0])) for f, t in at["moves"]}
        assert hers == engine, (sorted(hers - engine), sorted(engine - hers))


_KINGS = {"columns": 4, "rows": 4, "kinds": [{"name": "king", "moves": [{"how": "step", "dirs": "orthogonal", "to": "empty"}]}],
          "start": [{"kind": "king", "side": 0, "at": [[0, 0]]}, {"kind": "king", "side": 1, "at": [[0, 0]]}]}
DRAWN = {"by a count": {**_KINGS, "ends": [{"when": "count", "n": 6, "then": "draws"}, {"when": "no moves", "then": "loses"}]},
         "by the same position": {**_KINGS, "ends": [{"when": "repeats", "n": 3, "then": "draws"}, {"when": "no moves", "then": "loses"}]}}


def _lines(course: dict[str, Any], lines: int, plies: int) -> list[dict[str, Any]]:
    """Games the engine played of ``course`` at random: the moves made, each from and to, and how each ended."""
    api = pytest.importorskip("playwright.async_api")
    script = ("(args) => { let seed = 1; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };"
              "const W = 960, H = 600, play = () => {}; " + pieces.bundle(["game"]) + """
      const [course, lines, plies] = args, out = [];
      for (let l = 0; l < lines; l++) { seed = 11 + l * 37; let s = game.begin(course); const made = [];
        for (let i = 0; i < plies && !s.ended; i++) { const ms = game.moves(s); if (!ms.length) break;
          const m = ms[Math.floor(rnd() * ms.length)]; made.push([m.from, m.to]); s = game.play(s, m); game.ends(s); }
        out.push({ moves: made, ended: !!s.ended, winner: s.ended ? s.ended.winner : null, say: s.ended ? s.ended.say : "" }); }
      return out; }""")

    async def run() -> list[dict[str, Any]]:
        async with api.async_playwright() as started:
            try:
                browser = await started.chromium.launch(headless=True)
            except api.Error as exc:
                pytest.skip(f"no Chromium here: {exc}")
            try:
                page = await browser.new_page()
                return await page.evaluate(script, [course, lines, plies])
            finally:
                await browser.close()

    return asyncio.run(run())


@pytest.mark.parametrize("name", list(DRAWN))
def test_a_game_drawn_by_a_count_or_the_same_position_is_drawn_by_her_player_where_the_page_draws_it(name):
    """A course may end in a draw by so many moves in a row that could each be undone, or by the same position so many times.
    The board engine and her player draw the same games at the same move; before, the engine had no such end, and two kinds of
    game she plays never ended between good players."""
    course = DRAWN[name]
    family, gaps = family_of(course)
    assert family is not None and not gaps, gaps
    rows = family.rows
    for line in _lines(course, lines=10, plies=80):
        assert line["ended"] and line["winner"] is None, line
        position = family.the_start()
        for i, (f, t) in enumerate(line["moves"]):
            assert rules.outcome(family, position) == "", (i, line["say"])
            position = rules.after(family, position, next(m for m in rules.moves(family, position)
                                                           if m.start == (rows - 1 - f[1], f[0]) and m.end == (rows - 1 - t[1], t[0])))
        assert rules.outcome(family, position) == ("drawn: the count" if name == "by a count" else "drawn: repeated"), line["say"]
    again, gaps = course_of(family)
    assert not gaps and [e for e in again["ends"] if e["when"] in {"count", "repeats"}] == [e for e in course["ends"] if e["when"] in {"count", "repeats"}]
