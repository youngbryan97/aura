"""Thinking before it comes: where a situation comes back, the thinking it needs is done ahead of it.

Some situations come back. Every game at a board begins at the same place, so its first decisions are met again in
every game, and so are the answers the other side tends to give to them. A person prepares for what comes back: an
opening, a standard situation in a sport, a hard conversation rehearsed before it is had. The thinking is the same
thinking. What preparing changes is when it is done, and so how long it may take: between games there is time no
game gives, and an answer worked out ahead costs nothing on the clock when the situation comes.

So when she is idle she walks the situations she is likeliest to meet next. From the start: her own move, as a long
look finds it; then each answer the other side has given there (kept as they gave them, core/agency/
thinking_on_their_time.py), or, where she has seen none, the answer her own look expects of them; then her move after
each of those, and on. Each answer she works out is kept with the choices it was worked out among. In a game, a
situation she prepared that offers her the same choices is answered from what she worked out; any other is thought
about as before.

LIVE 23 November 2026, on the opening positions of games 26 and 27: her moves as played cost 1,345 hundredths of a
piece by Stockfish held to depth 14, her search at her game pace (2.5 s) 346, and a 30 s look 202.

What she prepares grows as a repertoire does. Each look goes to the situation not yet worked out that the most of her
games reach, by the answers the other side has given on the way, an answer she only expects counted as one they
give. Weighing an expected answer by how often her expectations of them had come true met fewer of the situations she
prepared, and lost more: over 40 games on each of two seeds against Stockfish limited to 2500, 2.1 and 2.3 moves a
game came from what she worked out and she scored 0.300 and 0.287, against 2.6 and 2.5 and 0.412 and 0.438 this way,
and 0.225 and 0.250 without preparing. A move of hers that a game she lost went through is set aside where she
prepares that situation again, as it is in her games (WhatFailedWhere), so the line she lost is replaced by another.
Where everything her games are likely to reach is worked out, she looks for what else they might answer where she has
seen them give nothing, and works out her answers to that: LIVE 23 November 2026, after a restart, her walk worked out
her main line eighteen turns deep and then had nothing left, and her rounds went back to rehearsing.
A situation worked out is not looked at again for longer: on 12 opening positions of her games of 22 and 23 November
2026, Stockfish held to depth 18 put her moves at game pace at 211 hundredths of a piece, a 30 s look at 61, and
looks of 60 and 120 s at 215 and 255. Games 26, 27 and 28 were decided by their fifth to tenth moves.

Where the other side is a program the world runs, and she can run a copy of it as the world does (core/skills/
a_judge_her_world_keeps.py), what it would answer is better found by asking the copy than by her own look: the copy
is the other side, at the strength the world gives it, and her look is a weaker player guessing. So where she has seen
them give nothing, the walk goes through the answers the copy gives, asked more than once, for a program run with more
than one thread does not always answer alike: each answer is followed by the share of asks that gave it, as answers
they gave in her games are. A situation of theirs the copy has not been asked about is one more thing the walk can
spend a look on, weighed by the share of her games that reach it as her own situations are. An answer foretold by a
copy run another way than the world now runs it is not counted.

Where her record shows a judge better than her own look (core/cognition/who_judges_better.py), her answers are worked
out by that judge (``a_better_ones_look``), looking at as many positions as her look's time affords it. Her own search
cannot examine a better one: MEASURED 3 December 2026 on 1,699 positions of her games, every examiner made of her
search judged worse two judgements that Stockfish and 240 games each showed better (learning_from_a_better_one_at_a_
board._the_examiner). So an answer a better one worked out stands at the board under the rules it was worked out by,
and is not put to her look at game pace to check, which would turn a stronger answer back for a weaker one. On 4
December 2026, in a game in her model against the program at full strength, one move of hers cost 190 hundredths of a
piece by Stockfish to depth 24; her look chose it at 2.5 s and again at 10 s, and only under a judgement Stockfish had
taught her did a 10 s look find Stockfish's own best.

Where the better one cannot tell moves of hers apart, and a copy of the other side can be run, she keeps the one after
which the copy's answer leaves her best placed by the better one's judgement (``Prepared._costs_them_most``). A move
the better one holds as good as its best costs her nothing it can see; an answer the copy gives there that the better
one holds worse for them than their best is theirs to pay. This is the safe exploitation of Ganzfried and Sandholm
(2015): play to what the opponent is seen to do only among moves that give up no more than the margin a best response
could take. Bryan, 13 December 2026: "Still take the winning position/the position that most costs Stockfish."
MEASURED that night on her ten latest games against Stockfish at full strength, the first twenty moves of each: among
moves a look at 20 million positions held within 0.2 of a pawn of its best, at 140 turns of hers, one drew an answer
of the program's that cost it 0.3 of a pawn or more, and none drew one that cost it a pawn.

A look she gives a situation in a game is thinking done ahead as well, for the next game that comes back to it: kept
with the rest (``Prepared.thought_through``), it is her answer there where a look now would get no deeper. LIVE 21
December 2026, asked to play Stockfish, she looked 68 s at the position every game begins from, and she had looked at
it as long in each game before. Her judgement had not changed since 18 December nor her rules since the 19th, so the
look gave the same move each time.

Nothing here knows a game: a situation is a position written out, an answer a move named, and another player a way
to choose among moves.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

logger = logging.getLogger("Aura.ThinkingBeforeItComes")

__all__ = ["LOOKS_FOR_S", "Prepared", "a_better_ones_look", "among", "judged_by", "the_rules_of"]

#: How long she looks at each situation she prepares: the look measured above to choose better than her game pace.
LOOKS_FOR_S = 30.0
#: Situations kept at most: a game's opening meets a few dozen, and the other side's answers branch them.
KEPT_AT_MOST = 2_000
#: How many of the other side's answers in one situation she prepares for: the ones they have given most.
ANSWERS_FOLLOWED = 2
#: Moves of a look's line kept with its answer: the line her look expects, as far as her pondering follows one.
LINE_KEPT = 8
#: How many times a copy of the other side is asked about one situation at most: until one answer has come twice, and
#: no more than this. Of 90 positions the world asked its program about in more than one game, its commonest answer
#: was given 75 times (data/board_games/engine_conversation.jsonl, 3 December 2026): two asks agree about seven times
#: in ten, and four find an answer given one time in six about half the time.
ASKED_AT_MOST = 4


def _key(place: str) -> str:
    return hashlib.sha1(str(place).encode()).hexdigest()[:16]


def among(legal: Any) -> str:
    """The choices a situation offers, as a short name: an answer worked out among these choices is an answer here.

    An answer is kept while the choices it was made among are the choices she has: a move her rules have come to
    allow there, or no longer allow, is a choice the look that made it never weighed. A change to her rules that
    leaves the choices here as they were changes nothing she chose between. Nor does a change to her judgement: a
    30 s look under the judgement she had is still far better than her game pace under the one she has (on 12 opening
    positions, 61 hundredths of a piece against 211), and a judgement she keeps is changed a little at a time."""
    from core.agency.playing_pieces_by_kind import _named

    return hashlib.sha1("|".join(sorted(_named(m) for m in legal)).encode()).hexdigest()[:16]


def the_rules_of(family: Any) -> str:
    """The rules a look was made under, as a short name. An answer worked out among the choices a situation offers is
    an answer to it; one worked out under the very rules she plays by now is certain to be the answer that look gives,
    and one worked out under rules that have changed since, elsewhere on the board, is a hint, which a short look
    checks before she plays it (core/agency/playing_pieces_by_kind.py)."""
    from core.agency.searching_by_kind import described

    return hashlib.sha1(described(family).encode()).hexdigest()[:16]


def judged_by(weights: Any) -> str:
    """How a look judged what it found, as a short name: her weights, and how she searches with them. A look's move
    rests on its judgement as much as on the rules; worked out under a judgement she has since changed, it is a hint
    (suggestions of 23 November 2026: a certificate that names the rules and not the judgement)."""
    return hashlib.sha1(weights.as_json().encode()).hexdigest()[:16] if weights is not None else ""


def a_better_ones_look(choose: Callable[[Any, list[tuple[Any, Any, Any]], float], int | None], named: str, *,
                       at_least: int) -> Callable[..., Any]:
    """A look made of another player, ``choose`` (core/skills/a_judge_her_world_keeps.Choosing) named ``named``, in
    the shape of her search: its choice among the moves offered, looking at as many positions as the time given
    affords it at the pace its last look went, and at ``at_least`` before its pace is known. It says nothing of how
    it judged the move or what it expects back: the copy of the other side, where there is one, is asked that."""
    from core.agency.games_against_another_player import place_of
    from core.agency.pieces_by_their_kind import moves
    from core.agency.searching_by_kind import Found

    pace: list[float] = []

    def look(family: Any, position: Any, *, seconds: float = LOOKS_FOR_S, set_aside: Any = None,
             **_how_she_would_look: Any) -> Any:
        legal = [m for m in moves(family, position) if not set_aside or m not in set_aside]
        if not legal:
            return Found(None, 0, 0, 0, [])
        place, offered = place_of(position), [(m.start, m.end, m.becomes) for m in legal]

        def asked(setting: int) -> Any:
            began = time.monotonic()
            chosen = choose(place, offered, setting)
            took = time.monotonic() - began
            if took > 0:
                pace[:] = [setting / took]
            return chosen

        if not pace:
            # Its pace is measured on a short look first, whose choice is not kept: kept as worked out by a better
            # one, an answer stands, and it is to be as long a look as the time affords. LIVE 4 December 2026 each
            # round's first answer came from a look at the fewest positions.
            asked(int(at_least))
        setting = max(int(at_least), int(pace[-1] * seconds)) if pace else int(at_least)
        chosen = asked(setting)
        move = legal[chosen] if chosen is not None and 0 <= chosen < len(legal) else None
        return Found(move, 0, 0, setting if move is not None else 0, [move] if move is not None else [],
                     by=f"looked at by {named}")

    def weigh(family: Any, position: Any, *, seconds: float = LOOKS_FOR_S) -> tuple[float | None, Any]:
        """What the better one makes of ``position`` for the side to move, in its own units (an end it sees forced as
        endless, for or against), looking at as many positions as ``seconds`` affords at its pace; and the move it
        would play there. None for each it does not say."""
        weighing = getattr(choose, "weigh", None)
        legal = moves(family, position)
        if weighing is None or not legal:
            return None, None
        setting = max(int(at_least), int(pace[-1] * seconds)) if pace else int(at_least)
        said, at = weighing(place_of(position), [(m.start, m.end, m.becomes) for m in legal], setting)
        if said.forced_in is not None:
            value: float | None = math.inf if said.forced_in > 0 else -math.inf
        else:
            value = said.score
        return value, (legal[at] if at is not None and 0 <= at < len(legal) else None)

    if getattr(choose, "weigh", None) is not None:
        look.weigh = weigh  # type: ignore[attr-defined]
    return look


@dataclass
class Prepared:
    """Her answers, worked out ahead, to the situations she expects to meet: each with the move, how deep the look
    went, what it judged, and the choices it was worked out among."""

    answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Where the other side has given no answer she has seen, the answer she found they might give besides the one
    #: she expects, by situation of theirs.
    otherwise: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The answers a copy of the other side gave, run as the world runs it, by situation of theirs: how many times it
    #: gave each, the choices it was asked among, and which copy, run how, gave them.
    foretold: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Her answers from the looks of the game being played, by situation: what has yet to go into her record.
    in_play: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: How those are put into her record, as the one who has it gives it. LIVE 21 December 2026 a game was cut short by a
    #: restart, and what she had thought through in it was gone: it was kept only where a game came to an end.
    put_down: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    def answer(self, place: str, choices: str, *, count: int = 0, limit: int = 0) -> dict[str, Any] | None:
        """What she worked out for this situation among these choices (``among``), if she has. Where the rules end a
        game in a draw at a count of moves (``limit``), the count it stood at (``count``) is part of what can happen
        next: an answer stands at the count it was worked out at, or where both counts are far enough from the limit
        that the look that made it could not have reached it (suggestions of 23 November 2026: two situations alike but
        for the count shared an answer)."""
        held = self.answers.get(_key(place))
        if held is None or held.get("among") != choices:
            return None
        if limit > 0:
            then, deep = held.get("count"), int(held.get("depth", 0))
            if then != count and (then is None or then + deep >= limit or count + deep >= limit):
                return None
        return held

    def thought_through(self, place: str, choices: str, move: Any, found: Any, looked: Any, share: float, family: Any,
                        weights: Any, count: int, unsteady: float | None = None) -> bool:
        """The move she came to at this situation in a game (``found``), by a look (``looked``) given ``share``
        seconds and what checked it, kept as her answer there. ``stands_for`` is the longest share under which a look
        would finish no deeper a depth: the next depth was not done as this look ended, and takes at least as long as
        the last one did. A look whose searchers went without more than one processor of those they asked for got less
        far than its time affords, and one that finished fewer than two depths says nothing of the next: neither is
        kept. ``unsteady`` is how unsteady her judgement there was, which how she judges the rest of the game rests on.
        Whether it was kept."""
        from core.agency.playing_pieces_by_kind import _named

        did = getattr(looked, "accounting", None) or {}
        took, depths = did.get("took") or {}, list(did.get("iterations") or [])
        spent = float(took.get("ms") or 0.0)
        if spent <= 0 or len(depths) < 2 or share <= 0:
            return False
        if float(took.get("own_s") or 0.0) * 1000.0 < (int(took.get("threads") or 1) - 1) * spent:
            return False
        last, before = float(depths[-1][3]), float(depths[-2][3])
        line = list(found.line or [])
        self.answers[_key(place)] = self.in_play[_key(place)] = {
            "move": _named(move), "depth": int(found.depth), "score": int(found.score), "among": choices,
            "reply": _named(line[1]) if len(line) > 1 and line[0] == move else None, "at": time.time(),
            "seconds": spent / 1000.0, "ply": 0, "rules": the_rules_of(family), "judged_by": judged_by(weights),
            "by_a_better_one": "", "count": int(count), "line": [_named(m) for m in line[:LINE_KEPT]],
            "stands_for": share * max(spent, 2 * last - before) / spent,
            **({} if unsteady is None else {"unsteady": float(unsteady)}),
        }
        return True

    def with_the_game(self, in_play: dict[str, dict[str, Any]]) -> Prepared:
        """These answers with those of a game just played, the oldest let go where there are more than are kept."""
        self.answers.update(in_play)
        for key in sorted(self.answers, key=lambda k: self.answers[k].get("at", 0.0))[:-KEPT_AT_MOST]:
            del self.answers[key]
        return self

    def foretold_most(self, place: str, choices: str) -> str | None:
        """The answer a copy of the other side gave most often in this situation of theirs among these choices
        (``among``), if it was asked."""
        held = self.foretold.get(_key(place))
        if held is None or held.get("among") != choices or not held.get("given"):
            return None
        given = dict(held["given"])
        return str(max(given, key=lambda name: given[name]))

    @staticmethod
    def certified(held: dict[str, Any], family: Any, weights: Any = None) -> bool:
        """Whether an answer was worked out under the rules she plays by now (``the_rules_of``) and, given her
        ``weights``, under the judgement she plays by now (``judged_by``), or by a judge her record showed better than
        her look (``by_a_better_one``), whose answer her judgement does not change: else it is a hint."""
        if held.get("rules") != the_rules_of(family):
            return False
        return weights is None or bool(held.get("by_a_better_one")) or held.get("judged_by") == judged_by(weights)

    def prepare(self, family: Any, start: Any, weights: Any, *, they_answered: Any = None, went_wrong: Any = None,
                positions: int, plies: int, seconds: float = LOOKS_FOR_S, threads: int = 1, search: Any = None,
                doubtful: Any = None, among_equals: bool = False, answering: Any = None,
                answering_named: str = "", by_a_better_one: str = "", called_away: Any = None,
                reached: list[float] | None = None) -> int:
        """Spends up to ``positions`` looks of ``seconds`` on the situations she expects to meet and has not worked
        out, walking from ``start`` through her own answers and the other side's, ``plies`` turns deep at most: each
        look goes to the one the largest share of her games reach, by the answers they have given on the way. A move
        that lost there (``went_wrong``) is set aside, and so is one her rules allow on too little to work a line out
        through (``doubtful``, of a situation and a move): at the board, a look shows whether it is a move at all, and
        an answer that is one is worked out again. Where every one of those is worked out, a look finds what else
        they might answer where they have given no answer she has seen, and the walk goes on through that answer too.
        With ``answering`` (of a situation of theirs, the positions before it and the moves her rules allow there: the
        move a copy of the other side answers, or None) named ``answering_named``, the walk goes through the answers
        the copy gives where they have given none she has seen, and a situation of theirs the copy has not been asked
        about is asked about where it is reached by as large a share of her games as any of hers left to work out.
        A situation of theirs the copy has answered is asked about again where the share of her games that would meet
        an answer it has not given there is as large as that of any of hers left to work out: the program is not
        bound to answer alike twice. MEASURED 4 December 2026, a fresh copy run as the world runs Stockfish, asked six
        times at each of its 25 turns along a game she drew: 8 turns drew a second answer, from one time in six to
        three in six, and the move it played in the game she lost from that line was one of them, given once in
        six. An ask costs the share of a look its time comes to: against a program that answers at once, asking takes
        none of her looks, and against one that thinks for a few seconds, a few seconds' worth. With
        ``by_a_better_one`` (the name of the judge her record shows better than her look whose look ``search`` is),
        each answer is kept as that judge's, to stand at the board whatever her own judgement becomes. No look or ask
        is begun once ``called_away`` says she is wanted elsewhere. ``reached``, where given, gathers the share of her
        games that reach each situation of hers whose answer is new: worked out again to the answer she held, it
        changes nothing she will do. How many situations it worked out or asked about."""
        from core.agency.pieces_by_their_kind import FIRST, after, moves
        from core.agency.playing_pieces_by_kind import _a_place as _a_place_alone
        from core.agency.playing_pieces_by_kind import _named

        # Situations named with the history that changes what may happen next, where it is not the ordinary one.
        def _a_place(position: Any) -> str:
            return _a_place_alone(position, dict(start.cells), family)

        if search is None:
            from core.agency.searching_by_kind import search
        foretelling = answering_named if answering is not None else None
        done = asked = 0
        asking_s = 0.0
        while done + asking_s / max(seconds, 1e-9) < positions:
            if called_away is not None and called_away():
                break
            theirs: list[tuple[Any, list[Any], int, str, float, Any]] = []
            unasked: list[tuple[Any, list[Any], int, str, float]] = []
            doubted: list[tuple[Any, list[Any], int, str, float]] = []
            mine = [item for item in self._walked(family, start, they_answered, went_wrong, plies,
                                                  FIRST, after, moves, _a_place, _named, doubtful=doubtful,
                                                  foretelling=foretelling, unasked=unasked, doubted=doubted,
                                                  by=by_a_better_one)
                    if not item[4]]
            if unasked:
                ask = max(unasked, key=lambda t: (t[4], -t[2]))
                if not mine or ask[4] >= max(item[5] for item in mine):
                    began = time.monotonic()
                    if self._asked(answering, foretelling, family, ask, moves, _named) is None:
                        break
                    asking_s += time.monotonic() - began
                    asked += 1
                    continue
            if doubted:
                again = max(doubted, key=lambda t: (t[4], -t[2]))
                if not mine or again[4] >= max(item[5] for item in mine):
                    began = time.monotonic()
                    if self._asked_again(answering, foretelling, family, again, moves, _named) is None:
                        break
                    asking_s += time.monotonic() - began
                    asked += 1
                    continue
            if not mine:
                # Everything her games are likely to reach is worked out: the answers they might give besides.
                mine = [item for item in self._walked(family, start, they_answered, went_wrong, plies, FIRST, after,
                                                      moves, _a_place, _named, widened=theirs, doubtful=doubtful,
                                                      foretelling=foretelling, unasked=[], by=by_a_better_one)
                        if not item[4]]
            if not mine:
                if not theirs or self._otherwise_looked(search, family, max(theirs, key=lambda t: (t[4], -t[2])),
                                                        weights, seconds, threads, moves, _named) is None:
                    break
                done += 1
                continue
            # The likeliest first; among equals, the nearest the start.
            position, earlier, ply, place, _looked, share = max(mine, key=lambda item: (item[5], -item[2]))
            lost_here = went_wrong.already_failed_at(place) if went_wrong is not None else frozenset()
            legal = moves(family, position)
            aside = [m for m in legal if _named(m) in lost_here or (doubtful is not None and doubtful(position, m))]
            covered = (lambda there: self.answer(_a_place(there), among(moves(family, there))) is not None) \
                if among_equals else None
            stood = self.answer(place, among(legal), count=position.count, limit=family.count_to_draw)
            began = time.monotonic()
            if self._looked(search, family, position, earlier, weights, seconds, threads,
                            aside if len(aside) < len(legal) else [], place, ply, among(legal),
                            covered=covered, by_a_better_one=by_a_better_one,
                            answering=answering, foretelling=foretelling, placed=_a_place) is None:
                break
            done += 1
            # What weighing the moves the better one cannot tell apart took beyond the look is counted as asking is.
            asking_s += max(0.0, time.monotonic() - began - seconds)
            if reached is not None and (stood is None or self.answers[_key(place)]["move"] != stood.get("move")):
                reached.append(share)
        for kept in (self.answers, self.otherwise, self.foretold):
            if len(kept) > KEPT_AT_MOST:
                for key in sorted(kept, key=lambda k: kept[k].get("at", 0.0))[:len(kept) - KEPT_AT_MOST]:
                    del kept[key]
        return done + asked

    def _walked(self, family: Any, start: Any, they_answered: Any, went_wrong: Any,
                plies: int, first: int, after: Any, moves: Any, _a_place: Any, _named: Any,
                widened: list[Any] | None = None, doubtful: Any = None, foretelling: str | None = None,
                unasked: list[Any] | None = None, doubted: list[Any] | None = None,
                by: str = "") -> list[tuple[Any, list[Any], int, str, float, float]]:
        """Her situations on the way from ``start``: through her answers where she has them, the answers the other
        side has given (or the one she expects), each with how far from the start it is, how long she has looked at it
        among the choices it offers now (nought where she has not, or where her answer is a move that lost there),
        and the share of games that reach it, each answer of theirs weighed by how often they have given it, and an
        answer she only expects as one they give. The walk stops at a situation of hers she has not worked out: what
        follows it depends on her answer. ``widened``, where given, has the walk go on through the answers she found
        they might give besides the one she expects, and gathers the situations of theirs where she has not looked
        for one: each with how far from the start it is, the share of games that reach it, and the answer expected.
        With ``foretelling`` (the name of a copy of the other side), where they have given no answer she has seen, the
        walk goes through the answers that copy gave, each weighed by how often it gave it; where it has not been
        asked, the walk stops there and gathers the situation in ``unasked``, with how far from the start it is and the
        share of games that reach it: what follows depends on their answer. ``doubted``, where given, gathers each
        situation of theirs the copy has answered, with how far from the start it is and the share of her games that
        would meet there an answer the copy has not given: after n asks, one in n + 1 of those that reach it. With
        ``by`` (the name of a judge her record
        shows better than her look, preparing now), an answer of hers that judge did not work out counts as not worked
        out: what a weaker look chose is worked out again by the better one before the walk goes past it."""
        found: list[tuple[Any, list[Any], int, str, float, float]] = []
        walk: list[tuple[Any, list[Any], int, Any, float]] = [(start, [], 0, None, 1.0)]
        seen: set[str] = set()
        while walk and len(seen) < KEPT_AT_MOST:
            position, earlier, ply, expected, share = walk.pop(0)
            place = _a_place(position)
            if ply >= plies or place in seen:
                continue
            seen.add(place)
            legal = moves(family, position)
            if not legal:
                continue
            if position.turn == first:
                held = self.answer(place, among(legal), count=position.count, limit=family.count_to_draw)
                lost_here = went_wrong.already_failed_at(place) if went_wrong is not None else frozenset()
                move = next((m for m in legal if held is not None and _named(m) == held.get("move")
                             and _named(m) not in lost_here and not (doubtful is not None and doubtful(position, m))
                             and (not by or held.get("by_a_better_one") == by)),
                            None)
                if move is None:
                    # Not worked out, or worked out as the move a game she lost went through, or as one her rules now
                    # allow on too little, or by a look weaker than the one preparing now: worked out (again) first.
                    found.append((position, earlier, ply, place, 0.0, share))
                    continue
                found.append((position, earlier, ply, place, float(held.get("seconds", LOOKS_FOR_S)), share))
                walk.append((after(family, position, move), [*earlier, position], ply + 1, held.get("reply"), share))
                continue
            # Their turn: the answers they have given here, most often first; or the one her look expects of them.
            given = dict(getattr(they_answered, "answered", {}).get(_key(place), {})) if they_answered else {}
            if not given and foretelling is not None:
                held = self.foretold.get(_key(place))
                if held is None or held.get("among") != among(legal) or held.get("by") != foretelling:
                    if unasked is not None:
                        unasked.append((position, earlier, ply, place, share))
                    continue
                given = {str(name): int(n) for name, n in dict(held.get("given") or {}).items()}
                unseen = share / (sum(given.values()) + 1)
                # One met by fewer of her games than the most situations she keeps is not asked about again.
                if doubted is not None and unseen * KEPT_AT_MOST >= 1:
                    doubted.append((position, earlier, ply, place, unseen))
            total = sum(given.values())
            named = sorted(given, key=lambda m: -given[m])[:ANSWERS_FOLLOWED] or ([expected] if expected else [])
            if widened is not None and not given:
                other = self.otherwise.get(_key(place))
                if other is not None and other.get("among") == among(legal):
                    named = [*named, other["move"]][:ANSWERS_FOLLOWED]
                else:
                    widened.append((position, earlier, ply, place, share, expected))
            for name in named:
                move = next((m for m in legal if _named(m) == name), None)
                if move is not None:
                    part = given[name] / total if given else 1.0
                    walk.append((after(family, position, move), [*earlier, position], ply + 1, None, share * part))
        return found

    def _looked(self, search: Any, family: Any, position: Any, earlier: list[Any], weights: Any, seconds: float,
                threads: int, aside: list[Any], place: str, ply: int, choices: str,
                covered: Any = None, by_a_better_one: str = "", answering: Any = None,
                foretelling: str | None = None, placed: Callable[[Any], str] | None = None,
                ) -> tuple[Any, Any] | None:
        """One look at a situation of hers, kept as her answer to it: the move, and the reply her look expects. With
        ``covered`` (of a situation: whether she has worked it out), a second look of half the time finds the best
        move besides; where her looks cannot tell the two apart (their judgements differ by less than either moved
        while it looked), the one whose line leads to a situation she has worked out is kept (suggestions of 23
        November 2026, item 6).

        Measured 23 November 2026 against Stockfish limited to 2500 (300 ms a move; she at 0.3 s a move, four
        situations worked out a game), two seeds: with it, 0.429 over 42 games; without, 0.625 over 52. Two moves
        whose judgements differ by less than the look's own unsteadiness are often not alike, and the move kept for
        where it leads was the worse one; so preparation does not call it (``among_equals`` is off). A version that
        counts as alike only judgements within a hair of each other is still to be measured."""
        from core.agency.playing_pieces_by_kind import _named

        began = time.monotonic()
        from core.agency.pieces_by_their_kind import FIRST, after

        found = search(family, position, seconds=seconds, weights=weights, earlier=earlier, threads=threads,
                       wary=FIRST, **({"set_aside": aside} if aside else {}))
        if found.move is None:
            return None
        if covered is not None:
            other = search(family, position, seconds=seconds / 2, weights=weights, earlier=earlier, threads=threads,
                           wary=FIRST, set_aside=[*aside, found.move])

            def leads_to_worked_out(look: Any) -> bool:
                line = list(look.line or [])
                if len(line) < 2 or line[0] != look.move:
                    return False
                return bool(covered(after(family, after(family, position, line[0]), line[1])))

            alike = other.move is not None and abs(int(found.score) - int(other.score)) <= max(
                int(found.unsteady), int(other.unsteady))
            if alike and leads_to_worked_out(other) and not leads_to_worked_out(found):
                logger.info("two moves her looks cannot tell apart: %s kept for leading where she has worked out, "
                            "over %s", _named(other.move), _named(found.move))
                found = other
        weighed: dict[str, Any] = {}
        if answering is not None and getattr(search, "weigh", None) is not None and placed is not None:
            found, weighed = self._costs_them_most(search, family, position, earlier, found, aside, seconds,
                                                   answering, foretelling, placed)
        move = found.move
        line = list(found.line or [])
        reply = _named(line[1]) if len(line) > 1 and line[0] == move else weighed.get("reply")
        self.answers[_key(place)] = {"move": _named(move), "depth": int(found.depth), "score": int(found.score),
                                     "among": choices, "reply": reply, "at": time.time(),
                                     "seconds": float(seconds), "ply": int(ply), "rules": the_rules_of(family),
                                     "judged_by": judged_by(weights), "by_a_better_one": by_a_better_one,
                                     "count": int(position.count),
                                     "line": [_named(m) for m in line[:LINE_KEPT]],
                                     **{k: v for k, v in weighed.items() if k != "reply"}}
        logger.info("worked out ahead a situation %d turn(s) from the start in %.0f s: %s (looked %d deep)",
                    ply, time.monotonic() - began, _named(move), found.depth)
        return move, reply

    def _costs_them_most(self, search: Any, family: Any, position: Any, earlier: list[Any], found: Any,
                         aside: list[Any], seconds: float, answering: Any, foretelling: str | None,
                         placed: Callable[[Any], str]) -> tuple[Any, dict[str, Any]]:
        """Of the moves the better one cannot tell from ``found``, its choice, the one after which the other side's
        answer, as a copy of it run as the world runs it gives it, leaves her best placed by the better one's
        judgement; with what was weighed, to keep with her answer.

        The better one weighs the position its choice leads to twice, the second time looking at half as many
        positions: how far its judgement moved between the two, or the median of how far it moved at the situations
        she has worked out so, whichever is more, is how far apart two judgements of it must be to be told apart. Its
        next choices, each with those before it set aside, are weighed the same way until one is worse than its best
        by more than that, or the time of one look is spent. Where the copy's answer after a move is the one the better
        one would give, the move is worth what the better one held it worth; where it is another, what the better one
        makes of her position after it, where that is better for her by more than can be told apart. Two moves alike by
        that are told apart by the better one's judgement of each, and then its choice is kept. What the copy answered
        is kept as foretold, where nothing was."""
        from core.agency.pieces_by_their_kind import after, moves
        from core.agency.playing_pieces_by_kind import _named

        weigh = search.weigh
        share = seconds / 2
        began = time.monotonic()
        legal = moves(family, position)
        theirs, best = weigh(family, after(family, position, found.move), seconds=share)
        shorter, _ = weigh(family, after(family, position, found.move), seconds=share / 2)
        if theirs is None or shorter is None or math.isinf(theirs) or math.isinf(shorter):
            return found, {}
        swings = [float(a["swing"]) for a in self.answers.values() if a.get("swing") is not None]
        swing = abs(theirs - shorter)
        margin = max(swing, statistics.median(swings) if swings else 0.0)
        worth = {found.move: (-theirs, best)}
        set_aside = [*aside, found.move]
        while len(set_aside) < len(legal) and time.monotonic() - began < seconds:
            other = search(family, position, seconds=share, set_aside=set_aside)
            if other.move is None:
                break
            value, best = weigh(family, after(family, position, other.move), seconds=share)
            if value is None or -value < -theirs - margin:
                break
            worth[other.move] = (-value, best)
            set_aside.append(other.move)
        kept = {"swing": swing, "margin": margin}
        if len(worth) < 2:
            return found, kept
        placed_after: dict[Any, float] = {}
        answered: dict[Any, Any] = {}
        for move, (value, best) in worth.items():
            there = after(family, position, move)
            choices = moves(family, there)
            answer = answering(there, [*earlier, position], choices)
            answered[move] = answer
            if answer is not None:
                held = self.foretold.get(_key(placed(there)))
                if held is None or held.get("among") != among(choices) or held.get("by") != foretelling:
                    self.foretold[_key(placed(there))] = {"given": {_named(answer): 1}, "among": among(choices),
                                                          "by": foretelling, "at": time.time()}
            placed_after[move] = value
            if answer is None or answer == best:
                continue
            mine, _ = weigh(family, after(family, there, answer), seconds=share)
            if mine is not None and mine - value > margin:
                placed_after[move] = mine
        chosen = max(worth, key=lambda m: (placed_after[m], worth[m][0], m == found.move))
        kept.update(equals=[_named(m) for m in worth], costs_them=placed_after[chosen] - worth[chosen][0],
                    reply=_named(answered[chosen]) if answered[chosen] is not None else None)
        if chosen != found.move:
            logger.info("of %d moves the better one cannot tell apart, %s kept over %s: the other side's answer after "
                        "it costs them %.0f", len(worth), _named(chosen), _named(found.move), kept["costs_them"])
            found = replace(found, move=chosen, line=[chosen])
        return found, kept

    def _otherwise_looked(self, search: Any, family: Any, theirs: tuple[Any, list[Any], int, str, float, Any],
                          weights: Any, seconds: float, threads: int, moves: Any, _named: Any) -> Any:
        """One look at a situation of theirs, for the answer they might give besides the one she expects: kept as
        what else they may answer there."""
        position, earlier, ply, place, _share, expected = theirs
        legal = moves(family, position)
        aside = [m for m in legal if expected is not None and _named(m) == expected]
        began = time.monotonic()
        from core.agency.pieces_by_their_kind import FIRST

        found = search(family, position, seconds=seconds, weights=weights, earlier=earlier, threads=threads,
                       wary=FIRST, **({"set_aside": aside} if aside and len(aside) < len(legal) else {}))
        if found.move is None:
            return None
        self.otherwise[_key(place)] = {"move": _named(found.move), "among": among(legal), "at": time.time(),
                                       "ply": int(ply)}
        logger.info("worked out what else they may answer %d turn(s) from the start in %.0f s: %s (looked %d deep)",
                    ply, time.monotonic() - began, _named(found.move), found.depth)
        return found.move

    def _asked(self, answering: Any, foretelling: str | None, family: Any,
               theirs: tuple[Any, list[Any], int, str, float], moves: Any, _named: Any) -> dict[str, int] | None:
        """A copy of the other side asked about a situation of theirs until one answer has come twice, or
        ``ASKED_AT_MOST`` times: kept as what they will answer there, each answer with how many times it came. None
        where the copy answers nothing her rules allow."""
        position, earlier, ply, place, _share = theirs
        legal = moves(family, position)
        began = time.monotonic()
        given: dict[str, int] = {}
        for _ in range(ASKED_AT_MOST):
            move = answering(position, list(earlier), legal)
            if move is None:
                break
            name = _named(move)
            given[name] = given.get(name, 0) + 1
            if given[name] >= 2:
                break
        if not given:
            return None
        self.foretold[_key(place)] = {"given": given, "among": among(legal), "by": foretelling, "at": time.time(),
                                      "ply": int(ply)}
        logger.info("asked the other side's program %d turn(s) from the start, %d time(s) in %.0f s: %s", ply,
                    sum(given.values()), time.monotonic() - began, given)
        return given

    def _asked_again(self, answering: Any, foretelling: str | None, family: Any,
                     theirs: tuple[Any, list[Any], int, str, float], moves: Any, _named: Any) -> dict[str, int] | None:
        """A copy of the other side asked once more about a situation of theirs it has answered, for an answer it has
        not given there: what it gives is added to what it gave. None where it answers nothing her rules allow."""
        position, earlier, ply, place, _share = theirs
        began = time.monotonic()
        move = answering(position, list(earlier), moves(family, position))
        if move is None:
            return None
        held = self.foretold[_key(place)]
        given = {str(name): int(n) for name, n in dict(held.get("given") or {}).items()}
        name = _named(move)
        given[name] = given.get(name, 0) + 1
        held.update(given=given, at=time.time())
        logger.info("asked the other side's program again %d turn(s) from the start in %.0f s: %s", ply,
                    time.monotonic() - began, given)
        return given

    def as_bytes(self) -> bytes:
        return json.dumps({"answers": self.answers, "otherwise": self.otherwise, "foretold": self.foretold},
                          separators=(",", ":")).encode()

    @classmethod
    def from_bytes(cls, data: bytes | None) -> Prepared:
        try:
            held = json.loads(data or b"{}")
        # not a failure: nothing kept, or nothing readable, is nothing prepared.
        except (TypeError, ValueError):
            return cls()
        if not isinstance(held, dict):
            return cls()
        # Kept before what else they may answer was kept: the answers alone.
        answers = held.get("answers") if isinstance(held.get("answers"), dict) else held
        otherwise = held.get("otherwise") if isinstance(held.get("otherwise"), dict) else {}
        foretold = held.get("foretold") if isinstance(held.get("foretold"), dict) else {}
        return cls(answers={str(k): dict(v) for k, v in answers.items() if isinstance(v, dict)},
                   otherwise={str(k): dict(v) for k, v in otherwise.items() if isinstance(v, dict)},
                   foretold={str(k): dict(v) for k, v in foretold.items() if isinstance(v, dict)})
