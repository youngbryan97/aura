"""Her learned judgement may read each side's pieces in the zone that side's royal piece stands in as well: a piece then
weighs what it weighs anywhere, and what it weighs as a side whose royal piece stands in that zone sees it. Her compiled
search reads such a layer as the layer itself judges (``Together.added``), and move by move as afresh, whatever
zone a royal move takes a side to. A side with no royal piece, or more than one, sees from a zone of its own. Nothing
here knows a game: the zones are drawn at random, and a game with no royal piece reads every position from that one."""
from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest

from core.agency.pieces_by_their_kind import after, moves, outcome
from core.agency.searching_by_kind import described, first_weights, placed
from core.agency.what_a_kind_is_worth import (
    Together,
    _from_the_other_side,
    side_by_side,
    zones_seen,
)
from core.cognition import a_quick_judgement_from_slow_ones as quick
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME

engine = pytest.importorskip("aura_board_search")

pytestmark = pytest.mark.unit


def _met(family, seed: int, plies: int) -> list:
    """Positions of one game of moves chosen at random."""
    rng, position, met = random.Random(seed), family.the_start(), []
    for _ in range(plies):
        allowed = moves(family, position)
        if not allowed or outcome(family, position):
            break
        position = after(family, position, rng.choice(allowed))
        met.append(position)
    return met


def _a_layer(family, hidden: int, zones: int, seed: int, *, second: int = 0, both: bool = True,
             zoned_by: float = 20.0) -> Together:
    rng = np.random.default_rng(seed)
    kinds, squares = list(family.kinds), family.rows * family.columns
    block, zoned_at = len(kinds) * 2 * squares, len(kinds) * 2 * squares + squares + 1
    across = np.concatenate([_from_the_other_side(len(kinds), squares, family.columns, None),
                             np.arange(zoned_at, zoned_at + zones * block)]).astype(np.int32)
    first = np.round(rng.normal(0, 20, (zoned_at + zones * block, hidden)), 3)
    # The rows the zones add, most of them nothing, as a fit pulled back to nothing apart from the rest leaves them.
    first[zoned_at:] = np.round(rng.normal(0, zoned_by, (zones * block, hidden)), 3)
    first[zoned_at:][rng.random(zones * block) < 0.6] = 0.0
    layer = quick.LearnedJudgement(first=first, first_bias=np.round(rng.normal(0, 10, hidden), 3),
                                   out=np.round(rng.normal(0, 0.5, second or hidden), 5), out_bias=3.0,
                                   held_out_before=1.0, held_out_after=0.5,
                                   out_across=np.round(rng.normal(0, 0.5, hidden), 5) if both and not second else None,
                                   zoned=block, zoned_at=zoned_at)
    if second:
        layer.upper = np.round(rng.normal(0, 0.3, ((2 if both else 1) * hidden, second)), 5)
        layer.upper_bias = np.round(rng.normal(0, 10, second), 3)
    royal = tuple(k for k, letter in enumerate(kinds) if family.kind(letter).royal)
    zone_of = rng.integers(0, zones, squares + 1).astype(np.uint8)
    return Together(layer, kinds, squares, family.columns, None, across, zones=zone_of, royal=royal)


@pytest.mark.parametrize("family", [CHESS, NOBODYS_GAME, DRAUGHTS], ids=["chess", "nobody's game", "draughts"])
@pytest.mark.parametrize(("both", "second"), [(True, 0), (False, 0), (True, 5)],
                         ids=["both sides", "one side", "a second layer"])
def test_her_compiled_search_reads_zones_as_the_layer_judges(family, both, second) -> None:
    together, plain = _a_layer(family, 8, 4, 5, second=second, both=both), first_weights(family)
    with_it = replace(plain, learned=together.as_weights())
    met = [position for seed in range(4) for position in _met(family, seed, 40)]
    _order, rows = engine.seen_as_practice_sees(described(family), [placed(p) for p in met], plain.as_json())
    pieces = side_by_side([np.array(row[0], dtype=np.int16) for row in rows])
    expected = together.added(pieces)
    zones = zones_seen(pieces, squares=together.squares, columns=together.columns, royal=together.royal,
                       zone_of=together.zones)
    assert len(met) > 60 and np.ptp(expected) > 10
    if together.royal:
        assert len(set(map(tuple, zones))) > 1
    for position, added in zip(met, expected, strict=True):
        judged = [engine.evaluate(described(family), placed(position), w.as_json()) for w in (with_it, plain)]
        assert abs(judged[0] - judged[1] - added) <= 0.5 + 1e-3


@pytest.mark.parametrize(("zoned_by", "width"), [(4.0, 2), (40.0, 4)], ids=["two bytes", "four bytes"])
def test_her_search_reads_the_zones_rows_as_they_are_kept(zoned_by, width) -> None:
    together = _a_layer(CHESS, 8, 4, 7, zoned_by=zoned_by)
    kept = together.as_weights()
    assert kept["zoned"]["width"] == width
    with_it, plain = replace(first_weights(CHESS), learned=kept), first_weights(CHESS)
    met = [position for seed in range(3) for position in _met(CHESS, seed, 40)]
    _order, rows = engine.seen_as_practice_sees(described(CHESS), [placed(p) for p in met], plain.as_json())
    expected = together.added(side_by_side([np.array(row[0], dtype=np.int16) for row in rows]))
    for position, added in zip(met, expected, strict=True):
        judged = [engine.evaluate(described(CHESS), placed(position), w.as_json()) for w in (with_it, plain)]
        assert abs(judged[0] - judged[1] - added) <= 0.5 + 1e-3


def test_a_search_judges_every_position_in_its_zones_as_afresh() -> None:
    """Her search brings each side's layer forward move by move, and works it out afresh where a royal move has taken
    a side to another zone: what it finds is what it finds where a layer that also weighs standing to the royal pieces,
    by nothing at all, makes it work every position out afresh."""
    kept = _a_layer(CHESS, 16, 6, 9).as_weights()
    span = max(CHESS.rows, CHESS.columns)
    afresh = {**kept, "around": {kind: [[0.0] * 16 for _ in range(4 * span)] for kind in CHESS.kinds}}
    for position in _met(CHESS, 3, 40)[::5]:
        found = [engine.search(described(CHESS), placed(position), replace(first_weights(CHESS), learned=layer).as_json(),
                               30.0, nodes=6000) for layer in (kept, afresh)]
        assert [f["move"] for f in found] == [found[0]["move"]] * 2
        assert (found[0]["score"], found[0]["nodes"], found[0]["depth"]) == (found[1]["score"], found[1]["nodes"],
                                                                             found[1]["depth"])


def test_zones_that_are_not_one_for_each_square_and_one_more_are_refused() -> None:
    weights = _a_layer(CHESS, 8, 3, 1).as_weights()
    position = CHESS.the_start()
    for broken in ({**weights, "zones": weights["zones"][:-1]}, {**weights, "zones": [3] * len(weights["zones"])},
                   {**weights, "zoned": []}):
        with pytest.raises(ValueError):
            engine.evaluate(described(CHESS), placed(position), replace(first_weights(CHESS), learned=broken).as_json())


def test_a_side_with_no_royal_piece_or_more_than_one_sees_from_the_zone_after_every_square() -> None:
    squares, columns = 4, 2
    zone_of = np.array([0, 1, 2, 3, 4], np.uint8)
    # Kind 0 is royal: the mover's on square 1; the other side's on square 0 of the mover's frame, its own square 2.
    one_each = np.array([[0 * squares + 1, 1 * squares + 0, -1]], np.int16)
    two_of_the_movers = np.array([[1, 2, 1 * squares + 3]], np.int16)
    none = np.array([[2 * 2 * squares + 1, -1, -1]], np.int16)
    seen = [zones_seen(p, squares=squares, columns=columns, royal=(0,), zone_of=zone_of).tolist()[0]
            for p in (one_each, two_of_the_movers, none)]
    assert seen == [[1, 2], [4, 1], [4, 4]]


def test_her_search_holds_two_layers_read_in_zones_at_most_and_every_other_one_besides() -> None:
    """A layer on test is matched against hers, two at once: the search lets go of the first layer read in zones it was
    handed where a third comes, and of none read in none for it."""
    import json

    zoned = [json.dumps(_a_layer(CHESS, 8, 3, seed, zoned_by=4.0).as_weights()) for seed in (11, 12, 13)]
    plain = {**_a_layer(CHESS, 8, 3, 14).as_weights()}
    plain.pop("zones"), plain.pop("zoned")
    engine.hold_layer("plain-one", json.dumps(plain))
    engine.hold_layer("zoned-one", zoned[0])
    engine.hold_layer("zoned-two", zoned[1])
    held = engine.hold_layer("zoned-three", zoned[2])
    assert {"plain-one", "zoned-two", "zoned-three"} <= set(held) and "zoned-one" not in held


def test_a_layer_let_go_of_before_her_search_asks_for_it_is_handed_over_again(monkeypatch) -> None:
    from core.agency import searching_by_kind as searching

    weights = replace(first_weights(CHESS), learned=_a_layer(CHESS, 8, 3, 21, zoned_by=4.0).as_weights())
    position = _met(CHESS, 2, 12)[-1]
    before = searching.search(CHESS, position, seconds=5.0, weights=weights, nodes=3000)
    # Another look hands over layers enough that hers is let go of, and this process still takes it to be held.
    import json

    for seed in (31, 32):
        engine.hold_layer(f"another-{seed}", json.dumps(_a_layer(CHESS, 8, 3, seed, zoned_by=4.0).as_weights()))
    assert searching._HELD_LAYERS.get(id(weights.learned)) is not None
    again = searching.search(CHESS, position, seconds=5.0, weights=weights, nodes=3000)
    assert (again.move, again.score) == (before.move, before.score)
