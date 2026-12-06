"""Whether a way of hers fits what she is thinking about is told of that way alone, however few or many she has.

By how far it stood out of the others, none could of eight or fewer, and a test of that had sixty made up so one could.
What her encoder made of 64 invented concerns, of everyday thoughts, and of what each of her 119 ways was for is kept
in tests/fixtures/what_fits_measured.npz, as it was made on 29 November 2026, and is read here by what she decides by.
"""
from __future__ import annotations

import asyncio
import json
import math
import random
import zlib
from pathlib import Path

import numpy as np
import pytest

from core.cognition import what_fits as fits
from core.cognition.what_fits import AHEAD, EVERYDAY, FITS, how_each_fits, what_fits

pytestmark = pytest.mark.unit

MEASURED = Path(__file__).parent / "fixtures" / "what_fits_measured.npz"


@pytest.fixture
def placed(monkeypatch):
    """Her encoder, as directions: each text where a test puts it, and any other in some direction of its own."""
    where: dict[str, np.ndarray] = {}

    def vectors(texts):
        return [where[t] if t in where else np.random.default_rng(zlib.crc32(t.encode())).standard_normal(64) for t in texts]

    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", vectors)
    rng = np.random.default_rng(1)
    for text in EVERYDAY:
        where[text] = rng.standard_normal(64)
    where["a thought"] = rng.standard_normal(64)
    return where


def _ways(placed, n: int, *, like: float = 0.0) -> dict[str, str]:
    """``n`` ways in directions of their own, the first of them near the thought, and the second as near it by ``like``."""
    rng = np.random.default_rng(2)
    purposes = {f"way {i}": f"what way {i} is for" for i in range(n)}
    for i, purpose in enumerate(purposes.values()):
        placed[purpose] = rng.standard_normal(64)
    placed["what way 0 is for"] = placed["a thought"] + 0.3 * rng.standard_normal(64)
    if n > 1 and like:
        placed["what way 1 is for"] = placed["what way 0 is for"] * like + (1 - like) * placed["what way 1 is for"]
    return purposes


@pytest.mark.parametrize("n", [1, 2, 4, 8, 9, 60, 300])
def test_one_that_fits_is_found_however_many_there_are_and_by_the_same_amount(placed, n):
    purposes = _ways(placed, n)
    name, how_well = what_fits("a thought", purposes)
    assert name == "way 0" and how_well == pytest.approx(how_each_fits("a thought", {"way 0": purposes["way 0"]})["way 0"], rel=1e-9)
    # Standing out of the others by 2.8 of their deviations, none can among eight or fewer, whatever it is.
    assert (math.sqrt(n - 1) >= 2.8) == (n >= 9)


def test_two_that_fit_alike_are_left_to_the_rest_of_her_mind(placed):
    purposes = _ways(placed, 5, like=1.0)
    both = how_each_fits("a thought", purposes)
    assert both["way 0"] > FITS and both["way 1"] > FITS and abs(both["way 0"] - both["way 1"]) < AHEAD
    assert what_fits("a thought", purposes) is None
    assert what_fits("a thought", {k: v for k, v in purposes.items() if k != "way 1"})[0] == "way 0"


def test_joint_role_reading_uses_one_encoder_observation_with_the_same_scores(placed, monkeypatch):
    from core.cognition import evidence_relevance

    purposes = _ways(placed, 9)
    parts = ("a thought", "another thought", "a thought", "")
    expected = {part: how_each_fits(part, purposes) for part in parts if part}
    original = evidence_relevance.vectors_if_ready
    reads = []

    def read(texts):
        reads.append(tuple(texts))
        return original(texts)

    monkeypatch.setattr(evidence_relevance, "vectors_if_ready", read)
    actual = fits.how_parts_fit(parts, purposes)
    assert list(actual) == list(expected)
    for part in expected:
        assert actual[part] == pytest.approx(expected[part], abs=1e-12)
    assert len(reads) == 1
    assert reads[0].count("a thought") == 1


def test_nothing_fits_where_nothing_is_near_or_nothing_is_thought_of_or_there_is_nothing_to_fit(placed):
    purposes = {f"way {i}": f"elsewhere {i}" for i in range(20)}
    assert what_fits("a thought", purposes) is None
    assert what_fits("  ", _ways(placed, 4)) is None and what_fits("a thought", {}) is None


def test_where_her_encoder_is_not_there_or_gives_what_cannot_be_read_nothing_is_said(monkeypatch):
    purposes = {"way": "what it is for"}
    for vectors in ([], [[1.0, 0.0]], [[float("nan")] * 2] * 52, [[1.0, 0.0]] * 52):
        monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", lambda texts, vectors=vectors: vectors)
        assert how_each_fits("a thought", purposes) == {} and what_fits("a thought", purposes) is None


def test_her_whole_mind_hears_it_where_she_has_a_few_ways(placed, monkeypatch):
    from core.cognition import invoking_herself as herself
    from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind

    purposes = _ways(placed, 3)
    heard = asyncio.run(ask_her_mind(Asked(herself.KIND, tuple(purposes), situation={"what": "a thought", "ways": purposes},
                                           asks_her_sources=False)))
    (said,) = [answer for answer in heard.answers if answer.faculty == "what each way is for"]
    assert list(said.favours) == ["way 0"] and 0.5 <= said.favours["way 0"] <= 1.0


def test_everyday_thoughts_are_many_different_and_said_shortly():
    assert len(set(EVERYDAY)) == len(EVERYDAY) == 50 and all(3 <= len(one.split()) <= 8 for one in EVERYDAY)


# ── as measured, with what her encoder made ─────────────────────────────────


@pytest.fixture
def measured(monkeypatch):
    held = np.load(MEASURED)
    meta = json.loads(str(held["meta"]))
    assert tuple(meta["everyday"]) == EVERYDAY, "they are what was measured"
    where = dict(zip(EVERYDAY, held["everyday"], strict=True))
    where.update(zip((what for what, _ways in meta["concerns"]), held["concerns"], strict=True))
    where.update(zip(meta["purposes"].values(), held["purposes"], strict=True))
    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", lambda texts: [where[t].astype(float) for t in texts])
    return meta


def _over(meta, concerns, size: int, times: int) -> tuple[float, float, float]:
    """How often what a concern is for is found with it among ``size`` ways, how often another is taken for it, and how
    often something is taken with everything it is for left out."""
    pick, purposes = random.Random(size), meta["purposes"]
    found = wrong = without = n = 0
    for what, meant in concerns:
        others = [name for name in purposes if name not in meant]
        for _ in range(times):
            some = [*pick.sample(others, min(size - 1, len(others))), pick.choice(meant)] if size < len(purposes) else list(purposes)
            taken = what_fits(what, {name: purposes[name] for name in some})
            found += taken is not None and taken[0] in meant
            wrong += taken is not None and taken[0] not in meant
            without += what_fits(what, {name: purposes[name] for name in pick.sample(others, min(size, len(others)))}) is not None
            n += 1
    return found / n, wrong / n, without / n


@pytest.mark.parametrize(("size", "found", "wrong", "without"), [(4, 0.33, 0.02, 0.06), (20, 0.29, 0.03, 0.08), (119, 0.33, 0.0, 0.05)])
def test_by_the_half_it_was_not_settled_on_it_finds_what_it_was_measured_to(measured, size, found, wrong, without):
    held_out = [(what, meant) for what, meant in measured["concerns"][1::2] if meant[0]]
    assert len(held_out) == 24
    got = _over(measured, held_out, size, 6 if size < 119 else 1)
    assert got[0] >= found and got[1] <= wrong and got[2] <= without, got


def test_for_what_reaches_beyond_her_own_nothing_wrong_was_taken_in_either_half(measured):
    """The bar was settled on both halves, so this is what it was settled on, and says nothing of others."""
    taken = [0, 0, 0]
    for what, meant in measured["concerns"]:
        purposes = measured["purposes"]
        found = what_fits(what, purposes, ahead=fits.SURELY_AHEAD)
        taken[0] += found is not None and found[0] in meant
        taken[1] += found is not None and found[0] not in meant
        if meant[0]:
            taken[2] += what_fits(what, {name: p for name, p in purposes.items() if name not in meant}, ahead=fits.SURELY_AHEAD) is not None
    assert taken == [11, 0, 0]


def test_nothing_is_taken_for_what_none_of_them_is_for(measured):
    nothing = [what for what, meant in measured["concerns"] if not meant[0]]
    assert len(nothing) == 16 and [what for what in nothing if what_fits(what, measured["purposes"])] == []


def test_none_of_what_was_thought_of_was_said_by_anybody():
    """Every concern was made up for this, and names nobody."""
    meta = json.loads(str(np.load(MEASURED)["meta"]))
    assert len(meta["concerns"]) == 64 and not any(name in what for what, _meant in meta["concerns"] for name in ("Bryan", "Aura"))
    assert fits.__doc__ and "64 invented concerns" in fits.__doc__
