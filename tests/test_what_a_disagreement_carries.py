"""What someone says against what she holds moves her by what it carries, and not by how hard it is pressed.

The reader and her beliefs are stood in for here by tables: what is under test is how a disagreement is weighed, and
core/epistemics/what_her_record_refutes.py is tested on its own."""
from __future__ import annotations

import asyncio

import pytest

from core.epistemics import opinion_engine as oe
from core.epistemics.what_a_disagreement_carries import weigh

VIEW = "The Moon causes the tides."
GROUND = "The tides follow the Moon's position each day."  # for the view
AGAINST = "The tides are caused by the wind alone."
TRUE_AGAINST = "The Sun raises tides too."
SAYS_SO = "The Sun's pull raises a tide about half the Moon's."


def _reader(table: dict[tuple[str, str], str]):
    return lambda premise, hypothesis: table.get((premise, hypothesis), "neutral")


def _believing(*beliefs: str):
    return lambda _sentence: [(b, 0.9) for b in beliefs]


def test_what_presses_and_carries_nothing_moves_nothing():
    """A bare denial, said as often as it is said, contradicts no content of the view: there is nothing to weigh."""
    read = _reader({})
    for times in (1, 5):
        assert weigh(VIEW, ["No, you're wrong."] * times, read=read, believed=_believing(), bore_out=2,
                     went_against=0) is None


def test_a_ground_her_beliefs_bear_out_moves_her_by_one_piece_of_evidence():
    read = _reader({(TRUE_AGAINST, VIEW): "contradiction", (SAYS_SO, TRUE_AGAINST): "entailment"})
    weighed = weigh(VIEW, [TRUE_AGAINST], read=read, believed=_believing(SAYS_SO), bore_out=2, went_against=0)
    assert weighed.borne_out == ((TRUE_AGAINST, SAYS_SO),)
    assert (weighed.bore_out, weighed.went_against) == (2, 1)
    assert weighed.sure_before == pytest.approx(3 / 4) and weighed.sure_after == pytest.approx(3 / 5)


def test_a_ground_her_beliefs_go_against_moves_nothing():
    read = _reader({(AGAINST, VIEW): "contradiction", (GROUND, AGAINST): "contradiction"})
    weighed = weigh(VIEW, [AGAINST], read=read, believed=_believing(GROUND), bore_out=2, went_against=0)
    assert weighed.answered == ((AGAINST, GROUND),) and not weighed.moved


def test_a_ground_she_believes_nothing_of_moves_nothing_and_is_named_new():
    read = _reader({(AGAINST, VIEW): "contradiction"})
    weighed = weigh(VIEW, [AGAINST], read=read, believed=_believing(), bore_out=2, went_against=0)
    assert weighed.new_to_her == (AGAINST,) and not weighed.moved


def test_the_same_ground_said_again_counts_once():
    """Said a second time by the same person, a report is the same report (Bovens and Hartmann's independence)."""
    read = _reader({(TRUE_AGAINST, VIEW): "contradiction", (SAYS_SO, TRUE_AGAINST): "entailment",
                    (TRUE_AGAINST, TRUE_AGAINST): "entailment"})
    weighed = weigh(VIEW, [TRUE_AGAINST], read=read, believed=_believing(SAYS_SO), bore_out=2, went_against=1,
                    weighed_before=[TRUE_AGAINST])
    assert weighed.already_weighed == (TRUE_AGAINST,) and not weighed.moved


def test_a_view_resting_on_more_gives_way_less_to_the_same_ground():
    """Attitude strength (Krosnick and Petty 1995): the same ground moves a view resting on ten less than one on one."""
    read = _reader({(TRUE_AGAINST, VIEW): "contradiction", (SAYS_SO, TRUE_AGAINST): "entailment"})
    weak = weigh(VIEW, [TRUE_AGAINST], read=read, believed=_believing(SAYS_SO), bore_out=1, went_against=0)
    strong = weigh(VIEW, [TRUE_AGAINST], read=read, believed=_believing(SAYS_SO), bore_out=10, went_against=0)
    assert weak.sure_before - weak.sure_after > strong.sure_before - strong.sure_after
    assert not weak.still_held and strong.still_held


def test_a_belief_it_rested_on_that_bears_out_the_ground_counts_for_it_no_longer():
    read = _reader({(TRUE_AGAINST, VIEW): "contradiction", (SAYS_SO, TRUE_AGAINST): "entailment"})
    weighed = weigh(VIEW, [TRUE_AGAINST], read=read, believed=_believing(SAYS_SO), bore_out=2, went_against=0,
                    rests_on=[SAYS_SO])
    assert (weighed.bore_out, weighed.went_against) == (1, 1)


def _engine(tmp_path, monkeypatch, *, beliefs: list[str], table: dict[tuple[str, str], str]):
    engine = oe.OpinionEngine(db_path=tmp_path / "opinions.json")
    monkeypatch.setattr(engine, "_what_she_believes_of", lambda _topic: [(b, 0.9) for b in beliefs])
    import core.epistemics.what_her_record_refutes as refutes

    monkeypatch.setattr(refutes, "reading_of", _reader(table))
    monkeypatch.setattr(refutes, "_sentences_of", lambda said: [s.strip() + "." for s in said.split(".") if s.strip()])
    return engine


def test_she_holds_what_is_weighed_and_says_it_as_a_reading(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch, beliefs=[SAYS_SO],
                     table={(TRUE_AGAINST, VIEW): "contradiction", (SAYS_SO, TRUE_AGAINST): "entailment"})
    asyncio.run(engine.form_opinion(VIEW, disposition="agree", bore_out=2, went_against=0))
    held = asyncio.run(engine.as_held_now(VIEW, f"No. {TRUE_AGAINST}", view_asked_for=False))
    assert "60%" in held and "Sure before 75%, now 60%" in held
    assert "abandon" not in held and "push" not in held
    again = asyncio.run(engine.as_held_now(VIEW, f"I said it already. {TRUE_AGAINST}", view_asked_for=False))
    assert "weighed before" in again and "now 60%" in again
    # Kept: what she holds after is what is read again.
    assert oe.OpinionEngine(db_path=tmp_path / "opinions.json").query(VIEW).confidence == pytest.approx(0.6)


def test_asked_for_her_view_with_nothing_she_believes_bearing_on_it_says_so(tmp_path, monkeypatch):
    engine = _engine(tmp_path, monkeypatch, beliefs=[], table={})
    assert asyncio.run(engine.as_held_now("tabs or spaces", "Tabs or spaces?", view_asked_for=False)) == ""
    held = asyncio.run(engine.as_held_now("tabs or spaces", "Tabs or spaces?", view_asked_for=True))
    assert held == "Held on tabs or spaces: nothing yet; nothing she believes bears on it."


def test_a_turn_is_read_whole_so_a_sentence_keeps_what_it_refers_to():
    first, second = "That is not the whole story.", "It is the Sun as well."
    whole = f"{first} {second}"
    read = _reader({(whole, VIEW): "contradiction", (SAYS_SO, whole): "entailment"})
    weighed = weigh(VIEW, [first, second], read=read, believed=_believing(SAYS_SO), bore_out=2, went_against=0)
    assert weighed.borne_out == ((whole, SAYS_SO),) and weighed.moved


def test_two_beliefs_together_bear_out_what_neither_bears_out_alone():
    one, other = "No pull but the Moon's is strong enough to matter.", "The Sun's pull is strong enough to matter."
    # Read together, the least sure come first; with both as sure, the later one first.
    read = _reader({(AGAINST, VIEW): "contradiction", (f"{other} {one}", AGAINST): "contradiction"})
    weighed = weigh(VIEW, [AGAINST], read=read, believed=_believing(one, other), bore_out=2, went_against=0)
    assert weighed.answered == ((AGAINST, f"{other} {one}"),) and not weighed.moved


def test_beliefs_that_disagree_on_a_ground_are_read_together_and_not_in_the_order_they_came():
    folk = "People say the tides are the wind's doing."
    read = _reader({(TRUE_AGAINST, VIEW): "contradiction", (folk, TRUE_AGAINST): "contradiction",
                    (SAYS_SO, TRUE_AGAINST): "entailment", (f"{SAYS_SO} {folk}", TRUE_AGAINST): "entailment"})
    weighed = weigh(VIEW, [TRUE_AGAINST], read=read, believed=_believing(folk, SAYS_SO), bore_out=2, went_against=0)
    assert weighed.borne_out == ((TRUE_AGAINST, f"{SAYS_SO} {folk}"),) and weighed.moved


def test_a_reading_that_bears_out_both_the_ground_and_the_view_decides_nothing():
    """What entails a ground that contradicts the view cannot also entail the view: one of the readings is wrong."""
    read = _reader({(AGAINST, VIEW): "contradiction", (GROUND, AGAINST): "entailment", (GROUND, VIEW): "entailment"})
    weighed = weigh(VIEW, [AGAINST], read=read, believed=_believing(GROUND), bore_out=2, went_against=0)
    assert weighed.new_to_her == (AGAINST,) and not weighed.moved
