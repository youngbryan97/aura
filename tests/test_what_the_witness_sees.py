"""The witness reads what stayed, came back, arrived, left and moved off the record."""

from __future__ import annotations

from math import comb

import pytest

from core.consciousness.phenomenological_experiencer import (
    AttentionSchema,
    ExperientialContinuityEngine,
    PhenomenalMoment,
    PhenomenalSelfModel,
    Quale,
)
from core.consciousness.what_the_witness_sees import what_a_series_shows, what_the_witness_sees


def test_what_stayed_came_back_arrived_and_left():
    seen = what_a_series_shows(
        {
            "on": [{"a"}, {"a"}, {"a"}, {"a"}, {"a"}, {"a"}],
            "felt": [{"x"}, {"y"}, {"x"}, {"y"}, {"x"}, {"y"}],
            "kind": [{"p"}, {"p"}, {"p"}, {"q"}, {"q"}, {"q"}],
        }
    )
    assert ("on", "a") in seen.stayed
    assert ("felt", "x", 2) in seen.came_back and ("felt", "y", 2) in seen.came_back
    assert ("kind", "q") in seen.arrived
    assert ("kind", "p") in seen.left
    assert not any(field == "on" for field, *_ in seen.came_back)


def test_a_number_moved_only_when_every_later_moment_is_past_every_earlier_one():
    seen = what_a_series_shows(
        {"on": [{"a"}] * 8},
        {
            "up": [0.1, 0.2, 0.15, 0.12, 0.3, 0.4, 0.35, 0.5],
            "down": [0.9, 0.8, 0.85, 0.7, 0.2, 0.1, 0.3, 0.25],
            "mixed": [0.1, 0.5, 0.2, 0.4, 0.3, 0.45, 0.15, 0.6],
            "flat": [0.0] * 8,
        },
    )
    moved = {c.field: c for c in seen.changed}
    assert set(moved) == {"up", "down"}
    assert moved["up"].way == "rose" and moved["down"].way == "fell"
    assert moved["up"].one_in == comb(8, 4) == 70
    assert moved["up"].earlier == pytest.approx(0.1425)
    assert moved["up"].later == pytest.approx(0.3875)


def test_an_odd_stretch_leaves_its_middle_moment_out_of_both_halves():
    seen = what_a_series_shows({"k": [{"p"}, {"p"}, {"q"}, {"r"}, {"r"}]})
    assert ("k", "r") in seen.arrived and ("k", "p") in seen.left
    assert not any(label == "q" for _, label in seen.arrived + seen.left)


def test_moments_with_no_value_are_left_out_of_a_comparison():
    seen = what_a_series_shows({"on": [{"a"}] * 4}, {"v": [None, 0.1, 0.5, None]})
    assert [(c.field, c.way, c.one_in) for c in seen.changed] == [("v", "rose", 2)]


def test_fewer_than_two_moments_say_nothing():
    seen = what_a_series_shows({"on": [{"a"}]})
    assert not seen.anything and seen.said() == ""


def test_fields_must_agree_on_how_many_moments_there_were():
    with pytest.raises(ValueError):
        what_a_series_shows({"on": [{"a"}, {"a"}]}, {"v": [0.1]})


def _moment(at: float, focus: str, domain: str, quality: str, intensity: float) -> PhenomenalMoment:
    return PhenomenalMoment(
        timestamp=at,
        attention_schema=AttentionSchema(focus, "quiet", domain, intensity),
        qualia=[Quale(domain=domain, quality=quality, valence=0.0, arousal=0.3, intensity=intensity,
                      source_content="")],
        narrative_thread="",
        emotional_tone="neutral",
        substrate_velocity=0.0,
    )


def test_the_phenomenal_reading_names_her_moments_fields():
    moments = [
        _moment(100.0 + 30 * i, "an inner cognitive event", "cognitive",
                ("understanding settling", "thinking slowly and well")[i % 2], 0.4 + 0.05 * i)
        for i in range(8)
    ]
    seen = what_the_witness_sees(moments)
    assert ("attention on", "an inner cognitive event") in seen.stayed
    assert ("tone", "neutral") in seen.stayed
    assert {label for _, label, _ in seen.came_back} == {
        "understanding settling", "thinking slowly and well"
    }
    assert {c.field for c in seen.changed} == {"attention", "felt strength"}
    assert seen.seconds == pytest.approx(210.0)
    said = seen.said()
    assert "Over 8 moments in 4 minutes." in said
    assert "Attention rose in every later moment" in said
    assert "1 in 70 by chance" in said


def test_the_witness_reads_only_what_it_has_not_yet_seen():
    continuity = ExperientialContinuityEngine()
    psm = PhenomenalSelfModel()
    for i in range(4):
        continuity.add_moment(_moment(10.0 + i, "a", "cognitive", "steady", 0.5))
    first = psm.run_witness_reflection(continuity=continuity)
    assert first.startswith("Over 4 moments")
    assert psm.to_dict()["witness_seen"]["moments"] == 4

    continuity.add_moment(_moment(20.0, "b", "volitional", "inclined", 0.7))
    assert psm.run_witness_reflection(continuity=continuity) == ""
    assert psm.witness_string == first, "one new moment leaves the last observation standing"

    continuity.add_moment(_moment(21.0, "b", "volitional", "inclined", 0.7))
    second = psm.run_witness_reflection(continuity=continuity)
    assert second.startswith("Over 2 moments")
    assert ("attention on", "b") in [tuple(x) for x in psm.to_dict()["witness_seen"]["stayed"]]
