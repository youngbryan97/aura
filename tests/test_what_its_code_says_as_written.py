"""What a program's code says as it is written, read from its tree: a loop counting along one list that takes out of another at
those places (core/making/wrong_as_written.py)."""
from __future__ import annotations

import pytest

from core.making.wrong_as_written import taken_by_the_places_of_another

pytest.importorskip("tree_sitter_javascript")


def test_sparks_that_take_apples_with_them_are_read_from_the_code():
    """LIVE 30 November 2026 Hedgehog Hill: its score 30 seconds into play was 10 this way, and 200 with `s.particles`."""
    code = ("({ update_particles(s, dt) { for (let i = s.particles.length - 1; i >= 0; i--) { const p = s.particles[i]; "
            "if (p.life <= 0) { s.apples.splice(i, 1); } } } })")
    assert taken_by_the_places_of_another(code) == [
        "in update_particles, a loop counting along `s.particles` takes out of `s.apples` at those places (`s.apples.splice(i, 1)`): "
        "the places are `s.particles`'s"]
    assert taken_by_the_places_of_another(code.replace("s.apples.splice", "s.particles.splice")) == []


@pytest.mark.parametrize("code", [
    "({ u(s) { s.items.forEach((x, i) => { if (x.gone) s.other.splice(i, 1); }); } })",
    "({ u(s) { for (let i = 0; i < s.a.length; i++) { s.b.splice(i, 1); } } })",
])
def test_counting_up_or_each_with_its_place_is_read_the_same(code):
    assert len(taken_by_the_places_of_another(code)) == 1


@pytest.mark.parametrize("code", [
    # A name given to the list in its function is the list.
    "({ u(s) { const ps = s.particles; for (let i = ps.length - 1; i >= 0; i--) { if (ps[i].life <= 0) s.particles.splice(i, 1); } } })",
    # Lists kept side by side, each taken out of at the same place.
    "({ u(s) { for (let i = 0; i < s.names.length; i++) { if (!s.names[i]) { s.names.splice(i, 1); s.scores.splice(i, 1); } } } })",
    # What cannot be read says nothing.
    "({ u(s) { for (let i = 0; i < ",
])
def test_what_is_taken_out_by_its_own_places_or_cannot_be_read_is_left_alone(code):
    assert taken_by_the_places_of_another(code) == []
