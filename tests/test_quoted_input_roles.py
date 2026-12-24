"""Synthetic unfamiliar forms. Pointer scores deliberately prefer the wrong order."""
import hashlib
from dataclasses import replace

import pytest
from pydantic import BaseModel, Field

from core.cognition.reading_a_request import WAITS, _given_to, _placed, _Way
from core.cognition.units_asked_about import nominal_role
from core.cognition.values_in_words import exact_in
from core.cognition.what_each_input_is import held_in
from core.language.pointing_at_words import Pointed
from core.runtime.what_is_wanted import Wanted


pytestmark = pytest.mark.usefixtures("grammars_loaded")


class _Pair(BaseModel):
    x: str
    y: str


class _Short(_Pair):
    y: str = Field(max_length=4)


_WAY = _Way("mix", _Pair, "", "", Wanted("Someone wants two materials paired.", ("x", "y")),
            {"x": "Which pigment?", "y": "Which binder?"})
_SAID = 'Use “amber” as the binder and “quartz” as the pigment.'


def _claims(said=_SAID):
    first, second = exact_in(said, ())
    digest = hashlib.sha256(said.encode()).hexdigest()
    return [replace(first, role_designation="binder", utterance_digest=digest),
            replace(second, role_designation="pigment", utterance_digest=digest)]


def _read(held, way=_WAY, said=_SAID):
    exact = exact_in(said, held)

    def point(text, questions):
        assert text == said and questions[-1] == WAITS
        spans = tuple(one.at for one in exact)
        return [Pointed(spans, scores, scores, 0.) for scores in ((10., 0.), (0., 10.))] + [Pointed((), (), (), 0.)]

    return _given_to(way, said, held, exact, 10., point)


def test_addressed_values_beat_inverted_pointers_and_field_order():
    held = _claims()
    backwards = replace(_WAY, wanted=replace(_WAY.wanted, needs=("y", "x")))
    for way in (_WAY, backwards):
        read = _read(held, way)
        assert read and not read.open and read.given == {"x": "quartz", "y": "amber"}


def test_request_appositions_reach_binding_through_the_real_grammar():
    said = 'Pair binder “flax” with pigment “dawn”.'
    read = _read(held_in(said), said=said)
    assert read and not read.open and read.given == {"x": "dawn", "y": "flax"}


def test_same_field_twice_conflicting_evidence_or_no_typed_fit_declines():
    first, second = _claims()
    assert _read([first, replace(second, role_designation="binder")]) is None
    assert _read([first, replace(second, role_label="binder")]) is None
    assert _read([first, replace(second, role_designation="sealant")]) is None
    assert _read([first, second], replace(_WAY, form=_Short)) is None
    duplicate = replace(_WAY, asked_for={"x": "Which binder?", "y": "Which binder?"})
    assert _read([first, second], duplicate) is None
    assert _placed(duplicate, exact_in(_SAID, ()), {}, held=[first, second]) is not None


@pytest.mark.parametrize("change", [
    {"outside": True}, {"source": "another page"}, {"utterance_digest": "stale"}, {"asks": True}, {"reference": True},
])
def test_foreign_claims_do_not_control_the_assignment(change):
    said = 'Mix "amber" and "quartz".'
    read = _read([replace(one, **change) for one in _claims(said)], said=said)
    assert read and read.given == {"x": "amber", "y": "quartz"}


def test_ask_for_a_whole_unambiguous_nominal():
    assert nominal_role("Which binder?") == "binder"
    assert nominal_role("What is the pigment?") == "pigment"
    assert not nominal_role("Which label is the old one?")
    assert not nominal_role("Which shade or pigment?")
