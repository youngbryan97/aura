"""Declared options are spans in the request, with their original text."""

from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel

from core.cognition.documented_options import CHOICE, text_options, with_documented_options
from core.cognition.values_in_words import exact_in


class Formats(BaseModel):
    a: Literal["folio", "wide folio", "square"]
    z: str


def test_registrations_supply_only_finite_values_and_owner_words_supply_spans():
    said = 'Arrange a folio with template wide folio and caption "square".'
    offset = said.index(" with ")
    chosen, caption = with_documented_options(Formats, said, exact_in(said, ()), bounds=(offset, len(said)))
    assert chosen.sort == CHOICE and chosen.value == "wide folio"
    assert said[slice(*chosen.at)] == chosen.value
    assert caption.sort == "quoted words" and caption.value == "square"


def test_choice_recovery_treats_hyphenated_words_and_hypotheticals_as_ineligible():
    for said in ("square-ish", "Suppose it were square.", '"Arrange it as square."'):
        assert with_documented_options(Formats, said, (), bounds=(0, len(said))) == ()


def test_unconstrained_and_mixed_fields_supply_no_text_options():
    assert text_options(str) == text_options(Literal["folio", 1]) == ()
    registry = SimpleNamespace(model_fields={"x": SimpleNamespace(annotation=str)})
    assert with_documented_options(registry, "folio", (), bounds=(0, 5)) == ()
