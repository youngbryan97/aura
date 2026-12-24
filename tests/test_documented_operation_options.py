"""A tool's declared choices can be addressed in an ordinary request."""

from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from core.cognition.operation_requests import read_operations
from core.skills.base_skill import BaseSkill

pytestmark = pytest.mark.usefixtures("grammars_loaded")


class BookletInput(BaseModel):
    m8: Literal["folio", "wide folio", "square"]
    c9: int = Field(ge=1, le=20)


class Booklet(BaseSkill):
    name = "booklet_width"
    description = "Compute a folio width. The cover format is m8 and the copy count is c9."
    input_model = BookletInput
    effect_scope = "pure_compute"

    async def execute(self, params, context):
        task = self.given(params)
        width = {"folio": 210, "wide folio": 297, "square": 240}[task.m8] * task.c9
        return {"ok": True, "value": width, "message": str(width), "effect_verified": True}


def catalog():
    return {Booklet.name: SimpleNamespace(
        name=Booklet.name, enabled=True, skill_class=Booklet, description=Booklet.description,
        effect_scope=Booklet.effect_scope, input_model=BookletInput, schema_def=BookletInput.model_json_schema(),
    )}


@pytest.mark.parametrize("words", [
    "Compute a folio width with cover format wide folio and a copy count of three.",
    "Compute a folio width using wide folio as the cover format and three as the copy count.",
    'Compute a folio width with cover format "wide folio" and copy count of 3.',
    "With cover format wide folio and copy count of 3, compute a folio width.",
])
def test_a_documented_operation_reads_its_own_options_and_user_values(words):
    asked, = read_operations(words, catalog())
    assert asked.arguments == {"m8": "wide folio", "c9": 3}
    assert asked.pending is None


@pytest.mark.parametrize("words", [
    "Compute a folio width with cover format wide folio or square and copy count of 3.",
    "Compute a folio width with cover format superwide folio and copy count of 3.",
    "Compute a folio width with cover format square-ish and copy count of 3.",
    "Compute a folio width with wide folio and copy count of 3.",
    "Suppose we compute a folio width with cover format wide folio and copy count of 3.",
    'She wrote, “Compute a folio width with cover format wide folio and copy count of 3.”',
])
def test_options_cannot_supply_a_role_or_turn_reported_speech_into_an_act(words):
    assert not read_operations(words, catalog())


def test_one_missing_option_can_be_filled_by_an_exact_bare_reply():
    from interface.routes.chat_operation_continuation import _advance_operation

    asking, = read_operations("Compute a folio width with a copy count of 3.", catalog())
    assert asking.pending and asking.pending.missing == {"m8"}
    replied, _, gap = _advance_operation(asking, "Wide folio?")
    assert gap or replied is None or replied.arguments is None
    replied, _, gap = _advance_operation(asking, "wide folio.")
    assert not gap and replied.arguments == {"m8": "wide folio", "c9": 3}


def test_a_request_can_supply_only_a_documented_choice_without_quotes_or_digits():
    asked, = read_operations("Compute a folio width with cover format square.", catalog())
    assert asked.pending and asked.pending.missing == {"c9"}
    assert asked.pending.observed == {"m8": "square"}


def test_a_request_can_supply_only_a_spoken_number_without_quotes_or_digits():
    asked, = read_operations("Compute a folio width with copy count of seven.", catalog())
    assert asked.pending and asked.pending.missing == {"m8"}
    assert asked.pending.observed == {"c9": 7}
