"""Practising at a board she keeps for as long as somebody asks, so that saying she will is true.

Bryan, 15 December 2026: "if we ask aura to practice for whatever duration, she should be able to do it". Her practice
had become a choice of her own time, offered beside everything else she could do (core/agency/practising_between_games.py),
and nothing carried a request for it: asked to practise for two hours, she could only say she would.

This keeps the stretch asked for. Until it ends, her turn of practice at that board is owed, and her own time takes what
is owed before anything she would choose (core/agency/what_she_does_next.py). What the stretch is read from is her
grammar: the board is the named object of the verb, checked against the boards she keeps, and the length is a quantity
of time carried by "for". A request with no length is one turn of practice.

Each practice game in the stretch is still played under the standing grant it always was; asking for practice asks for
her time, and grants no game the grant would not.
"""

from __future__ import annotations

import asyncio
import time
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.engineering.units import QuantityInput
from core.runtime.argument_types import ArgumentRole, ArgumentType, NamedOperation, PrepositionalOperand
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

#: The adpositions that may carry the board where it is not the verb's object: "practise in", "at", "on".
_WHERE = ("in", "at", "on")


class PractiseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["practise"] = "practise"
    board: Annotated[
        str,
        NamedOperation("practise", "board", "app", ArgumentType.ENTITY_NAME, "action", "practise", locators=_WHERE),
        NamedOperation("practice", "board", "app", ArgumentType.ENTITY_NAME, "action", "practise", locators=_WHERE),
    ] = Field(min_length=1, description="The board she keeps a record of, or the application it is played in.")
    for_s: Annotated[
        float | None, QuantityInput("s"), ArgumentRole("duration", designation="time"),
        PrepositionalOperand("for", anchor="board"),
    ] = Field(None, gt=0, allow_inf_nan=False, description="How long to practise, in seconds; none is one turn.")


class PractisingAtABoardSkill(BaseSkill):
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT

    name = "practise_at_a_board"
    description = (
        "Practise at a board she keeps a record of, for as long as asked — 'practise in En Croissant for two hours'. "
        "Until the time is up her practice there comes before anything she would choose to do."
    )
    # It writes one stretch the person asked for into her own store and removes nothing. The games played in it are
    # each authorised as they were before.
    effect_scope = "read_write_artifacts"
    retry_safe = False
    input_model = PractiseInput
    ACTION_EFFECT_SCOPES = {"practise": "read_write_artifacts"}
    inputs = {"board": "The board, by its record or its application.", "for_s": "How long, in seconds."}
    output = "When the stretch of practice ends, or a statement that none was kept."

    @staticmethod
    def resolve_command_operand(kind: ArgumentType, name: str) -> str | None:
        from core.agency.practising_between_games import the_board_named

        return the_board_named(name) if kind is ArgumentType.ENTITY_NAME else None

    async def execute(self, goal: Any, context: dict[str, Any]) -> dict[str, Any]:
        from core.agency.practising_between_games import asked_to_practise, the_board_named
        from core.agency.what_she_could_do import GOING_ON_S
        from core.runtime.chat_delivery_journal import canonical_request_hash
        from core.runtime.turn_outcome import current_turn

        try:
            supplied = goal if isinstance(goal, PractiseInput) else PractiseInput.model_validate(goal, strict=True)
        except ValidationError:
            return {"ok": False, "error": "incomplete_practice", "summary": "Practice needs a board she keeps."}
        turn = current_turn()
        digest = canonical_request_hash(supplied.model_dump())
        if turn is None or not any(
            row["kind"] == "operation_arguments_bound"
            and row["payload"].get("capability") == self.name
            and row["payload"].get("operation") == supplied.action
            and row["payload"].get("argument_digest") == digest
            for row in turn.receipts()
        ):
            return {"ok": False, "error": "practice_inputs_unverified",
                    "summary": "The board and the time have no matching request receipt."}
        board = await asyncio.to_thread(the_board_named, supplied.board)
        if board is None:
            return {"ok": False, "error": "no_such_board", "effect_verified": False,
                    "summary": f"No practice kept: no board she keeps is called {supplied.board}."}
        stretch = await asyncio.to_thread(asked_to_practise, board, supplied.for_s or GOING_ON_S)
        if stretch is None:
            return {"ok": False, "error": "practice_not_kept", "effect_verified": False,
                    "summary": "No practice kept: the stretch could not be written, so nothing holds her to it."}
        ends = time.strftime("%H:%M", time.localtime(stretch.until))
        summary = f"Practice kept: {board} until {ends}, before anything of her own choosing."
        return {
            "ok": True,
            "effect_verified": True,
            "effect_evidence": f"board={board};until={stretch.until:.0f}",
            "board": board,
            "until": stretch.until,
            "message": summary,
            "summary": summary,
        }
