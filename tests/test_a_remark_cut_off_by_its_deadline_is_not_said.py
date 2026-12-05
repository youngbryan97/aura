"""A remark of hers that her model did not end is not said (core/brain/her_unprompted_turn._she_ended_it).

LIVE 5 December 2026, 16:21:19 UTC, in a game against Stockfish: "[MLX] Generation ... ended by deadline_exceeded after
partial output (1834 chars)", and one second later the chat had it as her remark. It was her model reading the facts
of the turn back to itself and calling her "the user". The check that holds back a cut turn asked her worker's receipt
for ``ended_by_the_model``. The worker set it and never sent it, so the check had not fired once in the log since 29
November, and its own test stood in a receipt that carried it.
"""
from __future__ import annotations

import pytest

from core.brain.her_unprompted_turn import _she_ended_it
from core.brain.llm.mlx_worker_surface_quality import _surface_generation_control_receipt

pytestmark = pytest.mark.unit


class _Client:
    def __init__(self, receipt: dict) -> None:
        self.receipt = receipt

    def get_last_surface_control_receipt(self) -> dict:
        return dict(self.receipt)


@pytest.mark.parametrize("stop,ended", [("deadline_exceeded", False), ("soft_cancelled", False),
                                        ("max_tokens", False), ("eos", True), ("configured_stop", True)])
def test_her_worker_sends_whether_her_model_ended_the_turn(stop: str, ended: bool) -> None:
    from core.brain.llm.mlx_client import _sanitize_surface_control_receipt
    from core.brain.llm.mlx_worker_surface_quality import the_model_ended_its_turn

    state = {"generation_stop_reason": stop, "ended_by_the_model": the_model_ended_its_turn(stop)}
    sent = _sanitize_surface_control_receipt(_surface_generation_control_receipt({}, state))
    assert sent["ended_by_the_model"] is ended
    assert _she_ended_it(_Client(sent), "a test") is ended


@pytest.mark.parametrize("stop,ended", [("deadline_exceeded", False), ("eos", True)])
def test_what_ended_it_is_read_where_a_worker_did_not_send_the_answer(stop: str, ended: bool) -> None:
    """A worker started before the field was sent still names what ended the generation."""
    assert _she_ended_it(_Client({"generation_stop_reason": stop}), "a test") is ended


def test_nothing_known_of_how_it_ended_is_not_taken_for_a_cut() -> None:
    assert _she_ended_it(_Client({}), "a test") is True
