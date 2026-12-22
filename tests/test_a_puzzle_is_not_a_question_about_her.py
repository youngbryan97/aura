"""A long task that says "you" in one sentence and "really" in another asks nothing about her or the person.

21 December, practice run: a block-stacking puzzle arrived with six of her test records and a line of her own beliefs,
offered as something she knew about the person's "actions". 7,200 characters stood in front of a 2,800-character task.
"""
from __future__ import annotations

import pytest

from core.self import person_facts
from core.self.person_facts import needed_person_fact, person_fact_block
from core.self.what_is_established import asks_what_is_established

PUZZLE = (
    "I am playing with a set of blocks. I have the following restrictions on my actions:\n"
    "I can only unstack a block from on top of another block if the block I am unstacking was really on top of the "
    "other block.\nOnce I put down a block, my hand becomes empty.\n"
    "Once you stack a block on top of a second block, the second block is no longer clear.\n"
    "My goal is to have the red block on top of the blue block."
)


class _Graph:
    self_node_id = "AURA_SELF"

    def get_beliefs(self):
        return {"AURA_SELF->I should refuse actions that end me": {"confidence": 0.95},
                "Bryan->sister": "her name is Rosa"}


def test_the_rules_of_a_puzzle_reach_neither_record():
    assert not asks_what_is_established(PUZZLE)
    assert needed_person_fact(PUZZLE) == ""


@pytest.mark.parametrize("asked", [
    "You are good at chess. Do you really have a world model or is that marketing?",
    "I read the page twice. You cannot extend your own representation language.",
])
def test_a_challenge_to_her_is_still_heard_among_other_sentences(asked):
    assert asks_what_is_established(asked)


def test_a_question_that_needs_a_fact_about_the_person_is_still_heard_after_a_statement():
    assert needed_person_fact("I am planning a party. What's my sister's name?").startswith("your sister")


def test_what_she_believes_of_herself_is_not_offered_as_knowledge_of_the_person(monkeypatch):
    from core.container import ServiceContainer

    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: _Graph() if name == "belief_graph" else default))
    assert person_facts._known_about_person() == ["Bryan->sister: her name is Rosa"]
    assert person_fact_block("What are my actions?") == ""
    assert "Rosa" in person_fact_block("What's my sister's name?")
