"""The first step that is wrong in somebody's working is named. The workings are made up here."""
from __future__ import annotations

import pytest

from core.cognition.a_working_gone_over import asked_for_the_mistake

BRACKETS = """You are an expert in brackets. Your task is to go over the steps of a working and find the first mistake in it.
Task: Complete the rest of the sequence, making sure that the parentheses are closed properly. Input: ( [ {
Thought 1: We should process each input one by one and keep track of the stack configuration.
Thought 2: stack: empty
Thought 3: ( ; stack: (
Thought 4: [ ; stack: ( [
Thought 5: { ; stack: %s
Thought 6: Now, we have reached the end. The final stack is "%s".
Thought 7: We will need to pop out "{", "[", "(" one by one in that order.
Thought 8: So, we need "}", "]", ")". So the answer is } ] ).
Q: Is there a mistake in this sequence? Write "No" if there are no mistakes, or the number N if there is a mistake in Thought N."""


@pytest.mark.parametrize(("stack", "final", "said"), [("( [ {", "( [ {", "No"), ("( {", "( {", "5"), ("( [ {", "( {", "6")])
def test_the_first_step_that_goes_wrong_is_named(stack, final, said):
    assert asked_for_the_mistake(BRACKETS % (stack, final)).answers[0][1] == said


def test_a_working_of_a_task_nobody_told_is_left_alone():
    assert asked_for_the_mistake("Thought 1: The cake looks done.\nThought 2: So I take it out.\nQ: Is there a mistake in this sequence? Write the number of the first wrong thought.") is None
