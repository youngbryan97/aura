"""Starting again clears the verdict that nothing answers.

Measured live on 2026-08-26: she noticed a finished game, decided the attempt
was over, clicked New Game — and then made no move at all for the rest of the
run, because while that verdict stood she was only ever offered the ways out.
"""

from __future__ import annotations

from screen_pursuit_support import pursuit_function_source, pursuit_source

from core.perception.where_it_responds import Responsive


def _dead() -> Responsive:
    state = Responsive()
    state.unanswered = Responsive.DEAD_AFTER
    return state


def test_a_dead_world_says_so():
    assert _dead().nothing_answers()


def test_starting_again_clears_it():
    state = _dead()
    state.began_again()
    assert not state.nothing_answers()


def test_where_things_happen_still_holds_across_a_restart():
    state = _dead()
    state.answered = {(50, 50): 6}
    state.regardless = {(50, 50): 1}
    state.effective = 6
    state.idle = 2
    state.began_again()
    assert state.answered == {(50, 50): 6}
    assert state.effective == 6
    assert state.settled()


def test_it_can_die_again_afterwards():
    state = _dead()
    state.began_again()
    state.unanswered = Responsive.DEAD_AFTER
    assert state.nothing_answers()


# ── and deciding to start again is not starting again ────────────────────

from pathlib import Path  # noqa: E402

SOURCE = pursuit_source()
# The decision, on its own. Ordering has to be read inside one function: the
# concatenated pursuit holds several modules now, and an index comparison
# across them compares where two files happen to sit.
DECISION = pursuit_function_source("decide_the_next_move")
# The restart itself, whole: a slice of a fixed length ran short of its counting once the restart also booked a
# press that did not take (5 December 2026).
RESTART = pursuit_function_source("begin_again")


def test_the_verdict_is_not_cleared_when_she_merely_decides_to_restart():
    """A click that landed on nothing left her believing the world was fresh."""
    # From the decision onwards. Searching the whole file found the FIRST
    # began_again in it, which belongs to the branch that gets her window
    # back after something covered it — a different repair, hundreds of lines
    # earlier — so the ordering this protects was never being read at all.
    decides = DECISION.index('intending["value"] = START_OVER')
    clicks = DECISION.index("clicked = await click_normalized(", decides)
    clears = DECISION.index('responds["state"].began_again()', decides)
    assert decides < clicks < clears


def test_the_screen_is_read_again_before_anything_is_believed():
    assert "after = await observe()" in RESTART
    assert "now_showing.strip() == was_showing.strip()" in RESTART


def test_a_restart_that_did_not_take_is_reported_as_not_taking():
    assert "the restart did not take" in RESTART
    assert "return False" in RESTART


def test_and_it_is_only_counted_when_it_worked():
    counted = RESTART.index('restarts["count"] += 1')
    checked = RESTART.index("now_showing.strip() == was_showing.strip()")
    assert checked < counted
