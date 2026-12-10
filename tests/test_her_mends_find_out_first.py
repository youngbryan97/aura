"""What her mend loop finds out about failing tests before and after a mend (core/making/investigating.py)."""
from __future__ import annotations

from core.making.code_parts import BEFORE
from core.making.investigating import causes, contradicting, not_run_by
from core.making.trying import Result


def _failed(name: str, why: str = "", **over) -> Result:
    return Result(name, False, why, **over)


def test_tests_that_read_the_same_state_left_as_it_began_share_a_cause():
    """LIVE 7 December 2026 a plant tracker's three tests pressed the control that opened its form, and read its plants,
    which nothing had changed; one of them stopped on reading a plant that was not there."""
    failing = [
        _failed("A plant record holds a name", "Plant should be added", reads=("plants.find",)),
        _failed("A new plant can be added", "New plant should be added", reads=("plants.find", "plants.length")),
        _failed("Dates are stored as ISO strings", "Cannot read properties of undefined (reading 'last_watered')", broke=True,
                reads=("plants[0].last_watered",)),
        _failed("A date is shown as people write it", "no date shown", unseen=("1 December",)),
        _failed("Late plants come first", "reads back what it set", the_test=True, reads=("plants[0].id",)),
        Result("A plant can be watered", True, reads=("plants",)),
    ]
    found = causes(failing)
    assert [c.tests for c in found] == [("A plant record holds a name", "A new plant can be added", "Dates are stored as ISO strings"),
                                        ("A date is shown as people write it",)]
    assert "“plants”" in found[0].says and "stayed as it began" in found[0].says
    assert found[1].says == "", "a test alone shows nothing it shares"


def test_tests_whose_wanted_code_never_ran_or_that_stopped_on_one_error_share_a_cause():
    failing = [
        _failed("Saving keeps it", "not kept", untried=("save",)),
        _failed("Saving twice keeps both", "one kept", untried=("save", "store")),
        _failed("Opening shows it", "TypeError: x is null; it shows “Notes”", broke=True),
        _failed("Opening twice shows it", "TypeError: x is null; it shows “Notes Notes”", broke=True),
        _failed("Closing hides it", "TypeError: y is null", broke=True),
    ]
    found = {c.tests: c.says for c in causes(failing)}
    assert "“save”, and none of that ran" in found[("Saving keeps it", "Saving twice keeps both")]
    assert found[("Opening shows it", "Opening twice shows it")] == "each stopped the same way: TypeError: x is null"
    assert found[("Closing hides it",)] == ""


def test_a_cause_is_one_thing_every_test_of_it_shares_and_no_chain():
    """A shares where it stopped with B, and B a part of the state with C: the larger is taken, and C is left alone, for C
    shares nothing with A. LIVE 9 December 2026, offline, a vocabulary trainer's 25 failing tests went into one group of 13
    when tests were joined through what each shared with another."""
    failing = [
        _failed("A", "there is no “Word” to use"),
        _failed("B", "there is no “Word” to use", reads=("words.length",)),
        _failed("C", "not shown", reads=("words[0].name",)),
        _failed("D", "there is no “Word” to use"),
    ]
    assert [c.tests for c in causes(failing)] == [("A", "B", "D"), ("C",)]


def test_two_tests_no_version_held_together_contradict_and_the_one_fewer_agree_with_is_wrong():
    """LIVE 7 December 2026 a plant tracker's tests asked for a date as the day it was put in, and as the day before, which
    is how the program showed it: making one hold failed the other."""
    held_by = {"shown as put in": {"local"}, "history as shown": {"utc"}, "kept": {"local", "utc"},
               "named": {"local", "utc"}, "a day late": {"local"}}
    failed_by = {"shown as put in": {"utc"}, "history as shown": {"local"}, "a day late": {"utc"}}
    found = contradicting(held_by, failed_by)
    pairs = {(c.one, c.other) for c in found}
    assert ("history as shown", "shown as put in") in pairs
    c = next(c for c in found if {c.one, c.other} == {"history as shown", "shown as put in"})
    assert (c.right, c.wrong()) == ("shown as put in", "history as shown")
    assert (c.one_only, c.other_only) == (1, 1)
    # Two that some version held together never contradict.
    assert not any("kept" in (c.one, c.other) for c in found)
    # Where the versions that hold each agree with as many of the rest, neither is said to be wrong.
    even = contradicting({"a": {"v1"}, "b": {"v2"}, "c": {"v1", "v2"}}, {"a": {"v2"}, "b": {"v1"}})
    assert [(c.right, c.wrong()) for c in even] == [("", "")]
    # Only pairs with a test asked about, where some are named.
    assert contradicting(held_by, failed_by, among={"named"}) == []


def test_a_test_one_version_held_and_another_failed_is_no_contradiction_without_the_reverse():
    assert contradicting({"a": {"v1"}, "b": {"v2"}}, {"a": {"v2"}}) == []


def test_a_mend_that_changed_only_functions_its_tests_never_ran_is_found_so():
    before = {"update": "update(s, e) { s.n += 1; }", "view": "view(s, ui) { return ui.text(s.n); }",
              "label": "label(n) { return 'n=' + n; }", BEFORE + "shout": "function shout(n) { return n + '!'; }",
              BEFORE + "LIMIT": "const LIMIT = 3"}
    ran = [_failed("counts up", ran=("initial", "update", "view")), Result("shows it", True, ran=("view",))]
    after = {**before, "label": "label(n) { return 'count ' + n; }"}
    assert not_run_by(before, after, ran, ["counts up"]) == (["label"], ["initial", "update", "view"])
    # A function written before the object is called by its name, and nothing sees whether it ran.
    assert not_run_by(before, {**before, BEFORE + "shout": "function shout(n) { return n + '?'; }"}, ran, ["counts up"]) is None
    # What it changed ran.
    assert not_run_by(before, {**before, "update": "update(s, e) { s.n += 2; }"}, ran, ["counts up"]) is None
    # A value read by what runs may change what runs: nothing is said.
    assert not_run_by(before, {**before, BEFORE + "LIMIT": "const LIMIT = 4"}, ran, ["counts up"]) is None
    # Nothing changed, or nothing known of what ran.
    assert not_run_by(before, before, ran, ["counts up"]) is None
    assert not_run_by(before, after, [_failed("counts up")], ["counts up"]) is None


def test_what_she_found_out_is_kept_in_her_work_and_told_in_chat():
    from core.understanding.workbench import Work

    work = Work("w", "loaves")
    work.investigated("Do these tests press the control that does what their rule says?", "each tried again pressing another",
                      "2 hold so, and nothing that held fails.")
    row = work.seen()["happened"][-1]
    assert (row["what"], row["asked"], row["found"]) == ("investigated", "Do these tests press the control that does what their rule says?",
                                                         "2 hold so, and nothing that held fails.")
