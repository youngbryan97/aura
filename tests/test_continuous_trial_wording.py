"""An explicit link between consecutive records can disambiguate their roles."""

from itertools import permutations

import pytest

from core.cognition.transition_account import decode_account
from core.cognition.worked_apart import passes_required_replay, settle_transition_account
from core.learning.constrained_wording import infer_record_wordings


def account(states, records, heading="I recorded one continuous run:"):
    inventory = [f'At “{state}” I could only “next”.' for state in states[:-1]]
    return "\n".join((*inventory, f'At “{states[-1]}” the trial ended.', heading, *records,
                      f'Can I guarantee reaching “{states[-1]}” from “{states[0]}”?'))


def entry(left, right, order, frame="ok {} via {} sorta {}"):
    fields = left, "next", right
    return frame.format(*(fields[i] for i in order))


@pytest.mark.parametrize("order", permutations(range(3)))
def test_chain_direction_comes_from_adjacency_and_requires_the_original_observation(order):
    states = ("fresh copy", "fixed", "packed", "issued")
    records = [entry(a, b, order) for a, b in zip(states, states[1:])]
    text = account(states, records)
    ordinary = account(states, records, "My trial notes:")
    assert decode_account(ordinary) is None
    model, method = decode_account(text)
    assert [(t.before, t.after) for t in model.observations] == list(zip(states, states[1:]))
    assert "continuous" in method
    result = settle_transition_account({"text": text})
    assert result[3]["status"] == "proved" and "repeating a choice" in result[2]
    assert passes_required_replay("finite transition account", {"text": text}, result)
    assert not passes_required_replay("finite transition account", {"text": ordinary}, result)
    assert decode_account(account(states, records[:2] + [entry("fixed", "issued", order)])) is None


def test_question_and_third_record_cannot_resolve_a_reversible_first_pair():
    states = ("start", "warm", "done")
    records = ["start xx next xx warm", "warm xx next xx start", "start xx next xx done"]
    assert decode_account(account(states, records)) is None


def test_a_followup_can_report_a_separate_trial_after_the_original_run_ended():
    from core.cognition.transition_account import learned_trial_reply, trial_reply, with_trial_reply

    states = ("sketch", "ready", "filed", "done")
    records = [entry(a, b, (0, 1, 2)) for a, b in zip(states, states[1:])]
    text = account(states, records).replace('At “sketch” I could only “next”.',
                                            'At “sketch” I could only “next” or “skip”.')
    gap = settle_transition_account({"text": text})[3]["next_observation"]
    assert gap["state"] == "sketch" and gap["action"] == "skip"
    for answer in (trial_reply('I reached “done”.', gap),
                   learned_trial_reply("ok sketch via skip sorta done", gap, text)):
        assert answer
        combined = with_trial_reply(text, answer)
        spec, _ = decode_account(combined)
        assert len(spec.observations) == 4 and spec.observations[-1].action == "skip"
        result = settle_transition_account({"text": combined})
        assert result[3]["status"] == "proved" and 'first action is "skip"' in result[2]
        assert passes_required_replay("finite transition account", {"text": combined}, result)
        assert decode_account(combined.replace("Separate trial: ", "")) is None


@pytest.mark.parametrize("one", permutations(range(3)))
@pytest.mark.parametrize("two", permutations(range(3)))
def test_joint_solution_of_interleaved_forms_keeps_distinct_checks(one, two):
    states = ("seed", "loose", "pinned", "wired", "read", "sent", "ready")
    records = [entry(a, b, two, "idk {} / {} / {}") if i % 2 else entry(a, b, one)
               for i, (a, b) in enumerate(zip(states, states[1:]))]
    text = account(states, records, "My continuous trial log:")
    spec, method = decode_account(text)
    assert [t.after for t in spec.observations] == list(states[1:])
    assert "continuous" in method
    records[4] = entry("wired", "sent", one)
    assert decode_account(account(states, records)) is None


def test_continuity_never_skips_over_a_held_out_or_unparsed_record():
    states = ("zero", "one", "two", "three", "four", "five", "six")
    first = ["zero xx next xx one", "one xx next xx two", "two xx next xx three"]
    # The first B pair is reversible. Only the join from A's held-out
    # record or the last B entry could rescue it.
    second = ["three yy next yy four", "four yy next yy three", "three yy next yy six"]
    assert decode_account(account(states, first + second)) is None
    assert decode_account(account(states, first + ["then I reset it"])) is None
    trial = 'At “four” I tried “next” and reached “five”.'
    assert decode_account(account(states, [first[0], trial, *first[1:]])) is None


def test_ledger_balances_are_a_second_domain_with_two_linked_quantities():
    # A journal of balances in two separate accounts, with no actions.
    fields = {"opened": "abcd", "closed": "abcd", "held": "pqrs", "released": "pqrs"}
    records = ["p a q b", "q b r c", "r c s d"]
    links = (("closed", "opened"), ("released", "held"))
    wording = infer_record_wordings(fields, {}, records, adjacent_fields=links)
    assert wording.read(records[2]) == {"opened": "c", "closed": "d", "held": "r", "released": "s"}
    for invalid in (links[:1], (("other", "held"),), (("closed", "opened"),) * 17):
        with pytest.raises(ValueError):
            infer_record_wordings(fields, {}, records, adjacent_fields=invalid)
    with pytest.raises(ValueError):
        infer_record_wordings(fields, {}, [*records[:2], "q c s d"], adjacent_fields=links)


def test_translate_only_a_distinguishing_training_record_and_never_add_it_as_an_event():
    from core.cognition.transition_account import transition_account_source, trial_reply, with_trial_reply

    states = ("fresh copy", "fixed", "packed", "issued")
    records = [entry(a, b, (2, 0, 1)) for a, b in zip(states, states[1:])]
    text = account(states, records, "My trial log:")
    assert decode_account(text) is None
    pending = settle_transition_account(transition_account_source(text))
    gap = pending[3]["next_observation"]
    assert pending[3]["status"] == "unresolved"
    assert gap == {"kind": "translate_record", "entry": 1, "record": records[0]}
    for nonanswer in ("Sure", "I reached “issued”.", "Only “next”.",
                      'She said “At fresh copy I tried next and reached fixed.”'):
        assert trial_reply(nonanswer, gap) is None
    report = trial_reply('At “fresh copy” I tried “next” and reached “fixed”', gap)
    combined = with_trial_reply(text, report)
    spec, _ = decode_account(combined)
    assert len(spec.observations) == 3
    result = settle_transition_account({"text": combined})
    assert result[3]["status"] == "proved"
    assert passes_required_replay("finite transition account", {"text": combined}, result)
    assert not passes_required_replay("finite transition account", {"text": text}, result)
    assert transition_account_source(combined + " " + report) is None
    assert transition_account_source(with_trial_reply(text, report.replace("fixed", "packed"))) is None
    assert transition_account_source(with_trial_reply(
        text, "Entry 3 means At “packed” I tried “next” and reached “issued”.",
    )) is None


def test_when_first_record_is_symmetric_the_second_can_be_the_distinguishing_one():
    from core.learning.constrained_wording import AmbiguousRecord

    fields = {"worker": {"Lee", "Ray"}, "reviewer": {"Lee", "Ray"}}
    rows = ["Lee : Lee", "Lee : Ray", "Ray : Lee"]
    with pytest.raises(AmbiguousRecord) as info:
        infer_record_wordings(fields, {}, rows)
    assert info.value.index == 1
    reading = infer_record_wordings(fields, {}, rows, translations={1: {"worker": "Ray", "reviewer": "Lee"}})
    assert reading.read(rows[2]) == {"worker": "Lee", "reviewer": "Ray"}
    for invalid in ({2: reading.read(rows[2])}, {1: {"worker": "Lee"}}, {-1: reading.read(rows[1])}):
        with pytest.raises(ValueError):
            infer_record_wordings(fields, {}, rows, translations=invalid)
