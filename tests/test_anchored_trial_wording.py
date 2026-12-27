"""A complete observation anchors omitted fields in a declared continuous run."""
from itertools import permutations

import pytest

from core.cognition.transition_account import (
    account_reading,
    decode_account,
    learned_trial_reply,
    trial_reply,
    with_trial_reply,
)
from core.cognition.worked_apart import passes_required_replay, settle_transition_account
from core.learning.constrained_wording import AnchoredForm, anchored_run, read_anchored_records

WORLD = (
    'At “draft” I could only “open”. At “proof” I could only “tap”. '
    'At “ink” I could only “seal”. At “sealed” I could only “send”. '
    'At “sent” the trial ended. '
)
HEADING = 'My continuous trial log: '
ANCHOR = 'At “draft” I tried “open” and reached “proof”. '
NOTES = 'tap via ink. seal via sealed. send via sent. '
ASK = 'Can I guarantee reaching “sent” from “draft”?'
TEXT = WORLD + HEADING + ANCHOR + NOTES + ASK


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("separator", [". ", "\n", "; "])
def test_derive_the_start_of_each_trial_from_observations_only(reverse, separator):
    records = [('tap', 'ink'), ('seal', 'sealed'), ('send', 'sent')]
    short = "".join("uh {} ~ {}".format(*(pair[::-1] if reverse else pair)) + ". " for pair in records)
    source = TEXT.replace(NOTES, short).replace(". ", separator)
    spec, explanation, wording = account_reading(source)
    assert isinstance(wording, AnchoredForm) and "continuous" in explanation
    assert wording.link == ("after", "before")
    assert ("after, action" if reverse else "action, after") in explanation
    assert [(row.before, row.action, row.after) for row in spec.observations] == [
        ('draft', 'open', 'proof'), ('proof', 'tap', 'ink'), ('ink', 'seal', 'sealed'), ('sealed', 'send', 'sent'),
    ]
    result = settle_transition_account({"text": source})
    assert result[3]["status"] == "proved" and 'first action is "open"' in result[2]
    assert passes_required_replay("finite transition account", {"text": source}, result)
    other = source.replace('from “draft”', 'from “ink”')
    assert decode_account(other)[0].observations == spec.observations
    assert not passes_required_replay("finite transition account", {"text": other}, result)
    missing = source.replace(ANCHOR.replace(". ", separator), "")
    assert not passes_required_replay("finite transition account", {"text": missing}, result)


@pytest.mark.parametrize(("fragment", "replacement"), [
    (HEADING, "My trial log: "), (HEADING, ""), (ANCHOR, ""),
    (ANCHOR, 'At “draft” I tried “tap” and reached “proof”. '),
    (ANCHOR, 'At “draft” I tried “open” and reached “ink”. '),
    (ANCHOR, 'At “draft” I tried “open” and reached “sent”. '),
    ("send via sent. ", ""), ("send via sent", "send via unknown"),
    ("send via sent", "send via sealed"), ("tap via ink", "tap via proof"),
    ("seal via sealed", "seal via ink"), ("seal via sealed", "tap via ink"),
    ("send via sent", "tap via sent"), ("seal via sealed", "seal via maybe sealed"),
    ("via", "never via"), ("via", "if"), ("send via sent", "sent via send"),
    ("seal via", "I reset the screen. seal via"),
    ("seal via", 'At “proof” I could only “tap”. seal via'),
    ("seal via", 'At “proof” I tried “tap” and reached “ink”. seal via'),
    ("seal via", 'Separate trial: At “proof” I tried “tap” and reached “ink”. seal via'),
    ("seal via", 'Entry 1 means At “proof” I tried “tap” and reached “ink”. seal via'),
    (HEADING, 'At “draft” “open” can only reach “sent”. ' + HEADING),
    (HEADING, 'At “sealed” “send” can only reach “proof”. ' + HEADING),
    ('At “ink” I could only “seal”. ', ''), ('At “sent” the trial ended. ', ''),
])
def test_a_broken_run_cannot_supply_the_missing_field(fragment, replacement):
    assert fragment in TEXT
    assert account_reading(TEXT.replace(fragment, replacement)) is None


def test_do_not_join_over_a_question_or_transfer_a_dependent_form():
    report = TEXT.removesuffix(ASK)
    assert decode_account(ASK + " " + report)
    assert decode_account(report.replace("seal via", ASK + " seal via")) is None
    assert decode_account(TEXT, wording_source=TEXT) is None


def test_a_stray_short_form_cannot_answer_a_gap_after_the_run():
    text = TEXT.replace('only “open”', 'only “open” or “send”')
    gap = settle_transition_account({"text": text})[3]["next_observation"]
    assert gap["state"] == "draft" and gap["action"] == "send"
    assert learned_trial_reply("send via sent", gap, text) is None
    assert decode_account(with_trial_reply(text, "send via sent.")) is None
    reply = trial_reply('I reached “sent”.', gap)
    result = settle_transition_account({"text": with_trial_reply(text, reply)})
    assert result[3]["status"] == "proved" and 'first action is "send"' in result[2]


def test_a_later_entry_cannot_choose_between_training_orders():
    # Both b/c and d/e could be a stamp or a balance. The last pair
    # would resolve that ambiguity if it were allowed to teach the order.
    fields = {"opening": set("abcdef"), "stamp": set("bcdef"), "closing": set("bcdeg")}
    initial = {"opening": "a", "stamp": "f", "closing": "b"}
    with pytest.raises(ValueError, match="establish one field order"):
        read_anchored_records(fields, {}, ["c ~ d", "e ~ b", "f ~ g"], anchor=initial, link=("closing", "opening"))
    # An independent ledger identifies the valid stamp on each opening.
    matches = {("opening", "stamp"): {("a", "f"), ("b", "c"), ("b", "f"), ("d", "e")}}
    rows = read_anchored_records(fields, matches, ["c ~ d", "e ~ b", "f ~ g"],
                                 anchor=initial, link=("closing", "opening"))
    assert [r["closing"] for r in rows] == list("bdbg")


def test_declared_control_with_the_same_label_as_the_previous_result_needs_a_full_record():
    # This would be a legal run if the second "proof" denoted a control.
    # It might instead record the starting state and omit the control.
    text = TEXT.replace("tap", "proof")
    assert decode_account(text) is None


def test_multiword_labels_and_quoted_symbols_keep_their_boundaries():
    source = TEXT.replace("proof", "first proof").replace("tap", "line up").replace("ink", "tray; 3")
    source = source.replace("via tray; 3", "via “tray; 3”")
    spec, _ = decode_account(source)
    row = spec.observations[1]
    assert (row.before, row.action, row.after) == ("first proof", "line up", "tray; 3")


SHORT_RUN = (
    'At “dock” I could only “scan”. At “queue” I could only “weigh”. '
    'At “bin” I could only “pack”. At “loaded” the trial ended. '
    'My continuous trial log: At “dock” I tried “scan” and reached “queue”. '
    'weigh via bin. pack via loaded. '
    'Entry 2 means At “queue” I tried “weigh” and reached “bin”. '
    'Can I guarantee reaching “loaded” from “dock”?'
)


def test_transfer_requires_a_fresh_anchor_and_an_independent_translated_trial():
    assert decode_account(SHORT_RUN) is None
    spec, explanation = decode_account(SHORT_RUN, wording_source=TEXT)
    assert "earlier field order" in explanation
    assert [(row.before, row.action, row.after) for row in spec.observations] == [
        ("dock", "scan", "queue"), ("queue", "weigh", "bin"), ("bin", "pack", "loaded"),
    ]
    given = {"text": SHORT_RUN, "wording_source": TEXT}
    proof = settle_transition_account(given)
    assert proof[3]["status"] == "proved" and "in 3 actions" in proof[2]
    assert passes_required_replay("finite transition account", given, proof)
    altered = SHORT_RUN.replace("pack via loaded.", "pack via dock.")
    assert not passes_required_replay("finite transition account", {**given, "text": altered}, proof)
    assert "No policy guarantees" in settle_transition_account({**given, "text": altered})[1]


@pytest.mark.parametrize(("part", "change"), [
    ("continuous trial", "trial"), ("weigh via bin", "bin via weigh"),
    ("pack via loaded. ", ""), ("pack via loaded", "send via sent"),
    (" via ", " through "), ("weigh via bin", "weigh via queue"),
    ("Entry 2", "Entry 1"), ("Entry 2", "Entry 3"),
    ('At “queue” I tried “weigh”', 'At “dock” I tried “weigh”'),
    ('and reached “queue”', 'and reached “bin”'),
    ('and reached “bin”', 'and reached “loaded”'),
    ('Entry 2 means At “queue” I tried “weigh” and reached “bin”. ', ''),
])
def test_reject_stale_or_incomplete_linked_transfer(part, change):
    assert part in SHORT_RUN
    assert decode_account(SHORT_RUN.replace(part, change), wording_source=TEXT) is None


@pytest.mark.parametrize("order", permutations(("desk", "stamp", "closing")))
def test_a_ledger_can_carry_a_closing_balance_to_the_following_opening_balance(order):
    fields = {"opening": set("abcd"), "desk": {"red", "blue"}, "stamp": set("wxyz"), "closing": set("bcde")}
    rows = [dict(zip(fields, values, strict=True)) for values in (
        ("a", "red", "w", "b"), ("b", "blue", "x", "c"), ("c", "red", "y", "d"), ("d", "blue", "z", "e"),
    )]
    lines = [" / ".join(row[key] for key in order) for row in rows[1:]]
    link = ("closing", "opening")
    result = read_anchored_records(fields, {}, lines, anchor=rows[0], link=link)
    assert result == tuple(rows)
    form, _ = anchored_run(fields, {}, lines, anchor=rows[0], link=link)
    renamed = [{field: f"new-{value}" for field, value in row.items()} for row in rows[:3]]
    fresh = {field: {row[field] for row in renamed} for field in fields}
    fragments = [" / ".join(row[key] for key in order) for row in renamed[1:]]
    _, replay = anchored_run(fresh, {}, fragments, anchor=renamed[0], link=link,
                             previous=form, translation=renamed[1])
    assert replay == tuple(renamed)
    with pytest.raises(ValueError):
        read_anchored_records(fields, {}, lines, anchor={**rows[0], "desk": "green"}, link=link)
    with pytest.raises(ValueError):
        read_anchored_records(fields, {}, lines, anchor=rows[0], link=("closing", "closing"))
    with pytest.raises(ValueError):
        read_anchored_records(fields, {}, lines, anchor=rows[0], link=("closing", "missing"))
