"""Induction without translations. The request supplies no field order."""

from itertools import combinations, permutations, product

import pytest

from core.cognition.transition_account import decode_account, learned_trial_reply
from core.cognition.worked_apart import passes_required_replay, settle_transition_account
from core.learning.constrained_wording import infer_record_fields

SETUP = (
    'At “idle” I could only “arm” or “mute”. At “armed” I could only “take”. '
    'At “captured” I could only “save”. At “silent” the trial ended. At “stored” the trial ended. '
)
ROWS = [("idle", "arm", "armed"), ("armed", "take", "captured"),
        ("idle", "mute", "silent"), ("captured", "save", "stored")]
QUESTION = 'Can I guarantee reaching “stored” from “idle”?'


def line(row, order=(2, 0, 1)):
    return "welp, {} offa {} w/ {}.".format(*(row[i] for i in order))


def report(order=(2, 0, 1), rows=ROWS):
    return SETUP + "My trial notes: " + " ".join(line(row, order) for row in rows) + " " + QUESTION


@pytest.mark.parametrize("order", permutations(range(3)))
def test_field_order_from_inventory_only(order):
    text = report(order)
    spec, reading = decode_account(text)
    assert [(item.before, item.action, item.after) for item in spec.observations] == ROWS
    assert "first two" in reading and "assumed" in reading and "remaining" in reading
    source = {"text": text}
    result = settle_transition_account(source)
    assert result[3]["status"] == "proved" and "guarantees reaching" in result[1]
    assert "aura-policy" in result[2] and passes_required_replay("finite transition account", source, result)
    different = text.replace("reaching “stored”", "reaching “silent”")
    assert decode_account(different)[0].observations == spec.observations
    assert not passes_required_replay("finite transition account", {"text": different}, result)


def test_refuse_to_use_later_entries_or_a_goal_to_break_a_tie():
    # The first two could be read backwards. The third would break the tie.
    text = report().replace('“arm” or “mute”', '“arm”, “take” or “mute”').replace(
        'only “take”', 'only “take” or “arm”').replace('only “save”', 'only “save” or “take”')
    assert decode_account(text) is None
    assert settle_transition_account({"text": text})[3]["status"] == "unresolved"


@pytest.mark.parametrize("change", [
    ("My trial notes: ", ""), ("My trial notes: ", "His trial notes: "),
    ("My trial notes: ", "Suppose these were my trial notes: "),
    ("welp,", "Just kidding,"),
    ("offa", "not offa"), ("offa", "might be offa"), ("offa", "if"),
    ("welp, silent offa idle w/ mute", "welp, silent offa idle w/ take"),
    ("welp, silent offa idle w/ mute", "welp, armed offa idle w/ arm"),
    ("welp, silent offa idle w/ mute", "welp, silent offa idle w/ mute and delete it"),
    ("welp, stored", "welp, lost"), ("welp, stored", "well, stored"),
    ("At “captured” I could only “save”. ", ""),
    ("At “idle”", "At “idle” I could only “take”. At “idle”"),
    ("At “idle”", "At “idle” the trial ended. At “idle”"),
    ("At “stored” the trial ended. ", ""), ("from “idle”", "from “here”"),
])
def test_each_entry_and_its_independent_inventories_must_hold(change):
    assert decode_account(report().replace(*change)) is None


def test_only_an_observation_of_the_missing_step_can_finish_the_policy():
    text = report(rows=ROWS[:3])
    gap = settle_transition_account({"text": text})[3]["next_observation"]
    assert (gap["state"], gap["action"]) == ("captured", "save")
    answer = line(ROWS[-1])
    assert learned_trial_reply(answer, gap, text) == answer
    assert learned_trial_reply(line(ROWS[1]), gap, text) is None
    assert learned_trial_reply(answer.replace("save", "arm"), gap, text) is None
    for extra in [answer, 'At “captured” I tried “save” and reached “stored”.']:
        proof = settle_transition_account({"text": text + " " + extra})
        assert proof[3]["status"] == "proved"
    contrary = settle_transition_account({"text": text + " " + answer.replace("stored", "silent")})
    assert "No policy" in contrary[1]


def test_inventory_is_the_only_supervision_even_with_multiword_or_quoted_labels():
    text = SETUP.replace("captured", "track 2") + (
        'I recorded these trials: “arm” from “idle” got “armed”. '
        '“take” from “armed” got “track 2”. “mute” from “idle” got “silent”. '
    ) + QUESTION
    gap = settle_transition_account({"text": text})[3]["next_observation"]
    extra = '“save” from “track 2” got “stored”.'
    assert learned_trial_reply(extra, gap, text) == extra
    assert settle_transition_account({"text": text + " " + extra})[3]["status"] == "proved"
    assert decode_account(text.replace("got “track 2”", "got “track”")) is None


def test_four_fields_with_overlapping_vocabularies_and_a_constant():
    items = {"North Dock", "Lane 2", "Warehouse"}
    fields = {"supplier": items, "buyer": items, "unit": {"kg"}, "goods": {"tea", "rice", "rye"}}
    pairs = {("supplier", "goods"): {("Lane 2", "tea"), ("North Dock", "rice"), ("Warehouse", "rye")}}
    records = ['“North Dock” snagged kg tea via “Lane 2”', '“Warehouse” snagged kg rice via “North Dock”',
               '“Lane 2” snagged kg rye via “Warehouse”']
    wording = infer_record_fields(fields, pairs, records)
    assert wording.read(records[-1]) == {"supplier": "Warehouse", "buyer": "Lane 2", "unit": "kg", "goods": "rye"}
    with pytest.raises(ValueError, match="More than one"):
        infer_record_fields(fields, {}, records)
    with pytest.raises(ValueError):
        infer_record_fields(fields, pairs, records[:2] + [records[-1].replace("Warehouse", "North Dock")])


@pytest.mark.parametrize("order", permutations(range(3)))
def test_unquoted_inventory_names_keep_their_boundaries_on_a_new_turn(order):
    import re

    renamed = dict(idle="desk 2", armed="check in", captured="north waiting room",
                   take="take number", mute="go home", save="call next", stored="all clear")

    def rewrite(words):
        return re.sub(r"\w+", lambda m: renamed.get(m[0], m[0]), words)

    text = rewrite(report(order, ROWS[:3]))
    gap = settle_transition_account({"text": text})[3]["next_observation"]
    assert (gap["state"], gap["action"]) == ("north waiting room", "call next")
    answer = rewrite(line(ROWS[-1], order))
    assert learned_trial_reply(answer, gap, text) == answer
    for changed in ("north room", "north waiting", "north  waiting room", "north waiting room again"):
        assert learned_trial_reply(answer.replace("north waiting room", changed), gap, text) is None
    source = {"text": text + " " + answer}
    result = settle_transition_account(source)
    assert result[3]["status"] == "proved"
    assert passes_required_replay("finite transition account", source, result)
    assert not passes_required_replay("finite transition account", {"text": text}, result)


@pytest.mark.parametrize("rival", ["North", "Dock", "Dock via", "North Dock via"])
def test_ambiguous_named_spans_need_explicit_boundaries_even_in_the_check(rival):
    fields = {"from": {"South", "East", "North Dock", rival}, "to": {"Pier", "Roof", "Hall"}}
    with pytest.raises(ValueError, match="Overlapping"):
        infer_record_fields(fields, {}, ["South via Pier", "East via Roof", "North Dock via Hall"])
    words = ['“South” via Pier', '“East” via Roof', '“North Dock” via Hall']
    assert infer_record_fields(fields, {}, words).read(words[-1])["from"] == "North Dock"


def test_grouping_a_bare_name_cannot_erase_a_denial():
    fields = {"from": {"South", "East", "not North"}, "to": {"Pier", "Roof", "Hall"}}
    with pytest.raises(ValueError, match="assert"):
        infer_record_fields(fields, {}, ["South via Pier", "East via Roof", "not North via Hall"])


def test_enumerate_all_512_joint_constraints_against_an_independent_oracle():
    # All assignments share one vocabulary. A second field order survives
    # exactly when a second ordered edge pair exists in the same table.
    letters = "xyz"
    edges = list(product(letters, repeat=2))
    fields = dict.fromkeys(("a", "b", "c"), set(letters))
    rows = ["x y z", "y z x", "z z x"]
    accepted = 0
    # Index by the first record's letters, independent of the field code.
    second, check = dict(zip(letters, "yzx", strict=True)), dict(zip(letters, "zzx", strict=True))
    for mask in range(1 << len(edges)):
        allowed = {edge for index, edge in enumerate(edges) if mask & (1 << index)}
        fits = [(a, b, c) for a, b, c in permutations(letters)
                if (a, b) in allowed and (second[a], second[b]) in allowed]
        expected = None
        if len(fits) == 1:
            a, b, c = fits[0]
            if (check[a], check[b]) in allowed:
                accepted += 1
                expected = {"a": a, "b": b, "c": c}
        try:
            actual = infer_record_fields(fields, {("a", "b"): allowed}, rows).read(rows[0])
        except ValueError:
            actual = None
        assert actual == expected
    assert accepted == 112


MIXED = (
    'At “in tray” I could only “cut” or “discard”. At “cut sheet” I could only “mark”. '
    'At “lined” I could only “fold”. At “packet” I could only “tie” or “undo”. '
    'At “tagged” I could only “put away”. At “out tray” the trial ended. At “bin” the trial ended. '
    'My trial notes: “cut sheet” off in tray w/ cut. mark @ “cut sheet” got lined. '
    'packet off lined w/ fold. discard @ in tray got bin. '
    'tagged off packet w/ tie. undo @ packet got lined. '
    'Can I guarantee reaching “out tray” from “in tray”?'
)


@pytest.mark.parametrize("answer", ["out tray off tagged w/ put away.", "put away @ tagged got out tray."])
def test_independently_checked_wordings_can_complete_the_same_policy(answer):
    spec, why = decode_account(MIXED)
    assert "2 recurring wordings" in why and "after, before, action / action, before, after" in why
    assert [row.action for row in spec.observations] == ["cut", "mark", "fold", "discard", "tie", "undo"]
    gap = settle_transition_account({"text": MIXED})[3]["next_observation"]
    assert learned_trial_reply(answer, gap, MIXED) == answer
    assert learned_trial_reply("tagged goes out tray by put away.", gap, MIXED) is None
    source = {"text": MIXED + " " + answer}
    result = settle_transition_account(source)
    assert result[3]["status"] == "proved" and "guarantees reaching" in result[1]
    assert passes_required_replay("finite transition account", source, result)
    assert not passes_required_replay("finite transition account", {"text": MIXED}, result)


@pytest.mark.parametrize("replacement", [
    "", "tie @ packet got tagged.", "mark @ “cut sheet” got lined.",
    "undo @ in tray got lined.", "undo @ packet maybe got lined.", "undo @ packet got unknown.",
])
def test_missing_recycled_or_inconsistent_check_blocks_the_whole_mixed_log(replacement):
    assert decode_account(MIXED.replace("undo @ packet got lined.", replacement)) is None


def test_a_second_wording_cannot_lend_the_first_its_field_order():
    from core.learning.constrained_wording import infer_record_wordings

    # The final line of the first form would break its tie. It cannot be
    # used to select the order, even if the other form uses that order.
    roles = {"source": {"a", "b", "c", "d", "e", "f"}, "sink": {"b", "c", "g", "h", "i", "j"}}
    with pytest.raises(ValueError, match="More than one"):
        infer_record_wordings(roles, {}, ["a + g", "b : c", "d + h", "c : b", "e + i", "f : j"])


def test_a_shorter_control_name_inside_a_state_still_requires_boundaries():
    ambiguous = MIXED.replace("“cut sheet” off", "cut sheet off").replace("@ “cut sheet”", "@ cut sheet")
    assert decode_account(ambiguous) is None
    assert decode_account(ambiguous.replace("cut sheet", "loose sheet")) is not None


def test_every_interleaving_and_pair_of_field_orders_against_the_source_events():
    stages = ["dry room", "scale", "lamp stand", "clamp", "filling bench", "heat box", "exit"]
    operations = ["weigh", "read value", "lock", "release lever", "fill", "seal"]
    events = list(zip(stages[:-1], operations, stages[1:], strict=True))
    intro = "".join(f'At “{s}” I could only “{a}”. ' for s, a, _ in events)
    intro += 'At “exit” the trial ended. My trial notes: '
    question = ' Can I guarantee reaching “exit” from “dry room”?'
    for one, two in product(permutations(range(3)), repeat=2):
        for first_group in combinations(range(6), 3):
            rows = []
            for index, event in enumerate(events):
                pattern, order = ("oil: {} << {} with {}.", one) if index in first_group else ("{} dubbed {} // {}.", two)
                rows.append(pattern.format(*(event[i] for i in order)))
            spec, _ = decode_account(intro + " ".join(rows) + question)
            assert [(r.before, r.action, r.after) for r in spec.observations] == events
            # The final record is always a check, whichever group it belongs to.
            rows[-1] = rows[-1].replace("seal", "weigh")
            assert decode_account(intro + " ".join(rows) + question) is None


def test_a_previously_checked_reader_still_requires_legal_field_combinations():
    from core.learning.constrained_wording import infer_record_wordings

    fields = {"from": {"Oak", "Ash", "Elm"}, "to": {"Roof", "Pier", "Gate"}}
    pairs = {("from", "to"): {("Oak", "Roof"), ("Ash", "Pier"), ("Elm", "Gate")}}
    reader = infer_record_wordings(fields, pairs, ["Oak to Roof", "Ash to Pier", "Elm to Gate"])
    assert reader.read("Ash to Pier") == {"from": "Ash", "to": "Pier"}
    for phrase in ("Ash to Roof", "Roof to Ash", "Elm to Lake"):
        with pytest.raises(ValueError):
            reader.read(phrase)
