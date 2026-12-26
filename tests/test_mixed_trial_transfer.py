"""Each borrowed notation needs a local translation and a new observation."""

from itertools import permutations

import pytest

from core.cognition.transition_account import decode_account
from core.cognition.worked_apart import passes_required_replay, settle_transition_account
from tests.test_continuous_trial_wording import account, entry


def accounts(one=(2, 1, 0), two=(1, 0, 2)):
    states = ("seed", "loose", "pinned", "wired", "read", "sent", "ready")
    frames = ("ok {} via {} sorta {}", "idk {} / {} / {}")
    orders = (one, two)
    source = account(states, [
        entry(a, b, orders[i % 2], frames[i % 2]) for i, (a, b) in enumerate(zip(states, states[1:]))
    ])
    labels = ("blank", "rough", "cut", "painted", "boxed")
    actions = ("press", "trim", "coat", "ship")
    inventory = [f'At “{a}” I could only “{b}”.' for a, b in zip(labels[:-1], actions)]
    records = []
    for i, event in enumerate(zip(labels, actions, labels[1:])):
        short = frames[i % 2].format(*(event[j] for j in orders[i % 2]))
        a, b, c = event
        records.append(f'At “{a}” I tried “{b}” and reached “{c}” ({short}).' if i < 2 else short + ".")
    target = " ".join((*inventory, 'At “boxed” the trial ended.', *records,
                       'Can I guarantee reaching “boxed” from “blank”?'))
    return source, target


@pytest.mark.parametrize("one", permutations(range(3)))
@pytest.mark.parametrize("two", permutations(range(3)))
def test_transfer_each_order_and_replay_both_in_the_receiving_vocabulary(one, two):
    source, target = accounts(one, two)
    assert decode_account(target) is None
    given = {"text": target, "wording_source": source}
    result = settle_transition_account(given)
    assert result[3]["status"] == "proved"
    assert 'An optimal first action is "press".' in result[2]
    assert result[3]["observed_state_actions"] == 4
    assert passes_required_replay("finite transition account", given, result)
    assert not passes_required_replay("finite transition account", {"text": target}, result)


@pytest.mark.parametrize(("old", "new"), [
    (" (idk trim / rough / cut)", ""),
    ("idk trim / rough / cut", "idk trim / cut / rough"),
    ("idk ship / painted / boxed.", ""),
    ("ok painted via coat sorta cut.", "ok rough via press sorta blank."),
    ("idk ship / painted / boxed", "idk ship / painted / sent"),
    ("idk ship / painted / boxed", "idk trim / painted / boxed"),
    ("idk ship / painted / boxed", "idk ship / painted / boxed and send it"),
])
def test_a_witness_cannot_cover_a_different_form_or_certify_itself(old, new):
    source, target = accounts()
    assert old in target
    assert decode_account(target.replace(old, new), wording_source=source) is None
