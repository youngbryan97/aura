"""A result assembled into a local mapping that nothing ever reads.

The half-wired shape: a function fills in a dictionary whose keys read like a
channel, and drops it. The computation behind every value ran, the tests that
cover that computation pass, and nothing downstream ever sees a number.

The audit has to see a closure read, because that is how the one real mapping
in the subject core is wired: `turn_once` builds `env` and the `capture`
defined inside it hands `env` to every reading of the state.
"""

from __future__ import annotations

import ast

from tools.audit_return_paths_into_local_dicts import (
    SCANNED,
    _ReturnPaths,
    findings,
)

EXAMPLE = '''
def dropped():
    results = {}
    results["valence"] = compute_valence()
    results["arousal"] = compute_arousal()
    return None


def returned():
    results = {}
    results["valence"] = compute_valence()
    results["arousal"] = compute_arousal()
    return results


def read_by_a_closure():
    env = {"turn": 0.0}
    env["objective_len"] = 12.0
    env.update(extra())

    def capture(tag):
        return read(tag, env)

    return capture


def handed_onward():
    row = {}
    row["phi"] = 0.1
    row["leak"] = 0.2
    publish(row)


def one_key_is_a_lookup():
    table = {}
    table["only"] = 1


def merged_into_what_is_returned():
    extra = {}
    extra["d_eff"] = 3.0
    extra["spread"] = 0.5
    row = {"phi": 0.1, **extra}
    return row


def merged_into_what_is_dropped():
    extra = {}
    extra["d_eff"] = 3.0
    extra["spread"] = 0.5
    row = {"phi": 0.1, **extra}
    row["leak"] = 0.2


def rebound():
    row = {}
    row["a"] = 1
    row["b"] = 2
    row = produce_new_value()
    return row


def ignored_pop():
    row = {}
    row["a"] = read()
    row.pop("b", None)


def returned_pop():
    row = {}
    row["a"] = read()
    removed = row.pop("a", None)
    return removed


def annotated_forward():
    extra = {}
    alias = extra
    alias["a"] = 1
    extra["b"] = 2
    row: dict = {**extra}
    return row


def early_return(stop):
    if stop:
        row = {}
        row["a"] = 1
        row["b"] = 2
        return None
    else:
        row = another_value()
    return row
'''


def _functions():
    return {node.name: node for node in ast.parse(EXAMPLE).body}


def test_nothing_in_the_tree_drops_a_mapping_it_filled_in() -> None:
    loose = findings()
    assert not loose, "dropped return paths: " + "; ".join(
        f"{item['file']}:{item['line']} {item['function']} builds {item['name']}"
        for item in loose[:6]
    )


def _dropped(function):
    return [(name, keys) for name, _, keys in _ReturnPaths(_functions()[function]).dropped()]


def test_the_rule_can_fire() -> None:
    assert _dropped("dropped") == [("results", ["valence", "arousal"])]


def test_consumption_and_single_key_accumulators() -> None:
    for function in ("returned", "read_by_a_closure", "handed_onward", "one_key_is_a_lookup",
                     "merged_into_what_is_returned"):
        assert _dropped(function) == []


def test_the_scan_covers_where_a_dropped_path_costs_something() -> None:
    assert "core/phases/" in SCANNED
    assert "core/subject/" in SCANNED


def test_a_mapping_merged_into_a_dropped_one_is_still_dropped() -> None:
    assert _dropped("merged_into_what_is_dropped") == [("extra", ["d_eff", "spread"])]


def test_rebinding_cannot_launder_a_dead_allocation() -> None:
    assert _dropped("rebound") == [("row", ["a", "b"])]


def test_a_discarded_pop_is_an_update_but_cannot_discharge_a_return_path() -> None:
    assert _dropped("ignored_pop") == [("row", ["a", "<pop>"])]
    assert _dropped("returned_pop") == []


def test_annotated_forwarding_preserves_the_reaching_value() -> None:
    assert _dropped("annotated_forward") == []


def test_an_early_return_cannot_forward_a_value_from_another_branch() -> None:
    assert _dropped("early_return") == [("row", ["a", "b"])]
