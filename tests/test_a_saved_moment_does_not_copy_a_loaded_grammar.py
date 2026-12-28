"""A loaded grammar is machinery, and a saved moment neither copies it nor puts another in its place.

Aura's readers share one parse of English, a spaCy pipeline that a module holds. A saved moment took a deep copy of it and
a restore made another: 2.8 of the 3.0 seconds a restore took on 28 December, and a copy of the model in every moment kept.
"""

from __future__ import annotations

import sys
import types

import pytest

from core.subject.copies import _is_process_furniture
from core.subject.snapshot import _module_holdings, _module_state, _restore_module_state

pytestmark = pytest.mark.unit

spacy = pytest.importorskip("spacy")
PROBE = "core._grammar_probe_holdings"


@pytest.fixture
def module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    made = types.ModuleType(PROBE)
    made._HELD = {"small": spacy.blank("en")}
    made._NOTES = {"heard": ["one"]}
    monkeypatch.setitem(sys.modules, PROBE, made)
    return made


def test_a_loaded_grammar_is_left_where_it_is(module: types.ModuleType) -> None:
    grammar = module._HELD["small"]
    assert _is_process_furniture(grammar)
    kept = {key for key in _module_holdings() if key.startswith(f"{PROBE}:")}
    assert kept == {f"{PROBE}:_NOTES"}
    saved = _module_state(kept)
    module._NOTES["heard"].append("two")
    _restore_module_state(saved)
    assert module._HELD["small"] is grammar
    assert module._NOTES == {"heard": ["one"]}


def test_what_was_read_with_a_grammar_is_still_state(module: types.ModuleType) -> None:
    module._NOTES["last"] = [token.text for token in module._HELD["small"]("The kettle is on.")]
    saved = _module_state({f"{PROBE}:_NOTES"})
    module._NOTES["last"] = []
    _restore_module_state(saved)
    assert module._NOTES["last"] == ["The", "kettle", "is", "on", "."]
