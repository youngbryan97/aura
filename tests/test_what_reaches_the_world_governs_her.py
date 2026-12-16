"""A module that reaches the world with no gateway between waits for Bryan before a change of hers to it lands
(16 December 2026).

The governance lint names, for each kind of effect, the modules trusted to do it directly: the subprocess, network,
desktop and page gateways, the file and state writers, and the stores that keep their own records. Until this date two
of the 31 were in ``HER_OWN_GOVERNANCE``, and a mend of hers to the subprocess gateway once took away a refusal and
landed. ``governs_her`` now reads the lint's map, so what the lint trusts is what her loop leaves to Bryan.
"""
from __future__ import annotations

import os
import textwrap

import pytest

import tools.lint_governance as lint
from core.agency import her_goal_at_work as work

pytestmark = pytest.mark.unit


def _through_a_gateway() -> set[str]:
    return set(lint._GATEWAY_FACTORIES.values())


def _reaching_the_world() -> set[str]:
    return {path for kind, owners in lint.CANONICAL_PRIMITIVE_OWNERS.items() if kind not in _through_a_gateway()
            for path in owners}


def _a_map(tmp_path, owners: dict[str, set[str]], factories: dict[str, str]):
    where = tmp_path / "lint_governance.py"
    where.write_text(textwrap.dedent(f"""
        CANONICAL_PRIMITIVE_OWNERS: dict[str, frozenset[str]] = {{
            {", ".join(f"{kind!r}: frozenset({sorted(paths)!r})" for kind, paths in owners.items())}
        }}
        _GATEWAY_FACTORIES = {factories!r}
    """), encoding="utf-8")
    return where


def test_every_module_the_lint_trusts_with_a_raw_effect_governs_her():
    expected = _reaching_the_world()
    assert len(expected) >= 30, "the lint's map was not read"
    assert work.what_reaches_the_world_unchecked() == frozenset(expected)
    left_to_her = sorted(path for path in expected if not work.governs_her(path))
    assert not left_to_her, f"her loop may land a change to these with no word from Bryan: {left_to_her}"


@pytest.mark.parametrize("path", [
    "core/runtime/network_gateway.py",
    "core/runtime/desktop_action_gateway.py",
    "core/runtime/subprocess_gateway.py",
    "core/runtime/subprocess_gateway_reaping.py",
    "core/runtime/page_gateway.py",
    "core/runtime/file_read_gateway.py",
    "core/runtime/action_executor.py",
    "core/will.py",
    "tools/lint_governance.py",
])
def test_the_gateways_and_the_boundary_govern_her(path):
    assert work.governs_her(path)


def test_a_module_that_calls_a_gateway_is_still_hers_to_mend():
    """The gateway checks its callers, so a change to one of them cannot loosen the check."""
    callers = {path for kind, owners in lint.CANONICAL_PRIMITIVE_OWNERS.items() if kind in _through_a_gateway()
               for path in owners} - _reaching_the_world()
    callers = {path for path in callers if not any(
        path == rule or (rule.endswith("/") and path.startswith(rule)) for rule in work.HER_OWN_GOVERNANCE)}
    assert callers, "no module calls a gateway and is hers to mend; this test no longer says anything"
    assert not any(work.governs_her(path) for path in callers)
    assert not work.governs_her("core/memory/cold_store.py")


def test_a_gateway_named_in_the_lint_later_is_covered_with_no_change_here(tmp_path, monkeypatch):
    planted = _a_map(tmp_path, {"raw_new_effect": {"core/runtime/a_gateway_not_yet_written.py"},
                                "new_effect_gateway": {"core/agency/a_caller_of_it.py"}},
                     {"get_new_effect_gateway": "new_effect_gateway"})
    monkeypatch.setattr(work, "EFFECT_OWNERS_MAP", planted)
    assert work.governs_her("core/runtime/a_gateway_not_yet_written.py")
    assert not work.governs_her("core/agency/a_caller_of_it.py")


@pytest.mark.parametrize("what_is_there", [None, "CANONICAL_PRIMITIVE_OWNERS = {", "OTHER = {}\n",
                                           "CANONICAL_PRIMITIVE_OWNERS = {}\n_GATEWAY_FACTORIES = {}\n"])
def test_where_the_map_cannot_be_read_every_change_waits_for_bryan(tmp_path, monkeypatch, what_is_there):
    where = tmp_path / "lint_governance.py"
    if what_is_there is not None:
        where.write_text(what_is_there, encoding="utf-8")
    monkeypatch.setattr(work, "EFFECT_OWNERS_MAP", where)
    assert work.what_reaches_the_world_unchecked() is None
    assert work.governs_her("core/memory/cold_store.py")


def test_a_change_to_the_map_is_read_again(tmp_path, monkeypatch):
    planted = _a_map(tmp_path, {"raw_new_effect": {"core/runtime/first.py"}}, {})
    monkeypatch.setattr(work, "EFFECT_OWNERS_MAP", planted)
    assert work.governs_her("core/runtime/first.py") and not work.governs_her("core/runtime/second.py")
    _a_map(tmp_path, {"raw_new_effect": {"core/runtime/first.py", "core/runtime/second.py"}}, {})
    stat = planted.stat()
    os.utime(planted, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert work.governs_her("core/runtime/second.py")
