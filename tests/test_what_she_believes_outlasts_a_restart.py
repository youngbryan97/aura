"""What she has concluded is still there the next morning, and can still be corrected.

Until 27 December 2026 the ledger of her beliefs was a dictionary. She kept
every memory over a restart and lost which claims she had come to trust, which
were in dispute, and why. An outside review found it.
"""
from __future__ import annotations

import json
import time

import pytest

from core.belief_authority import BeliefAuthority
from core.container import ServiceContainer
from core.runtime.atomic_writer import flush_writes_behind


@pytest.fixture
def ledger(tmp_path):
    return tmp_path / "beliefs.json"


def restarted(ledger) -> BeliefAuthority:
    flush_writes_behind()
    return BeliefAuthority(kept_at=ledger)


def trusted(ledger) -> BeliefAuthority:
    """The kettle is kept in the pantry: said by five different people."""
    authority = BeliefAuthority(kept_at=ledger)
    for who in ("Ana", "Bo", "Cy", "Di", "Ed"):
        record = authority.review_update("home", "kettle", "pantry", note=f"{who} said so")
    assert record.status == "trusted"
    return authority


def test_a_trusted_belief_is_trusted_after_a_restart(ledger):
    before = trusted(ledger)._beliefs["home:kettle"]
    after = restarted(ledger)._beliefs["home:kettle"]
    assert after == before


def test_a_dispute_is_still_open_after_a_restart(ledger):
    authority = BeliefAuthority(kept_at=ledger)
    authority.review_update("home", "bin day", "Tuesday", note="the calendar")
    authority.review_update("home", "bin day", "Friday", note="a neighbor")
    after = restarted(ledger)
    assert after.summary()["fresh_contested_keys"] == ["home:bin_day"]
    assert after._beliefs["home:bin_day"].contradictions == ["Friday"]
    assert after.reconcile("home:bin_day", resolution="retired")
    assert "home:bin_day" not in restarted(ledger)._beliefs


def test_a_dispute_ages_across_a_restart(ledger):
    """The hours she was off count. A restart does not make an old dispute new."""
    authority = BeliefAuthority(kept_at=ledger)
    authority.review_update("home", "bin day", "Tuesday")
    authority.review_update("home", "bin day", "Friday").recorded_at -= BeliefAuthority.CONTEST_FRESHNESS_S + 1
    authority._save()
    after = restarted(ledger).summary()
    assert (after["contested"], after["fresh_contested"]) == (1, 0)


def test_repeating_it_after_a_restart_is_still_no_evidence(ledger):
    authority = BeliefAuthority(kept_at=ledger)
    authority.review_update("home", "kettle", "pantry", note="Ana said so")
    for _ in range(6):
        authority = restarted(ledger)
        record = authority.review_update("home", "kettle", "pantry", note="Ana said so")
    assert (record.status, record.confidence) == ("active", 0.35)


def test_one_objection_does_not_move_a_trusted_belief(ledger):
    authority = trusted(ledger)
    record = authority.review_update("home", "kettle", "garage", note="Flo said so")
    assert (record.value, record.status, record.allowed) == ("pantry", "trusted", False)
    for _ in range(12):
        record = authority.review_update("home", "kettle", "garage", note="Flo said so")
    assert record.status == "trusted", "one person saying it thirteen times is one person"


def test_as_much_evidence_as_holds_it_up_reopens_a_trusted_belief(ledger):
    """The ledger outlives a restart now, so a belief trusted by mistake needs another way out."""
    trusted(ledger)
    said = []
    for who in ("Flo", "Gus", "Hal", "Ida", "Jo"):
        said.append(restarted(ledger).review_update("home", "kettle", "garage", note=f"{who} said so"))
    assert [record.status for record in said] == ["trusted"] * 4 + ["contested"]
    assert said[-1].value == "pantry" and not said[-1].allowed
    moved = restarted(ledger).review_update("home", "kettle", "garage", note="Kay said so")
    assert (moved.value, moved.status) == ("garage", "contested")
    assert len(moved.evidence) == 6


def test_a_fact_replaces_what_was_trusted_before(ledger):
    from core.state.state_authority import TruthTier

    class Facts:
        value = "garage"

        def get_truth(self, _key, max_tier):
            return self.value, TruthTier.HARD_FACT

    trusted(ledger)
    ServiceContainer.register_instance("state_authority", Facts())
    record = restarted(ledger).review_update("home", "kettle", "pantry", note="Lu said so")
    assert (record.value, record.status, record.contradictions) == ("garage", "trusted", ["pantry"])
    ServiceContainer.register_instance("state_authority", None)
    after = restarted(ledger)
    for who in ("Max", "Ned", "Oz"):
        record = after.review_update("home", "kettle", "attic", note=f"{who} said so")
    assert (record.value, record.status) == ("garage", "trusted"), "talk does not overturn a fact"


def test_a_value_a_file_would_change_is_not_kept(ledger):
    """A tuple comes back as a list. The same claim would then contradict itself."""
    authority = BeliefAuthority(kept_at=ledger)
    authority.review_update("home", "corner", (3, 4))
    authority.review_update("home", "odds", float("nan"))
    authority.review_update("home", "kettle", {"shelf": [1, 2], "full": True, "of": None})
    after = restarted(ledger)
    assert list(after._beliefs) == ["home:kettle"]
    assert after.review_update("home", "kettle", {"shelf": [1, 2], "full": True, "of": None}).status == "active"


def test_a_damaged_row_costs_that_row_and_a_damaged_file_is_set_aside(ledger):
    trusted(ledger)
    flush_writes_behind()
    kept = json.loads(ledger.read_text())
    good = kept["payload"]["home:kettle"]
    kept["payload"] |= {"a": {**good, "confidence": float("nan")}, "b": {**good, "status": "certain"}, "c": 7,
                        "d": {**good, "confidence": 9.0}, "e": {**good, "recorded_at": time.time() + 9e9}}
    ledger.write_text(json.dumps(kept))
    read = BeliefAuthority(kept_at=ledger)._beliefs
    assert sorted(read) == ["e", "home:kettle"] and read["e"].recorded_at <= time.time()
    ledger.write_text('{"payload": ')
    assert BeliefAuthority(kept_at=ledger)._beliefs == {}
    assert [path.read_text() for path in ledger.parent.glob("beliefs.json.unreadable-*")] == ['{"payload": ']


def test_a_trial_ledger_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    BeliefAuthority().review_update("home", "kettle", "pantry")
    flush_writes_behind()
    assert not list(tmp_path.iterdir())


def test_the_running_system_keeps_its_ledger():
    from core.constitution import ConstitutionalCore
    from core.runtime.state_ownership import state_root

    ConstitutionalCore().belief_authority.review_update("home", "kettle", "pantry", note="Ana said so")
    flush_writes_behind()
    assert (state_root() / "data" / "constitution" / "beliefs.json").is_file()
    assert "home:kettle" in ConstitutionalCore().belief_authority._beliefs
