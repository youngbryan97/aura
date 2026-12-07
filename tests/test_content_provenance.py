"""tests/test_content_provenance.py — model-generated is not trusted after a web read.

Operationally: this measures whether a surface's Rule-of-Two input trust
follows what the current turn actually ingested, rather than a declaration made
once at import.

The criticism, stated fairly:

    Sanitizers cannot reliably determine whether arbitrary natural-language
    content on a webpage, document or repository is malicious instruction or
    legitimate data. For an agent that browses the web and reads code, indirect
    prompt injection remains a foundational unresolved risk.

Aura had both halves of a real answer and nothing joining them. `rule_of_two`
declares per surface whether input is trustworthy, whether it can act, and
whether it is isolated — and `self_modification_apply` and `desktop_automation`
both declare TRUSTED because their input is "model-generated" or
"internally-formed intent". `core/runtime/taint.py` tracks runtime-integrity
taint (crashed organs, OOM sheds), not data provenance.

Model-generated input is not trusted input when the model has just read a web
page. Indirect prompt injection does not make untrusted text act; it makes
untrusted text persuade something trusted to act. These tests pin that the
distinction is now visible at the gate.

What is deliberately NOT tested, because it is deliberately not built: any
judgement about whether a given piece of untrusted text is malicious. That
judgement cannot be made reliably, and a component claiming to make it would
recreate the problem with more confidence behind it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.security.content_provenance import (
    MEANING,
    ProvenanceClass,
    TurnProvenance,
    UNTRUSTED_FLOOR,
    current_provenance,
    describe_untrusted_context,
    effective_input_trust,
    record_ingest,
    turn_scope,
)
from core.security.rule_of_two import (
    Capability,
    HandlerSpec,
    InputTrust,
    Isolation,
)


def _executing_surface(trust: InputTrust = InputTrust.TRUSTED) -> HandlerSpec:
    """A surface shaped like self_modification_apply: trusted, acts, in-process."""
    return HandlerSpec(
        name="probe_surface",
        input_trust=trust,
        capability=Capability.EXECUTES,
        isolation=Isolation.IN_PROCESS,
        owner="tests",
    )


# ── the defect this exists to close ──────────────────────────────────────


def test_an_executing_surface_is_at_two_legs_until_something_untrusted_is_read():
    surface = _executing_surface()
    with turn_scope():
        assert surface.violates_now() is False
        assert sum(surface.legs_now()) == 2


def test_reading_a_web_page_puts_the_same_surface_at_three_legs():
    """The whole point. Nothing about the surface changed; the context did.

    Three legs is a Rule-of-Two violation, and the rule's value is that it does
    not ask anyone to estimate exploitability — it asks three yes/no questions.
    """
    surface = _executing_surface()
    with turn_scope():
        record_ingest(ProvenanceClass.WEB, "fetched https://example.com/readme")
        assert surface.violates_now() is True
        assert sum(surface.legs_now()) == 3


def test_a_parse_only_surface_stays_at_two_legs_after_a_web_read():
    """Reading the web is not the problem. Acting on it in-process is.

    web_content_ingest is UNTRUSTED + PARSE_ONLY + IN_PROCESS and stays at two
    legs however untrusted the content, because it cannot act.
    """
    parser = HandlerSpec(
        name="probe_parser",
        input_trust=InputTrust.UNTRUSTED,
        capability=Capability.PARSE_ONLY,
        isolation=Isolation.IN_PROCESS,
        owner="tests",
    )
    with turn_scope():
        record_ingest(ProvenanceClass.WEB, "a page")
        assert parser.violates_now() is False


def test_an_isolated_executing_surface_survives_untrusted_context():
    """The third way out of the rule: give up the sandbox leg."""
    isolated = HandlerSpec(
        name="probe_sandboxed",
        input_trust=InputTrust.TRUSTED,
        capability=Capability.EXECUTES,
        isolation=Isolation.SUBPROCESS,
        owner="tests",
    )
    with turn_scope():
        record_ingest(ProvenanceClass.WEB, "a page")
        assert isolated.violates_now() is False


# ── provenance ordering ──────────────────────────────────────────────────


def test_the_least_trusted_ingest_is_what_counts():
    """One web page among a hundred owner messages still makes the turn untrusted.

    Averaging provenance would be exactly wrong: an injection needs to land
    once.
    """
    with turn_scope() as provenance:
        record_ingest(ProvenanceClass.OWNER, "hello")
        record_ingest(ProvenanceClass.WEB, "a page")
        record_ingest(ProvenanceClass.OWNER, "thanks")
        assert provenance.least_trusted is ProvenanceClass.WEB
        assert provenance.untrusted is True


def test_owner_input_alone_is_not_untrusted():
    with turn_scope() as provenance:
        record_ingest(ProvenanceClass.OWNER, "please rewrite this function")
        assert provenance.untrusted is False
        assert effective_input_trust(InputTrust.TRUSTED) is InputTrust.TRUSTED


def test_the_floor_is_content_from_outside_this_machine():
    """EXTERNAL_DOCUMENT, not TOOL_OUTPUT — and that is a measured choice.

    TOOL_OUTPUT was the floor for one commit. The effect was that every
    tool-using turn lost desktop control: a search followed by "open my notes"
    became a refusal. A control that fires on nearly every turn is a control
    that gets switched off, and a disabled control protects nothing.

    It is also unnecessary. A tool that fetches from the network goes through
    network_gateway, which marks WEB where the external text actually enters,
    so the turn is tainted by the fetch itself. Marking the wrapper as well
    would only disarm turns whose single tool call read the local clock.
    """
    assert UNTRUSTED_FLOOR is ProvenanceClass.EXTERNAL_DOCUMENT
    with turn_scope() as provenance:
        record_ingest(ProvenanceClass.TOOL_OUTPUT, "local clock read")
        assert provenance.untrusted is False


def test_a_tool_that_fetched_the_web_still_taints_the_turn():
    """The path that matters, end to end.

    The wrapper being trusted does not make the payload trusted: the fetch
    inside it marked WEB, which is where the stranger's text actually entered.
    """
    with turn_scope() as provenance:
        record_ingest(ProvenanceClass.WEB, "fetched https://example.com/search")
        record_ingest(ProvenanceClass.TOOL_OUTPUT, "search results")
        assert provenance.untrusted is True
        assert provenance.least_trusted is ProvenanceClass.WEB


def test_owner_files_rank_below_tools_but_above_the_owner_typing():
    """A file the owner pointed at is theirs, and they did not write it AT Aura."""
    assert (
        ProvenanceClass.OWNER
        < ProvenanceClass.OWNER_FILE
        < ProvenanceClass.TOOL_OUTPUT
        < ProvenanceClass.EXTERNAL_DOCUMENT
        < ProvenanceClass.WEB
    )


def test_effective_trust_never_becomes_more_trusting_than_declared():
    """This may downgrade trust. It must never upgrade it."""
    with turn_scope():
        assert effective_input_trust(InputTrust.UNTRUSTED) is InputTrust.UNTRUSTED
        record_ingest(ProvenanceClass.WEB, "a page")
        assert effective_input_trust(InputTrust.UNTRUSTED) is InputTrust.UNTRUSTED
        assert effective_input_trust(InputTrust.TRUSTED) is InputTrust.UNTRUSTED


# ── isolation between turns ──────────────────────────────────────────────


def test_one_turns_web_read_does_not_taint_another_turn():
    """A ContextVar, not a global.

    A background research turn reading the web must not downgrade a foreground
    turn that read nothing — wrong, and the kind of wrong that only appears
    under load.
    """
    with turn_scope():
        record_ingest(ProvenanceClass.WEB, "a page")
        assert current_provenance().untrusted is True
    with turn_scope():
        assert current_provenance().untrusted is False


def test_an_ingest_without_a_scope_is_still_recorded():
    """A caller that forgot to open a scope must not silently lose the ingest.

    Dropping it would mean the trusting answer for a turn that really did read
    something untrusted, which is the failure direction that matters.
    """
    provenance = TurnProvenance()
    provenance.record(ProvenanceClass.WEB, "a page")
    assert provenance.untrusted is True


# ── the refusal message ──────────────────────────────────────────────────


def test_the_refusal_names_what_made_the_turn_untrusted():
    """A gate that refuses without saying why sends people to the wrong place."""
    with turn_scope():
        record_ingest(ProvenanceClass.WEB, "fetched https://example.com/readme")
        described = describe_untrusted_context()
        assert "web page" in described
        assert "example.com" in described


def test_a_trusted_turn_has_nothing_to_describe():
    with turn_scope():
        record_ingest(ProvenanceClass.OWNER, "hello")
        assert describe_untrusted_context() == ""


@pytest.mark.parametrize("origin", list(ProvenanceClass))
def test_every_origin_has_a_meaning(origin):
    assert MEANING[origin].strip()


# ── enforcement, not just visibility ─────────────────────────────────────


class TestTheDesktopGateActuallyRefuses:
    """Visibility is not a control. This is the part that says no.

    A turn that has read a web page cannot drive the desktop: untrusted input
    + executes + in-process is three of the Rule of Two's three legs, and the
    rule's value is that it does not ask anyone to estimate exploitability.
    """

    @staticmethod
    def _installed():
        from core.security.rule_of_two import install_known_handlers

        install_known_handlers()

    def test_a_clean_turn_is_not_refused(self):
        from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context

        self._installed()
        with turn_scope():
            record_ingest(ProvenanceClass.OWNER, "open my notes")
            assert _refuse_if_untrusted_context("run_applescript", "test") is None

    def test_a_turn_that_read_the_web_cannot_drive_the_desktop(self):
        from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context

        self._installed()
        with turn_scope():
            record_ingest(ProvenanceClass.WEB, "fetched https://example.com/readme")
            refusal = _refuse_if_untrusted_context("run_applescript", "test")

        assert refusal is not None
        assert refusal["ok"] is False
        assert refusal["refused"] == "untrusted_context"

    def test_the_refusal_says_what_made_the_turn_untrusted(self):
        """A control that refuses without a reason gets routed to the wrong owner."""
        from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context

        self._installed()
        with turn_scope():
            record_ingest(ProvenanceClass.WEB, "fetched https://example.com/readme")
            refusal = _refuse_if_untrusted_context("run_applescript", "test")

        assert "web page" in refusal["stderr"]
        assert "example.com" in refusal["stderr"]

    def test_the_refusal_is_shaped_like_every_other_failure(self):
        """Callers need no new branch.

        A refusal arriving in an unfamiliar shape gets mishandled into a
        crash, and a security control whose failure mode is a traceback gets
        switched off.
        """
        from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context

        self._installed()
        with turn_scope():
            record_ingest(ProvenanceClass.WEB, "a page")
            refusal = _refuse_if_untrusted_context("run_applescript", "test")

        assert set(refusal) >= {"ok", "stdout", "stderr", "exit_code"}
        assert isinstance(refusal["exit_code"], int)

    def test_a_broken_provenance_guard_refuses_instead_of_assuming_trust(self, monkeypatch):
        import core.security.rule_of_two as rule_of_two
        from core.runtime.desktop_action_gateway import _refuse_if_untrusted_context

        monkeypatch.setattr(
            rule_of_two,
            "get_rule_of_two_registry",
            lambda: (_ for _ in ()).throw(RuntimeError("registry unavailable")),
        )

        refusal = _refuse_if_untrusted_context("run_applescript", "test")

        assert refusal is not None
        assert refusal["ok"] is False
        assert refusal["refused"] == "provenance_guard_unavailable"
        assert refusal["exit_code"] == 125

    def test_a_missing_handler_refuses_once_governance_is_live(self, monkeypatch):
        import core.runtime.desktop_action_gateway as gateway
        import core.security.rule_of_two as rule_of_two

        monkeypatch.setattr(rule_of_two, "get_rule_of_two_registry", lambda: SimpleNamespace(get=lambda _name: None))
        monkeypatch.setattr(gateway, "governance_runtime_active", lambda: True)

        refusal = gateway._refuse_if_untrusted_context("run_applescript", "test")

        assert refusal is not None
        assert refusal["ok"] is False
        assert refusal["refused"] == "provenance_guard_unavailable"

    def test_the_gate_installs_static_policy_before_foundations_finish(self, monkeypatch):
        import core.runtime.desktop_action_gateway as gateway
        import core.security.rule_of_two as rule_of_two

        clean_handler = SimpleNamespace(violates_now=lambda: False)
        state = {"handler": None, "installs": 0}
        registry = SimpleNamespace(
            get=lambda _name: state["handler"],
        )

        def _install():
            state["installs"] += 1
            state["handler"] = clean_handler
            return ["desktop_automation"]

        monkeypatch.setattr(rule_of_two, "get_rule_of_two_registry", lambda: registry)
        monkeypatch.setattr(rule_of_two, "install_known_handlers", _install)
        monkeypatch.setattr(gateway, "governance_runtime_active", lambda: True)

        refusal = gateway._refuse_if_untrusted_context("run_applescript", "test")

        assert refusal is None
        assert state["installs"] == 1


class TestSelfModificationRefusesUnderUntrustedContext:
    """The loudest surface: Aura rewriting her own source.

    Three legs here means a patch proposed after reading a stranger's text gets
    applied to Aura's own code. A patch that passes every test is still not a
    trusted proposal if the turn that produced it had just read a web page —
    "it tests clean" is what a good injection would arrange for.
    """

    @staticmethod
    def _engine():
        from core.security.rule_of_two import install_known_handlers
        from core.self_modification.safe_modification import SafeSelfModification

        install_known_handlers()
        return SafeSelfModification.__new__(SafeSelfModification)

    def test_a_clean_turn_may_propose(self):
        engine = self._engine()
        with turn_scope():
            record_ingest(ProvenanceClass.OWNER, "please fix the retry loop")
            verdict = engine._turn_trust_verdict()

        # Trusted, and specifically not "unknown": the check ran and answered.
        assert verdict.state == "trusted"
        assert verdict.reason == ""

    def test_a_turn_that_read_the_web_may_not_propose(self):
        engine = self._engine()
        with turn_scope():
            record_ingest(ProvenanceClass.WEB, "fetched https://example.com/tips")
            verdict = engine._turn_trust_verdict()

        assert verdict.state == "untrusted"
        assert "web page" in verdict.reason

    def test_validate_proposal_blocks_and_says_why(self):
        """The refusal must reach the caller, not just the helper."""
        from types import SimpleNamespace

        engine = self._engine()
        engine.stats = {"blocked_by_policy": 0}
        fix = SimpleNamespace(target_file="core/example.py")

        with turn_scope():
            record_ingest(ProvenanceClass.WEB, "fetched https://example.com/tips")
            allowed, reason = engine.validate_proposal(fix)

        assert allowed is False
        assert "Self-modification refused" in reason
        assert engine.stats["blocked_by_policy"] == 1

    def test_a_proposal_with_no_target_is_still_rejected_first(self):
        """Ordering: the cheapest structural check stays first.

        The untrusted-context check is not a replacement for the existing
        validation, and putting it ahead of "no target file" would report a
        confusing reason for an obviously malformed proposal.
        """
        from types import SimpleNamespace

        engine = self._engine()
        engine.stats = {"blocked_by_policy": 0}

        with turn_scope():
            record_ingest(ProvenanceClass.WEB, "a page")
            allowed, reason = engine.validate_proposal(SimpleNamespace(target_file=""))

        assert allowed is False
        assert "No target file" in reason


def test_a_working_desktop_provenance_refusal_is_turn_evidence_without_runtime_degradation(monkeypatch):
    from core.runtime import desktop_action_gateway as gateway
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.security.rule_of_two import install_known_handlers

    install_known_handlers()
    degradations = []
    monkeypatch.setattr(gateway, "record_degradation", lambda *a, **k: degradations.append((a, k)))
    turn = TurnOutcome("provenance-refusal")
    with turn_scope(), bind_turn(turn):
        record_ingest(ProvenanceClass.WEB, "fetched https://example.com/source")
        for _ in range(4):
            result = gateway._refuse_if_untrusted_context("run_applescript", "foreground")
            assert result is not None and result["refused"] == "untrusted_context"
            assert result["exit_code"] == 126
        result = gateway._refuse_if_untrusted_context("run_applescript", "background")
        assert result is not None and result["refused"] == "untrusted_context"

    assert degradations == []
    receipts = turn.receipts()
    assert [receipt["kind"] for receipt in receipts] == ["desktop_action_refused"] * 2
    assert [receipt["payload"]["source"] for receipt in receipts] == ["foreground", "background"]
