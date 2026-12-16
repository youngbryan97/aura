"""The absence of a check, reported as a passed check.

This is the defect class this codebase keeps rediscovering, and these four
were live instances of it in the most load-bearing places available:

  * `IdentityGuard.validate_output` returned ``(True, "OK", 1.0)`` when the
    real persona gate could not be imported. The check that decides whether
    live model output still sounds like her reported a PERFECT pass when it
    was not running at all, and the caller had no way to tell that verdict
    apart from a real one. The old code called this "non-critical".
  * `proof_obligations` reached `ProofStatus.PROVED` on `verifier.ok`, which
    is documented as True when NOTHING was checked. The strongest claim the
    system can make rested on the weakest possible evidence.
  * `IndependentValidationLoop` scored a task with no hidden checker as
    PASSED with 1.0, so every unscoreable task raised the pass rate — the
    benchmark read best exactly where it measured least.
  * `pii_scrubber` returned an empty name list when it could not read
    `biography_private.json`, and scrubbing continued. The owner's and his
    family's real names would go to a cloud provider unredacted, and the
    only signal was a list that looks identical to "this user named nobody".

Each test states the failure it prevents, because the fix in each case is
one line away from being reverted by someone making the code "simpler".
"""
from __future__ import annotations

import pytest


# ────────────────────────────── the identity gate fails closed


def test_an_unreachable_identity_gate_is_not_a_pass(monkeypatch):
    """Losing the guard must not read as passing it."""
    from core.agency.identity_guard import IdentityGuard

    import builtins

    real_import = builtins.__import__

    def _no_persona_gate(name, *args, **kwargs):
        if name == "core.identity.identity_guard":
            raise ImportError("persona gate unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_persona_gate)

    ok, reason, score = IdentityGuard().validate_output("anything at all")

    assert ok is False, "the identity gate reported a pass while unavailable"
    assert score == 0.0, "an unavailable gate scored the output perfect"
    assert "unavailable" in reason


def test_the_caller_rolls_back_on_an_unavailable_identity_gate():
    """`IdentityReflectionPhase` treats `not ok` as a cognitive rollback.

    That is the correct response to "the identity check cannot run" and the
    wrong response to nothing at all, which is what it used to receive.
    """
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "core" / "agency" / "identity_guard.py"
    ).read_text("utf-8")

    assert 'return True, "OK", 1.0' not in source, (
        "the identity gate returns a perfect pass on failure again"
    )


# ────────────────────────────── PROVED requires a check that ran


def test_a_verification_result_distinguishes_unchecked_from_passed():
    from core.brain.verifiers.base import VerificationResult

    unchecked = VerificationResult(domain="d", ok=True, checked=False)
    passed = VerificationResult(domain="d", ok=True, checked=True)
    failed = VerificationResult(domain="d", ok=False, checked=True)

    assert unchecked.verdict == "UNCHECKED"
    assert passed.verdict == "PASSED"
    assert failed.verdict == "FAILED"

    # The property a GATE should read. `ok` is for ranking.
    assert unchecked.conclusively_ok is False
    assert passed.conclusively_ok is True
    assert failed.conclusively_ok is False


def test_ok_is_still_true_when_nothing_was_checked():
    """The documented contract stays intact.

    The fix must not change what `ok` means — several rankers depend on
    "no provable failure was found". It adds the question a gate needs.
    """
    from core.brain.verifiers.base import VerificationResult

    assert VerificationResult(domain="d", ok=True, checked=False).ok is True


def test_the_verdict_is_carried_on_the_receipt():
    from core.brain.verifiers.base import VerificationResult

    payload = VerificationResult(domain="d", ok=True, checked=False).to_dict()

    assert payload["verdict"] == "UNCHECKED"


def test_proof_status_does_not_reach_proved_without_a_real_check():
    """The strongest claim in the system, on the weakest evidence."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1]
        / "core"
        / "learning"
        / "proof_obligations.py"
    ).read_text("utf-8")

    assert "ProofStatus.PROVED if verifier.ok and" not in source, (
        "PROVED is decided by `verifier.ok` again, which is True when no "
        "verifier checked anything"
    )
    assert "conclusively_ok" in source


# ────────────────────────────── an unscored task is not a passed task


def test_a_task_without_a_checker_is_not_recorded_as_passed():
    from core.advanced_cognition.validation import (
        BenchmarkTask,
        IndependentValidationLoop,
    )

    loop = IndependentValidationLoop()
    task = BenchmarkTask(task_id="t1", domain="d", prompt={"q": 1})

    result = loop.evaluate(task, runner=lambda _p: "anything")

    assert result.checked is False
    assert result.passed is False, (
        "a task with no hidden checker was recorded as passed, so every "
        "unscoreable task raised the pass rate"
    )
    assert result.score == 0.0


def test_a_task_with_a_checker_is_scored_normally():
    """The fix must not make real checks unscoreable."""
    from core.advanced_cognition.validation import (
        BenchmarkTask,
        IndependentValidationLoop,
    )

    loop = IndependentValidationLoop()
    task = BenchmarkTask(
        task_id="t2", domain="d", prompt={}, hidden_checker=lambda out: out == "right"
    )

    good = loop.evaluate(task, runner=lambda _p: "right")
    bad = loop.evaluate(task, runner=lambda _p: "wrong")

    assert (good.checked, good.passed, good.score) == (True, True, 1.0)
    assert (bad.checked, bad.passed, bad.score) == (True, False, 0.0)


def test_the_pass_rate_is_taken_over_checkable_tasks_only():
    """An unscoreable task must not move a rate it gave no evidence to."""
    from core.advanced_cognition.validation import (
        BenchmarkTask,
        IndependentValidationLoop,
    )

    loop = IndependentValidationLoop()
    loop.evaluate(
        BenchmarkTask(task_id="a", domain="d", prompt={}, hidden_checker=lambda o: True),
        runner=lambda _p: "x",
    )
    loop.evaluate(BenchmarkTask(task_id="b", domain="d", prompt={}), runner=lambda _p: "x")

    summary = loop.summary()

    assert summary["pass_rate"] == 1.0, (
        "the unchecked task dragged the pass rate of the checked one"
    )
    assert summary["unchecked_tasks"] == 1


# ────────────────────── redaction that cannot run must not report success


def test_an_unreadable_private_name_list_refuses_rather_than_returning_empty(
    monkeypatch,
):
    """The names this list exists to remove are exactly the ones no regex
    can catch. Continuing without it ships them."""
    from core.brain import pii_scrubber

    monkeypatch.setattr(pii_scrubber, "_cached_names", None)

    def _explode() -> list[str]:
        raise pii_scrubber.PrivateNamesUnavailable("cannot read")

    monkeypatch.setattr(pii_scrubber, "_get_private_names", _explode)

    with pytest.raises(pii_scrubber.PrivateNamesUnavailable):
        pii_scrubber.scrub_pii_for_cloud("a message mentioning someone")


def test_the_failure_has_its_own_exception_type():
    """A generic error would let a broad `except` upstream treat "redaction
    is unavailable" the same as "there was nothing to redact"."""
    from core.brain.pii_scrubber import PrivateNamesUnavailable

    assert issubclass(PrivateNamesUnavailable, RuntimeError)
    assert PrivateNamesUnavailable is not RuntimeError


def test_a_working_scrub_is_unaffected(monkeypatch):
    from core.brain import pii_scrubber

    monkeypatch.setattr(pii_scrubber, "_get_private_names", lambda: ["Alexandra"])

    out = pii_scrubber.scrub_pii_for_cloud("Alexandra asked about the weather")

    assert "Alexandra" not in out
    assert "the user" in out


def test_a_failed_load_is_not_cached_as_an_empty_list():
    """A transient read error must not disable redaction for the life of
    the process."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "core" / "brain" / "pii_scrubber.py"
    ).read_text("utf-8")

    body = source[source.index("def _load_private_names") :]
    body = body[: body.index("_cached_names: Optional")]

    assert "return []" in body, "the success path still returns a list"
    assert "raise PrivateNamesUnavailable" in body, (
        "a failed private-name load silently returns an empty redaction set "
        "again, and scrubbing continues on it"
    )


# ─────────────────── a rejected pool is not the same as an unchecked one


@pytest.mark.asyncio
async def test_a_unanimously_rejected_pool_is_not_shipped_as_merely_unverified():
    """`pool = valid if valid else cands` collapsed two different facts.

    "Nothing passed because nothing was checkable" and "every candidate was
    PROVABLY WRONG" both fell back to the full pool, and the confidence was
    then computed as though the answer were merely unverified. Agreement
    among wrong answers is agreement about being wrong.
    """
    from core.brain.reasoning_amplifier import VerifierOutcome, amplify

    async def _reject_everything(_text: str):
        return VerifierOutcome.FAIL, ["provable arithmetic error"]

    result = await amplify(
        ["the answer is 4", "the answer is 4", "the answer is 4"],
        verify=_reject_everything,
    )

    assert result.valid_n == 0
    assert result.confidence <= 0.30, (
        f"a unanimously rejected pool returned confidence {result.confidence}, "
        "which is what an ordinary unverified answer scores"
    )


@pytest.mark.asyncio
async def test_an_unverifiable_pool_keeps_its_ordinary_confidence():
    """The fix must not punish "could not check", which establishes nothing
    and is not evidence against the candidates."""
    from core.brain.reasoning_amplifier import VerifierOutcome, amplify

    async def _cannot_check(_text: str):
        return VerifierOutcome.UNKNOWN, []

    result = await amplify(
        ["the answer is 4", "the answer is 4"], verify=_cannot_check
    )

    assert result.confidence > 0.30


@pytest.mark.asyncio
async def test_an_unchecked_candidate_is_preferred_over_a_rejected_one():
    """With no PASS available, the pool should be the NOT-REJECTED set
    rather than everything — a provable error is grounds to exclude."""
    from core.brain.reasoning_amplifier import VerifierOutcome, amplify

    async def _reject_the_wrong_one(text: str):
        if "9" in text:
            return VerifierOutcome.FAIL, ["provable error"]
        return VerifierOutcome.UNKNOWN, []

    result = await amplify(
        ["the answer is 9", "the answer is 9", "the answer is 4"],
        verify=_reject_the_wrong_one,
    )

    assert "4" in result.answer, (
        "the rejected majority won because failed candidates stayed in the "
        "pool alongside the unchecked one"
    )


# ──────────── a provider that never probed has not established health


def test_the_provider_base_does_not_certify_what_it_never_checked():
    """`LLMProvider.check_health` returned True unconditionally.

    `FallbackLLMClient` selects which lane to use from exactly this answer,
    so any provider that never overrode it stayed at the front of the chain
    with nothing loaded, no dependency present and no successful call ever
    made.
    """
    from core.brain.llm.provider import LLMProvider

    class _NeverOverrode(LLMProvider):
        async def generate_text(self, *args, **kwargs):
            return ""

        async def generate_json(self, *args, **kwargs):
            return {}

        async def generate_stream(self, *args, **kwargs):
            yield ""

    assert _NeverOverrode().check_health() is False, (
        "a provider with no health check reported itself healthy"
    )


def test_the_nucleus_lane_reports_unhealthy_with_nothing_loaded():
    """The primary local lane inherited the unconditional True."""
    from core.brain.llm.nucleus_manager import NucleusManager

    manager = NucleusManager.__new__(NucleusManager)
    manager.models = {}

    assert manager.check_health() is False


def test_a_model_marked_loaded_with_nothing_behind_it_is_not_healthy():
    """The state a failed load leaves. Treating it as healthy is how a dead
    lane stayed selected."""
    from core.brain.llm.nucleus_manager import NucleusManager

    manager = NucleusManager.__new__(NucleusManager)
    manager.models = {"cortex": {"loaded": True, "model": None, "last_error": None}}

    assert manager.check_health() is False


def test_a_loaded_model_carrying_an_error_is_not_healthy():
    """The shape a wedged worker takes."""
    from core.brain.llm.nucleus_manager import NucleusManager

    manager = NucleusManager.__new__(NucleusManager)
    manager.models = {
        "cortex": {"loaded": True, "model": object(), "last_error": "worker died"}
    }

    assert manager.check_health() is False


def test_a_genuinely_loaded_model_is_healthy():
    """The fix must not report a working lane as dead."""
    from core.brain.llm.nucleus_manager import NucleusManager

    manager = NucleusManager.__new__(NucleusManager)
    manager.models = {
        "brainstem": {"loaded": False, "model": None, "last_error": None},
        "cortex": {"loaded": True, "model": object(), "last_error": None},
    }

    assert manager.check_health() is True


def test_the_health_probe_runs_no_inference():
    """It is called on selection paths and during audits; spending a
    generation to answer would make every health check a model call."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1]
        / "core"
        / "brain"
        / "llm"
        / "nucleus_manager.py"
    ).read_text("utf-8")

    body = source[source.index("def check_health") :]
    body = body[: body.index("def _model_path_for")]

    for spender in ("generate", "await ", "load_model"):
        assert spender not in body, f"check_health reaches for {spender}"


# ──────────────── an action no rule recognises is not a low-risk action


def test_an_unrecognised_capability_is_not_auto_approved():
    """`_RISK_RULES` is a list of things somebody thought of, so "nothing
    matched" is a fact about the LIST. Returning LOW made that fact mean
    "auto-approved, logged" — so every capability added after the list was
    last extended was approved precisely because it was unfamiliar."""
    from core.capabilities.permission_model import PermissionRiskModel, RiskLevel

    model = PermissionRiskModel()
    level, reason = model.classify_risk("frobnicate_the_widget", "some target")

    assert level > RiskLevel.LOW, (
        f"an action no rule recognises classified as {level!r}, which is "
        "auto-approved"
    )
    assert "unrecognised" in reason.lower() or "unknown" in reason.lower()


def test_a_recognised_low_risk_action_is_still_low():
    """The fix must not make ordinary work require confirmation."""
    from core.capabilities.permission_model import PermissionRiskModel, RiskLevel

    model = PermissionRiskModel()
    level, _reason = model.classify_risk("read screen", "")

    assert level == RiskLevel.LOW


def test_a_recognised_dangerous_action_is_still_dangerous():
    from core.capabilities.permission_model import PermissionRiskModel, RiskLevel

    model = PermissionRiskModel()
    level, _reason = model.classify_risk("delete file", "/tmp/x")

    assert level >= RiskLevel.HIGH


# ─────── the less known about a moment, the more it trained the weights


@pytest.mark.asyncio
async def test_an_uninstrumented_state_does_not_train_the_model():
    """The gate was inverted in effect.

    A state with no metacognition skipped the quality gate entirely, and a
    metacognition object without `avg_confidence` got the default 1.0 — the
    MAXIMUM. So an uninstrumented experience outranked an instrumented one
    that merely scored honestly, and this writes to model weights.
    """
    from types import SimpleNamespace

    from core.adaptation.nightly_lora import NightlyLoRATrainer

    def _state(meta):
        return SimpleNamespace(
            affect=SimpleNamespace(valence=0.9, curiosity=0.9, arousal=0.9),
            metacognition=meta,
            cognition=SimpleNamespace(
                working_memory=[{"role": "assistant", "content": "an answer"}]
            ),
            transition_cause="test",
        )

    class _Repo:
        def __init__(self, states):
            self._states = states

        async def get_history(self, limit=1000):
            return self._states

    trainer = NightlyLoRATrainer.__new__(NightlyLoRATrainer)
    trainer.state_repo = _Repo([_state(None), _state(SimpleNamespace())])

    examples = await trainer.collect_training_data()

    assert examples == [], (
        "a state with no measured confidence produced training examples; "
        "'we could not tell whether this was good reasoning' is a reason "
        "not to train on it"
    )


@pytest.mark.asyncio
async def test_a_measured_confident_state_still_trains():
    """The fix must not empty the training set for instrumented states."""
    from types import SimpleNamespace

    from core.adaptation.nightly_lora import NightlyLoRATrainer

    class _Repo:
        async def get_history(self, limit=1000):
            return [
                SimpleNamespace(
                    affect=SimpleNamespace(valence=0.9, curiosity=0.9, arousal=0.9),
                    metacognition=SimpleNamespace(avg_confidence=0.8),
                    cognition=SimpleNamespace(
                        working_memory=[{"role": "assistant", "content": "an answer"}]
                    ),
                    transition_cause="test",
                )
            ]

    trainer = NightlyLoRATrainer.__new__(NightlyLoRATrainer)
    trainer.state_repo = _Repo()
    trainer._build_training_context = lambda state, msg: "ctx"

    examples = await trainer.collect_training_data()

    assert len(examples) == 1


@pytest.mark.asyncio
async def test_a_measured_low_confidence_state_still_does_not_train():
    from types import SimpleNamespace

    from core.adaptation.nightly_lora import NightlyLoRATrainer

    class _Repo:
        async def get_history(self, limit=1000):
            return [
                SimpleNamespace(
                    affect=SimpleNamespace(valence=0.9, curiosity=0.9, arousal=0.9),
                    metacognition=SimpleNamespace(avg_confidence=0.2),
                    cognition=SimpleNamespace(
                        working_memory=[{"role": "assistant", "content": "x"}]
                    ),
                    transition_cause="test",
                )
            ]

    trainer = NightlyLoRATrainer.__new__(NightlyLoRATrainer)
    trainer.state_repo = _Repo()

    assert await trainer.collect_training_data() == []


# ──────── "nothing to check" and "could not check" are different facts


def test_a_broken_verifier_is_unverifiable_not_merely_unchecked():
    """`checked=False` conflated two cases with opposite consequences.

    "This candidate contains no code" is benign and should not stop an
    admission. "There is code and the sandbox is down" should. Both were
    `ok=True, checked=False`.
    """
    from core.brain.verifiers.base import VerificationResult

    nothing_to_check = VerificationResult(domain="code", ok=True, checked=False)
    sandbox_down = VerificationResult(
        domain="code", ok=True, checked=False, infrastructure_failed=True
    )

    assert nothing_to_check.verdict == "UNCHECKED"
    assert sandbox_down.verdict == "UNVERIFIABLE"
    assert nothing_to_check.verification_was_possible is True
    assert sandbox_down.verification_was_possible is False


def test_infrastructure_failure_propagates_through_the_aggregate():
    """One broken engine must not be averaged away by working ones."""
    from core.brain.verifiers.base import VerificationResult, combine_results

    combined = combine_results(
        "code",
        [
            VerificationResult(domain="code", ok=True, checked=True),
            VerificationResult(
                domain="code", ok=True, checked=False, infrastructure_failed=True
            ),
        ],
    )

    assert combined.infrastructure_failed is True
    assert combined.verdict == "UNVERIFIABLE"


def test_the_code_engine_marks_a_missing_verifier_as_infrastructure_failure():
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1]
        / "core"
        / "brain"
        / "verifiers"
        / "code_engine.py"
    ).read_text("utf-8")

    assert "infrastructure_failed=True" in source, (
        "an unloadable CodeVerifier is still indistinguishable from a "
        "candidate that contained no code"
    )


def test_the_state_is_on_the_receipt():
    from core.brain.verifiers.base import VerificationResult

    payload = VerificationResult(
        domain="d", ok=True, checked=False, infrastructure_failed=True
    ).to_dict()

    assert payload["verdict"] == "UNVERIFIABLE"
    assert payload["infrastructure_failed"] is True


def test_no_gate_reads_verification_ok_without_asking_whether_it_checked():
    """The structural guard, so the NEXT one is caught.

    `ok` is True when nothing was checked — deliberate, so rankers can read
    "no provable failure was found". A caller that gates on `.ok` alone
    treats "we did not look" as "we looked and it was fine". Two were doing
    exactly that: `proof_obligations` reached PROVED, and introspection
    rendered "Verifier: pass".
    """
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "core"
    # A gate is a conditional on a verifier result. Ranking and reporting
    # reads of `.ok` are legitimate and are not matched here.
    gate = re.compile(r"\bif\s+[a-z_]*verif[a-z_]*\.ok\b")
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        if "__pycache__" in str(path):
            continue
        for line_no, line in enumerate(path.read_text("utf-8", errors="ignore").splitlines(), 1):
            if gate.search(line) and "checked" not in line and "conclusively" not in line:
                offenders.append(f"{path.relative_to(root.parent)}:{line_no}")

    assert not offenders, (
        f"these gate on a verifier's `ok` without asking whether it checked "
        f"anything: {offenders}. Use `conclusively_ok`."
    )


# ─────── "the runtime is not up" vs "I could not find out"


def test_a_failed_constitutional_probe_is_not_a_bypass(monkeypatch):
    """`_approve_agency_state_mutation` reads
    `if not self._constitutional_runtime_live(): return True` — an APPROVAL,
    on the reasoning that there is no constitutional core to consult during
    boot. The probe returned False on an exception, so a broken
    ServiceContainer approved every autonomous state mutation without review.
    """
    from core.agency import agency_core as ac

    core = ac.AgencyCore.__new__(ac.AgencyCore)

    class _Broken:
        @staticmethod
        def has(_name):
            raise RuntimeError("service container is broken")

    monkeypatch.setattr(ac, "ServiceContainer", _Broken)

    assert core._constitutional_runtime_live() is None, (
        "a raising probe is reported as 'runtime not live', which grants the "
        "bypass that genuine absence earns"
    )


def test_an_absent_runtime_still_bypasses(monkeypatch):
    """The bypass exists for boot and tests. The fix must not remove it."""
    from core.agency import agency_core as ac

    core = ac.AgencyCore.__new__(ac.AgencyCore)

    class _Empty:
        _registration_locked = False

        @staticmethod
        def has(_name):
            return False

    monkeypatch.setattr(ac, "ServiceContainer", _Empty)

    assert core._constitutional_runtime_live() is False


def test_the_mutation_helper_fails_closed_on_an_unknown_runtime(monkeypatch):
    from core.agency import agency_core as ac

    core = ac.AgencyCore.__new__(ac.AgencyCore)
    monkeypatch.setattr(
        ac.AgencyCore, "_constitutional_runtime_live", lambda self: None
    )

    approved = core._approve_agency_state_mutation(
        kind="goal", content="x", priority=0.5
    )

    assert approved is False, (
        "an unknown constitutional runtime approved a state mutation"
    )


def test_a_failed_readiness_probe_defers_the_shard():
    """The admission policy disappeared when its dependencies failed: the
    exception was recorded and control fell through to scheduling."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "core" / "agency" / "agency_core.py"
    ).read_text("utf-8")

    # Structural, via AST: the handler for the background-policy probe must
    # END the function rather than fall through. A string slice around the
    # log text broke the moment that text was reworded, which is how this
    # kind of test goes green on a defect.
    import ast

    tree = ast.parse(source)
    handler_returns = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        rendered = ast.get_source_segment(source, node) or ""
        if "background-policy probe failed" not in rendered:
            continue
        handler_returns.append(
            any(isinstance(inner, ast.Return) for inner in ast.walk(node))
        )

    assert handler_returns, "the background-policy handler was not found"
    assert all(handler_returns), (
        "a failed background-policy probe falls through to scheduling the "
        "shard instead of deferring it"
    )


def test_unmeasurable_ram_paces_shard_spawning():
    """Skipping the throttle entirely meant an unmeasurable host spawned at
    full rate — pacing disappeared exactly when nobody could tell whether
    there was memory for it."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "core" / "agency" / "agency_core.py"
    ).read_text("utf-8")

    import ast

    tree = ast.parse(source)
    paced = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        rendered = ast.get_source_segment(source, node) or ""
        if "RAM could not be measured" not in rendered:
            continue
        paced.append("sleep" in rendered)

    assert paced, "the swarm RAM-throttle handler was not found"
    assert all(paced), (
        "an unmeasurable host skips the swarm RAM throttle entirely again, "
        "so shards spawn at full rate with no idea whether there is memory"
    )
